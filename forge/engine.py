"""FORGE engine: the reasoning loop.

Pipeline (every stage earns its keep, each is skippable):
  1. route      - pick a mode from the task shape (cheap heuristic, no model call)
  2. recall     - pull similar solved tasks from episodic memory as few-shot exemplars
  3. plan       - decompose hard tasks into ordered steps
  4. draft      - n independent attempts (self-consistency by resampling)
  5. verify     - a strict grader pass; failures go to refine
  6. refine     - one repair round with the grader's verdict attached
  7. tools      - if the answer contains code, execute it and feed stdout back
  8. vote       - collapse candidates to a single answer
  9. learn      - store the winner + its embedding for next time

Everything is stdlib. Nothing here needs a GPU faster than what you own.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .llm import Ollama, pick_models
from .memory import Memory
import ast as _ast
from .tools import (extract_code, run_python, extract_calc, safe_calc,
                    _CALC_RE as _CALC_TAG_RE, ANSWER_TAG_RE)

ANSWER_RES = [
    re.compile(r"<answer>(.*?)</answer>", re.S | re.I),
    re.compile(r"\\answer\{(.*?)\}", re.S),
    re.compile(r"\[ANSWER\](.*?)\[/ANSWER\]", re.S | re.I),
    re.compile(r"^\s*\*{0,2}answer\*{0,2}\s*[:\-]\s*(.+)$", re.I | re.M),
]


def _clean_answer(text: str) -> str:
    """Strip calc/answer markup that leaked into the stated answer.

    Models sometimes echo the instruction and answer with `<calc>isqrt(...)</calc>`
    instead of a number. If a calc expression is the only content, evaluate it.
    """
    out = (text or "").strip()
    if not out:
        return out
    out = _CALC_TAG_RE.sub(lambda m: (safe_calc(m.group(1)).get("value") or ""), out)
    out = ANSWER_TAG_RE.sub("", out).strip()
    return out or (text or "").strip()

def extract_answer(text: str) -> str:
    """Pull the final answer out of model output.

    Small models do not reliably obey a single tag convention: `<answer>x</answer>`,
    `\\answer{x}`, `[ANSWER]x[/ANSWER]`, or a plain `Answer: x` line all appear in
    practice. Missing the tag silently returns the whole derivation, which looks like
    a formatting nit but actually corrupts anything downstream that parses the value.
    """
    body = (text or "").strip()
    for rx in ANSWER_RES:
        # Take the LAST non-empty match: models echo the tag instruction early in the
        # text (`...inside <answer></answer>.`) and state the real answer at the end.
        # An empty pair must be skipped, not treated as a result.
        for m in reversed(rx.findall(body)):
            got = m.strip().strip("` \n\t")
            if got:
                return _clean_answer(got)
    return _clean_answer(body)

MODES = {
    "code": "You are a senior engineer. Think step by step, then write correct, runnable code.",
    "math": "You are a careful mathematician. Show the derivation, then state the final result.",
    "analysis": "You are a rigorous analyst. Separate evidence from inference. Name your uncertainty.",
    "write": "You are a precise writer. Plain language, no filler, no hedging padding.",
    "general": "You are a thoughtful expert. Reason carefully before answering.",
}

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(text: str) -> list[str]:
    """Numeric tokens, normalised, for comparing a claim against real output."""
    out: list[str] = []
    for m in NUM_RE.findall(text or ""):
        norm = m.lstrip("-").rstrip("0").rstrip(".") if "." in m else m.lstrip("-")
        if norm:
            out.append(norm)
    return out


ARITH_RE = re.compile(
    r"(\d[\d,\s]*)\s*([x\u00d7*+\-/^]|times|multiplied by|plus|minus|divided by)\s*(\d"
    r"|\b(compute|calculate|how many|what is|exactly|remainder|modulo|factorial|square root|compound(ed)?)\b)",
    re.I,
)


def _is_real_expression(expr: str) -> bool:
    """True only if the expression actually computes something.

    A model that guessed an answer will happily wrap it as <calc>round(2364.33,2)</calc>
    or <calc>2364.33</calc>. That is not computation, it is the guess in a costume.
    Require at least one real operator or a function over non-literal input.
    """
    try:
        tree = _ast.parse((expr or "").strip().rstrip("="), mode="eval")
    except Exception:
        return False
    for node in _ast.walk(tree):
        if isinstance(node, _ast.BinOp):
            return True
        if isinstance(node, _ast.Call):
            if any(not isinstance(x, _ast.Constant) for x in node.args):
                return True
    return False

def wants_compute(task: str) -> bool:
    """True when the answer depends on arithmetic a model will get wrong by hand."""
    t = task or ""
    if not re.search(r"\d", t):
        return False
    if re.search(r"\b(compute|calculate|exactly|exact|remainder|modulo|factorial|square root|"
                 r"compound|compounded|interest|split|share|divisible|quotient|"
                 r"to the power|multiplied|divided|percent|percentage)\b", t, re.I):
        return True
    return bool(ARITH_RE.search(t))

GRADER = (
    "You are a strict grader. Judge whether the ANSWER actually resolves the TASK.\n"
    "Ignore style and length. Penalise invented facts, unstated assumptions, and\n"
    "arithmetic or logic that does not check out.\n\n"
    "Reply with exactly two lines:\n"
    "VERDICT: PASS or FAIL\n"
    "NOTE: one sentence naming the single most important defect, or 'none'."
)


@dataclass
class Attempt:
    text: str
    model: str
    seconds: float = 0.0
    tokens: int = 0
    verdict: str = ""
    note: str = ""
    tool: dict | None = None
    error: str = ""

    @property
    def answer(self) -> str:
        return extract_answer(self.text)


@dataclass
class Result:
    task: str
    answer: str
    mode: str
    attempts: list[Attempt] = field(default_factory=list)
    passed: int = 0
    total: int = 0
    seconds: float = 0.0
    exemplars: int = 0
    episode_id: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "answer": self.answer,
            "mode": self.mode,
            "passed": self.passed,
            "total": self.total,
            "seconds": round(self.seconds, 2),
            "exemplars": self.exemplars,
            "episode_id": self.episode_id,
            "attempts": [
                {
                    "model": a.model,
                    "seconds": a.seconds,
                    "tokens": a.tokens,
                    "verdict": a.verdict,
                    "note": a.note,
                    "tool": a.tool,
                    "answer": a.answer[:600],
                    "error": a.error,
                }
                for a in self.attempts
            ],
            "notes": self.notes,
        }


def classify(task: str) -> str:
    t = task.lower()
    if re.search(r"\b(code|script|function|class|bug|traceback|regex|sql|python|javascript|refactor)\b", t):
        return "code"
    if re.search(r"\b(calculate|solve|prove|derive|integral|probability|equation|\d+\s*[+\-*/^]\s*\d+)\b", t):
        return "math"
    if re.search(r"\b(compare|analyse|analyze|why|assess|evaluate|trade-?off|risk)\b", t):
        return "analysis"
    if re.search(r"\b(write|draft|rewrite|summarise|summarize|email|post|essay)\b", t):
        return "write"
    return "general"


def _direct_root(task: str):
    """Compute a root straight from the literal in the task, or return None.

    Only fires when the intent and the operand are both unambiguous, so it can
    never override a genuine multi-step word problem.
    """
    low = (task or "").lower()
    is_int = "integer square root" in low or "isqrt" in low
    is_sqrt = is_int or "square root" in low
    is_cube = "cube root" in low
    if not (is_sqrt or is_cube):
        return None
    nums = re.findall(r"\d{4,}", (task or "").replace(",", ""))
    if len(nums) != 1:
        return None
    n = int(nums[0])
    if is_cube:
        got = safe_calc("round(%d ** (1/3), 10)" % n)
    elif is_int:
        got = safe_calc("isqrt(%d)" % n)
    else:
        got = safe_calc("round(sqrt(%d), 6)" % n)
    if not (got.get("ok") and got.get("value")):
        return None
    label = ("round(%d ** (1/3), 10)" % n) if is_cube else (
        "isqrt(%d)" % n if is_int else "round(sqrt(%d), 6)" % n)
    return {"expr": label, "value": got["value"]}

def _apply_precision(task: str, value: str) -> str:
    """Round a computed result to the precision the question asked for.

    "to two decimal places" must yield 2381.78, not the full float expansion.
    Only applies when the question names a precision, and never to integers.
    """
    try:
        places = None
        m = re.search(r"(\d+)\s*(?:decimal|dp\b|places?)", task or "", re.I)
        if m:
            places = int(m.group(1))
        elif re.search(r"\btwo decimal", task or "", re.I):
            places = 2
        elif re.search(r"nearest\s+(cent|penny)", task or "", re.I):
            places = 2
        elif re.search(r"nearest\s+(dollar|pound|euro)", task or "", re.I):
            places = 0
        elif re.search(r"\b(cents?|pence)\b", task or "", re.I) and "round" in (task or "").lower():
            places = 2
        if places is None or places > 8:
            return value
        num = float(value)
    except Exception:
        return value
    if num.is_integer() and places == 0:
        return str(int(num))
    return f"{num:.{places}f}"

class Engine:
    def __init__(
        self,
        *,
        model: str = "qwen3:8b",
        strong_model: str = "",
        host: str | None = None,
        memory_path: str = "~/.forge/memory.db",
        embed_model: str = "",
        temperature: float = 0.7,
        attempts: int = 3,
        verify: bool = True,
        plan: bool = True,
        tools: bool = True,
        learn: bool = True,
        verbose: bool = False,
    ):
        self.llm = Ollama(host)
        self.memory = Memory(memory_path.replace("~", __import__("os").path.expanduser("~")))
        available = self.llm.models() or [model]
        main, hard = pick_models(available, model, strong_model or model)
        self.model = main
        self.strong = hard
        self.embed_model = embed_model or main
        self.temperature = temperature
        self.n_attempts = max(1, attempts)
        self.verify = verify
        self.plan = plan
        self.tools = tools
        self.learn = learn
        self.verbose = verbose

    # ---------------- helpers ----------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"  · {msg}", flush=True)

    def _sys(self, mode: str) -> str:
        return MODES.get(mode, MODES["general"])

    def _recall(self, task: str, k: int = 3) -> list[dict]:
        try:
            qv = self.llm.embed(self.embed_model, task)
        except Exception:
            return []
        hits = self.memory.search_vec(qv, k=k)
        self._log(f"recall: {len(hits)} exemplar(s)")
        return hits

    @staticmethod
    def _exemplar_block(hits: list[dict]) -> str:
        if not hits:
            return ""
        lines = [
            "Previously solved tasks on this machine. Reuse the reasoning shape,",
            "not the literal content.",
        ]
        for i, h in enumerate(hits, 1):
            lines.append(f"\n[exemplar {i} | similarity {h['sim']}]\nTASK: {h['task']}\nANSWER: {h['answer']}")
        return "\n".join(lines)

    def _plan(self, task: str, mode: str) -> str:
        if not self.plan:
            return ""
        r = self.llm.chat(
            self.model,
            [
                {"role": "system", "content": "You are a planning module. Output only a numbered list of 2-5 concrete steps. No preamble."},
                {"role": "user", "content": f"TASK:\n{task[:4000]}\n\nMODE: {mode}"},
            ],
            temperature=0.3,
            num_predict=320,
        )
        plan = r["text"].strip()
        self._log(f"plan: {len(plan.splitlines())} step(s)")
        return plan

    def _draft(self, task: str, mode: str, plan: str, exemplars: list[dict], n: int) -> list[Attempt]:
        sys_prompt = self._sys(mode)
        user = task
        block = self._exemplar_block(exemplars)
        if block:
            user = f"{block}\n\n---\n\nTASK:\n{task}"
        if plan:
            user += f"\n\nA suggested plan (follow it if sound, deviate if not):\n{plan}"
        if mode == "code":
            user += (
                "\n\nPut any code you want executed in a ```python block. "
                "End with the final result inside <answer></answer>."
            )
        elif mode == "math" or wants_compute(task):
            user += (
                "\n\nDo NOT do the arithmetic in your head. Write each calculation as an "
                "expression inside <calc></calc>, for example <calc>4839201*7654</calc>. "
                "Use only numbers and + - * / // % ** and functions sqrt,isqrt,factorial,"
                "comb,perm,log,log10,log2,exp,round,abs,min,max,gcd,lcm. Then end with the "
                "exact computed value inside <answer></answer>."
            )
        else:
            user += "\n\nEnd with your final answer inside <answer></answer>."

        out: list[Attempt] = []
        for i in range(n):
            try:
                r = self.llm.chat(
                    self.model,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.temperature if n > 1 else 0.4,
                    num_predict=2048,
                    seed=1000 + i * 7919,
                )
                out.append(
                    Attempt(
                        text=r["text"],
                        model=self.model,
                        seconds=r.get("seconds", 0.0),
                        tokens=r.get("eval_count", 0),
                    )
                )
            except Exception as e:
                out.append(Attempt(text="", model=self.model, error=str(e)))
            self._log(f"draft {i + 1}/{n}: {len(out[-1].text)} chars")
        return out

    def _grade(self, task: str, a: Attempt) -> Attempt:
        if not self.verify or not a.text.strip():
            return a
        try:
            r = self.llm.chat(
                self.strong,
                [
                    {"role": "system", "content": GRADER},
                    {"role": "user", "content": f"TASK:\n{task[:3000]}\n\nANSWER:\n{a.answer[:3000]}"},
                ],
                temperature=0.0,
                num_predict=120,
                think=False,
            )
            txt = r["text"]
            if not txt.strip():
                # Empty grader reply (thinking model exhausted its budget or the
                # model returned nothing). Fail open, not closed: an ungraded
                # answer must not be scored as a failed answer.
                a.verdict = ""
                a.note = "grader returned empty; answer not scored"
                self._log("grade: empty response, skipped")
                return a
            a.verdict = "PASS" if re.search(r"VERDICT:\s*PASS", txt, re.I) else "FAIL"
            m = re.search(r"NOTE:\s*(.+)", txt, re.I)
            a.note = (m.group(1).strip() if m else "")[:300]
        except Exception as e:
            a.verdict = ""
            a.note = f"grader error: {e}"
        self._log(f"grade: {a.verdict or 'skipped'}")
        return a

    def _refine(self, task: str, mode: str, a: Attempt) -> Attempt:
        if a.verdict != "FAIL" or not a.note:
            return a
        try:
            r = self.llm.chat(
                self.strong,
                [
                    {"role": "system", "content": self._sys(mode)},
                    {
                        "role": "user",
                        "content": (
                            f"TASK:\n{task[:3000]}\n\n"
                            f"YOUR PREVIOUS ATTEMPT:\n{a.text[:3000]}\n\n"
                            f"A grader rejected it with this note:\n{a.note}\n\n"
                            + (
                                "\n\nRecompute exactly using <calc></calc> expressions, numbers only."
                                if (mode == "math" or wants_compute(task)) else ""
                            )
                            + "\n\nFix exactly that defect. Then restate the final answer in <answer></answer>."
                        ),
                    },
                ],
                temperature=0.2,
                num_predict=2048,
            )
            fixed = Attempt(
                text=r["text"],
                model=self.strong,
                seconds=r.get("seconds", 0.0),
                tokens=r.get("eval_count", 0),
            )
            fixed.verdict = "REFINED"
            self._log("refine: 1 repair round")
            return fixed
        except Exception as e:
            a.note += f" | refine failed: {e}"
            return a

    def _try_tools(self, a: Attempt) -> Attempt:
        """Execute model-written code and treat its output as ground truth.

        Execution outranks opinion. If the code ran clean and printed something,
        that value wins over whatever the model (or the critic) believed. Models
        hallucinate arithmetic; interpreters do not.
        """
        if not self.tools:
            return a

        calcs = [c for c in extract_calc(a.text) if _is_real_expression(c)]
        if calcs:
            expr = calcs[-1]
            got = safe_calc(expr)
            self._log(f"calc: {expr[:60]} -> {got['value'] or got['error']}")
            if got["ok"] and got["value"]:
                ans_nums = _numbers(a.answer)
                if not ans_nums or got["value"] not in ans_nums:
                    a.text = f"<answer>{got['value']}</answer>"
                    a.verdict = "TOOL"
                    a.note = (
                        f"computed {expr} = {got['value']}"
                        + (f" (model said {ans_nums[-1]})" if ans_nums else "")
                    )
                    a.tool = {"kind": "calc", "expr": expr, "value": got["value"]}
                    self._log("calc: overrode stated answer")
                else:
                    a.verdict = "TOOL"
                    a.note = f"computed {expr} = {got['value']} (confirmed)"
                    a.tool = {"kind": "calc", "expr": expr, "value": got["value"]}
                return a

        blocks = extract_code(a.text)
        if not blocks:
            return a

        run = None
        for i, block in enumerate(blocks):
            candidate = run_python(block)
            self._log(f"tool: block {i + 1}/{len(blocks)} exit {candidate['code']}")
            if candidate["ok"] and candidate["stdout"].strip():
                run = candidate
                break
            run = run or candidate
        if run is None:
            return a

        a.tool = {k: (v[:1500] if isinstance(v, str) else v) for k, v in run.items()}
        if not (run["ok"] and run["stdout"].strip()):
            return a

        out_nums = _numbers(run["stdout"])
        ans_nums = _numbers(a.answer)

        # The executed value contradicts the model's stated value: trust the code.
        if out_nums and ans_nums and out_nums[-1] not in ans_nums:
            a.text = f"<answer>{run['stdout'].strip()}</answer>"
            a.verdict = "TOOL"
            a.note = f"execution overrode stated answer ({ans_nums[-1]} -> {out_nums[-1]})"
            self._log("tool: output overrode answer")
            return a

        try:
            r = self.llm.chat(
                self.model,
                [
                    {
                        "role": "system",
                        "content": (
                            "You report program output. The EXECUTION OUTPUT is verified fact; "
                            "never contradict it or recompute it yourself."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"QUESTION:\n{a.answer[:1500]}\n\n"
                            f"EXECUTION OUTPUT (verified, authoritative):\n{run['stdout']}\n\n"
                            "State the result inside <answer></answer>, quoting the output."
                        ),
                    },
                ],
                temperature=0.0,
                num_predict=200,
            )
            a.text = r["text"]
            a.verdict = "TOOL"
        except Exception:
            a.text = f"<answer>{run['stdout'].strip()}</answer>"
            a.verdict = "TOOL"
        return a

    def _calc_fallback(self, task: str) -> Attempt | None:
        """Last resort: ask for the bare expression, then compute it exactly.

        Small models reliably write a correct expression even when they botch the
        arithmetic. This turns that into an exact answer without executing code.
        """
        # Roots defeat the translating model: it writes n - m**2 or squares the
        # answer instead of taking the root. When the task is unambiguous, compute
        # the root from the literal number directly and skip translation entirely.
        direct = _direct_root(task)
        if direct is not None:
            att = Attempt(
                text=f"<answer>{direct['value']}</answer>",
                model=self.strong,
                seconds=0.0,
                tokens=0,
            )
            att.verdict = "TOOL"
            att.tool = {"kind": "calc-fallback", "expr": direct["expr"], "value": direct["value"]}
            att.note = "computed %s = %s (direct)" % (direct["expr"], direct["value"])
            self._log("calc fallback direct: %s -> %s" % (direct["expr"], direct["value"]))
            return att

        hint = ""
        low = (task or "").lower()
        if "square root" in low or "sqrt" in low:
            hint = (" For an INTEGER square root use isqrt(n); for a real square root use sqrt(n). "
                    "Write isqrt(123456789012345), never n - m**2 and never a bare number.")
        elif "cube root" in low:
            hint = " For a cube root use round(n ** (1/3)) or (n) ** (1/3)."
        try:
            r = self.llm.chat(
                self.strong,
                [
                    {
                        "role": "system",
                        "content": (
                            "You translate word problems into ONE arithmetic expression. "
                            "Reply with the expression only: numbers and + - * / // % ** "
                            "and functions sqrt,isqrt,factorial,comb,perm,round,abs,min,max. "
                            "The expression must evaluate to EXACTLY the quantity that was asked for. "
                            "Never adjust it: do not square a result, do not add 1, do not wrap it in "
                            "round() unless rounding was requested. One expression, nothing else."
                            + hint
                        ),
                    },
                    {"role": "user", "content": f"PROBLEM:\n{task[:2000]}\n\nEXPRESSION:"},
                ],
                temperature=0.0,
                num_predict=160,
                think=False,
            )
        except Exception as exc:
            self._log(f"calc fallback error: {exc}")
            return None

        raw = (r.get("text") or "").strip()
        if not raw:
            return None
        m = _CALC_TAG_RE.search(raw)
        expr = m.group(1).strip() if m else raw.splitlines()[0].strip()
        expr = expr.strip().strip("`").strip().rstrip("=").strip()
        if not expr or len(expr) > 300:
            return None
        if not _is_real_expression(expr):
            self._log(f"calc fallback: rejected non-computing expression {expr[:60]}")
            return None
        got = safe_calc(expr)
        self._log(f"calc fallback: {expr[:60]} -> {got['value'] or got['error']}")
        if not (got["ok"] and got["value"]):
            return None
        got["value"] = _apply_precision(task, got["value"])
        att = Attempt(
            text=f"<answer>{got['value']}</answer>",
            model=self.strong,
            seconds=r.get("seconds", 0.0),
            tokens=r.get("eval_count", 0),
        )
        att.verdict = "TOOL"
        att.note = f"computed {expr} = {got['value']}"
        att.tool = {"kind": "calc-fallback", "expr": expr, "value": got["value"]}
        return att

    def _vote(self, attempts: list[Attempt]) -> Attempt:
        live = [a for a in attempts if a.text.strip()]
        if not live:
            return attempts[-1] if attempts else Attempt(text="", model=self.model, error="no output")
        # Execution beats opinion: a verified run outranks a critic's PASS.
        order = {"TOOL": 0, "PASS": 1, "REFINED": 2, "": 3, "FAIL": 4}

        def rank(a: Attempt):
            tool = a.tool if isinstance(a.tool, dict) else {}
            # A focused translation step is the most trustworthy computation: the
            # model wrote one expression for the whole problem, so there is no
            # half-finished intermediate to launder a guess through.
            focused = 0 if tool.get("kind") == "calc-fallback" else 1
            short = 0 if len(a.answer.strip()) <= 120 else 1
            return (order.get(a.verdict, 3), focused, short, len(a.answer))

        live.sort(key=rank)
        return live[0]

    # ---------------- main ----------------
    def solve(self, task: str, *, mode: str = "", attempts: int | None = None) -> Result:
        t0 = time.time()
        mode = mode or classify(task)
        n = attempts or self.n_attempts

        exemplars = self._recall(task)
        plan = self._plan(task, mode) if (self.plan and len(task) > 120) else ""
        drafts = self._draft(task, mode, plan, exemplars, n)
        drafts = [self._grade(task, a) for a in drafts]
        drafts = [self._refine(task, mode, a) for a in drafts]
        drafts = [self._try_tools(a) for a in drafts]

        # If nothing produced a verified computation, derive one directly.
        if self.tools and wants_compute(task):
            extra = self._calc_fallback(task)
            if extra is not None:
                drafts.append(extra)

        best = self._vote(drafts)
        res = Result(
            task=task,
            answer=best.answer,
            mode=mode,
            attempts=drafts,
            passed=sum(1 for a in drafts if a.verdict in ("PASS", "TOOL", "REFINED")),
            total=len(drafts),
            seconds=time.time() - t0,
            exemplars=len(exemplars),
        )

        if self.learn and res.answer:
            try:
                vec = self.llm.embed(self.embed_model, task)
                res.episode_id = self.memory.add(
                    task,
                    res.answer,
                    vec,
                    model=best.model,
                    score=1.0 if best.verdict in ("PASS", "TOOL") else 0.5,
                    meta={"mode": mode, "verdict": best.verdict},
                )
                self._log(f"learn: stored {res.episode_id[:8]}")
            except Exception as e:
                res.notes.append(f"memory write failed: {e}")

        return res

    def close(self) -> None:
        self.memory.close()
