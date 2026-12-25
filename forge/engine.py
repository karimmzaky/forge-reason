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
    r"(\d[\d,\s]*)\s*([x\u00d7*+\-/^%]|times|multiplied by|plus|minus|divided by)\s*(\d"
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

def _has_real_operation(text: str) -> bool:
    r"""True only if `text` contains an actual computation, not a lookalike.

    A bare `[+\-*/^%]` test is too generous: `-` appears in "10-year-old" and in
    "state-of-the-art", `/` in a file path, and `*` in a glob or a footnote
    marker. Those are punctuation, not arithmetic. Requiring the operator to be
    *surrounded by numbers* is what makes the test mean what it says.
    """
    if not text:
        return False
    # digit (op) digit, allowing spaces and thousands separators. The operator
    # must not itself be glued to letters, so "10-year-old" cannot match: there
    # is no digit after the hyphen.
    if re.search(r"\d[\d,\s]*\s*[+\-*/^%x\u00d7]\s*\d", text):
        return True
    # Spelled-out but unambiguous: "120 between 3" is a division, "3 times 4" a
    # product. These read as operations to any human, so accept them by name.
    if re.search(r"\d\s*(times|multiplied by|divided by|plus|minus|times as many)\s*\d",
                 text, re.I):
        return True
    if re.search(r"\d\s+between\s+\d", text, re.I):
        return True
    return False


# --- routing ---------------------------------------------------------------
#
# The question "does this task need arithmetic?" has been answered by keyword
# matching since the first commit, and that approach failed six times in a row:
# "exact" read as a sum, "exactly" read as a sum, a 20-character window letting
# `ORDER BY ... LIMIT 20 ... exact index` count, a bare number outranking prose,
# and finally the hyphen in "10-year-old" reading as subtraction. Each patch was
# correct and each was reactive -- there was always another word.
#
# The design below inverts the default. A task is arithmetic only when its
# *shape* is arithmetic: strip the ordinary English scaffolding that asks the
# question ("what is", "how many", "give me", "in a minute"), and if everything
# left is operands and operators, it is a sum. Prose is the default, not the
# exception, so a new word cannot silently opt a question into the compute path.
#
# Explicit compute verbs and named math operations still force the compute path,
# because "compute the checksum" and "how many pods" are ordinary English that
# happen to contain those words.

# Words that ask a question or frame a quantity but perform no operation.
_QUESTION_WORDS = (
    "what|whats|what's|is|are|was|were|the|a|an|of|in|on|at|to|for|please|"
    "just|only|answer|answers|equal|equals|exactly|exact|integer|number|"
    "numeric|result|value|give|me|tell|compute|calculate|evaluate|solve|"
    "how|many|much|it|its|this|that|there|and|then|if|per|each|total|overall|"
    "second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|"
    "year|years|people|person|apples|apple|items|item|do|does|did|i|you|we|"
    "they|he|she|have|has|had|get|gets|buy|bought|eat|eats|ate|left|remaining|"
    "now|leftover|altogether|combined"
)

_QUESTION_TOKEN_RE = re.compile(r"^(?:" + _QUESTION_WORDS + r")$")
# Tokens that are arithmetic on their own.
_OPERAND_RE = re.compile(r"^\d[\d,.]*$|^\d+(?:\.\d+)?%$")
_OPERATOR_TOKENS = {
    "+", "-", "*", "/", "^", "%", "(", ")", "=", "\u00d7", "x",
    "times", "multiplied", "multiply", "divided", "divide", "plus", "minus",
    "between", "by",
}
_OPERATOR_RE = re.compile(r"^[+\-*/^%()=\u00d7]$")

# A request that asks for an explanation is prose even when it mentions a
# number. Only an explicit compute verb or a named math operation overrides it.
_PROSE_INTENT_RE = re.compile(
    r"\b(explain|why|describe|what does|what is the difference|walk me through|"
    r"how do i|how can i|troubleshoot|impact of|matters|means|compare)\b",
    re.I,
)
_MATH_TERM_RE = re.compile(
    r"\b(factorial|square root|cube root|modulo|remainder|divisible|quotient|"
    r"decimal places|round(?:ed)? to)\b",
    re.I,
)
# Word problems that are unmistakably arithmetic but name no operation in the
# list above. Both require real parameters, so "explain compound interest" and
# "what does raising to a power mean" do not qualify.
_COMPOUND_RE = re.compile(r"\bcompound(?:ed|ing)?\b|\bcompound interest\b", re.I)
_POWER_RE = re.compile(
    r"\b\d[\d,.]*\s*(?:to the power (?:of\s*)?|raised to (?:the power (?:of\s*)?)?)"
    r"\d[\d,.]*",
    re.I,
)
_COMPUTE_VERB_RE = re.compile(r"\b(compute|calculate|evaluate|solve)\b", re.I)


def _is_arithmetic_shaped(task: str) -> bool:
    """True if, with the question scaffolding removed, only operands remain."""
    tokens = re.findall(r"[a-z']+|\d[\d,.]*|[+\-*/^%()=\u00d7]|\S", (task or "").lower())
    kept = []
    for tok in tokens:
        if _QUESTION_TOKEN_RE.match(tok):
            continue
        if re.fullmatch(r"[.,;:!?\"'`]", tok):
            continue
        kept.append(tok)
    if len(kept) < 3:
        return False
    if not any(_OPERAND_RE.match(tok) for tok in kept):
        return False
    if not any(
        _OPERATOR_RE.match(tok) or tok in _OPERATOR_TOKENS for tok in kept
    ):
        return False
    return all(
        _OPERAND_RE.match(tok)
        or _OPERATOR_RE.match(tok)
        or tok in _OPERATOR_TOKENS
        for tok in kept
    )


def wants_compute(task: str) -> bool:
    """True when the answer depends on arithmetic a model will get wrong by hand.

    Prose is the default. A task has to prove it is a sum -- by shape, by an
    explicit compute verb, or by naming an operation that only arithmetic has.
    """
    t = (task or "").strip()
    if not re.search(r"\d", t):
        return False

    # A question asking for explanation is prose unless it also names a real
    # mathematical operation. This is what stops "how many pods failed on 3
    # nodes" and "what percentage of my 4 servers" from routing to a calculator.
    if _PROSE_INTENT_RE.search(t) and not _COMPUTE_VERB_RE.search(t) \
            and not _MATH_TERM_RE.search(t):
        return False

    # Named operations that exist nowhere in ordinary prose.
    if _MATH_TERM_RE.search(t):
        return True
    if re.search(r"\d+(?:\.\d+)?\s*%\s*(of|off|from)\b", t, re.I):
        return True

    # Compound-growth word problems: "1000 at 7.5% compounded yearly for 12
    # years", "if I invest 1000 at 7.5% annual interest". The prose guard above
    # has already excluded "explain how compound interest works", so reaching
    # here with a principal and a rate means the user wants the number.
    if _COMPOUND_RE.search(t) and re.search(r"\d", t) and re.search(
        r"\d+(?:\.\d+)?\s*%|\b(?:rate|interest|annum|annual|yearly|per year)\b",
        t,
        re.I,
    ):
        return True

    # Integral powers: "2 to the power 40", "3 raised to the power 23".
    if _POWER_RE.search(t):
        return True

    # An explicit compute verb plus something to compute.
    if _COMPUTE_VERB_RE.search(t) and (
        _has_real_operation(t) or re.search(r"\d+(?:\.\d+)?\s*%", t)
    ):
        return True

    # Rate questions: "500 requests per second, how many in a minute".
    if re.search(
        r"\d[\d,.]*\s+\S+\s+per\s+(?:second|minute|hour|day|week|month)", t, re.I
    ) and re.search(r"\bhow (?:many|much)\b", t, re.I):
        return True

    # Weak words only count when a real operation sits right beside them.
    for m in re.finditer(r"\b(split|share|interest)\b", t, re.I):
        if _has_real_operation(t[m.end(): m.end() + 30]):
            return True

    # The structural test: is the task arithmetic once scaffolding is removed?
    if _is_arithmetic_shaped(t):
        return True

    # "how many" plus a stated change is a word problem.
    if re.search(r"\bhow (?:many|much)\b", t, re.I):
        if _has_real_operation(t):
            return True
        nums = re.findall(
            r"\b\d[\d,.]*\b|\b(?:one|two|three|four|five|six|seven|eight|nine|"
            r"ten|eleven|twelve|twenty|thirty|fifty|hundred|thousand)\b",
            t, re.I,
        )
        if len(nums) >= 2 and re.search(
            r"\b(more|left|remaining|altogether|total|each|per|combined|in a|in an|"
            r"after|before)\b", t, re.I,
        ):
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


class _SkipStore(Exception):
    """Internal signal: this answer must not be written to memory at all."""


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


def _pick_embed_model(available: list[str]) -> str:
    """First real embedding model on the box, or "" when none is installed.

    Chat models technically return vectors but they are not trained for
    similarity, so recall ranks by lexical overlap only. Prefer a dedicated
    embedder; fall back to nothing so the caller can keep its hash embedding.
    """
    prefer = ("nomic-embed-text", "mxbai-embed", "bge-m3", "bge-large", "all-minilm", "embed")
    for want in prefer:
        for m in available:
            if want in m.lower():
                return m
    return ""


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
        model: str = "",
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
        # An empty request means "pick the best you have"; do not fabricate a tag
        # and do not default to available[0], which may be an embedding model.
        main, hard = pick_models(available, model, strong_model or model)
        self.model = main
        self.strong = hard
        # Prefer a dedicated embedding model. A chat model can produce vectors but
        # a purpose-built embedder is both smaller and better at semantic ordering,
        # which is the whole point of recall.
        self.embed_model = embed_model or _pick_embed_model(available) or main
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

    def _cached_answer(self, exemplars: list[dict], task: str) -> dict | None:
        """Return a reusable prior answer, or None if the pipeline must run.

        Deliberately strict. A near-identical task whose stored score is 1.0 was
        verified (PASS or TOOL) when it was learned, so replaying it is sound. An
        ungraded prior answer (score < 1.0) never short-circuits: that is how a
        wrong answer would become permanent.
        """
        if not self.learn or not exemplars:
            return None
        top = exemplars[0]
        if top.get("sim", 0) < 0.98:
            return None
        row = None
        try:
            with self.memory._lock:
                row = self.memory.db.execute(
                    "SELECT answer, score, model FROM episodes WHERE id=?", (top["id"],)
                ).fetchone()
        except Exception:
            return None
        if not row:
            return None
        answer, score, model = row
        if not answer or (score or 0) < 1.0:
            return None
        att = Attempt(text=f"<answer>{answer}</answer>", model=model or self.model, seconds=0.0, tokens=0)
        att.verdict = "CACHE"
        att.note = f"cached answer, similarity {top['sim']}"
        return {"answer": answer, "sim": top["sim"], "attempt": att}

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

        def one(i: int) -> Attempt:
            """One draft. Index-derived seed keeps results reproducible regardless of
            completion order, which matters once these run concurrently."""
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
                return Attempt(
                    text=r["text"],
                    model=self.model,
                    seconds=r.get("seconds", 0.0),
                    tokens=r.get("eval_count", 0),
                )
            except Exception as e:
                return Attempt(text="", model=self.model, error=str(e))

        # Drafts are independent samples against the same prompt, so they can run at
        # the same time. Ollama serves them concurrently (measured 1.79x on 3 calls),
        # and each sample was previously paying the full latency alone.
        workers = min(n, 4)
        if n > 1 and workers > 1:
            try:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    out = list(pool.map(one, range(n)))
            except Exception as e:
                self._log(f"parallel drafts unavailable ({e}); running serial")
                out = [one(i) for i in range(n)]
        else:
            out = [one(i) for i in range(n)]

        for i, a in enumerate(out):
            self._log(f"draft {i + 1}/{n}: {len(a.text)} chars")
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
            # A grader that says PASS on a token where the task plainly asked for
            # prose is wrong, and a PASS is what makes an answer cache permanently
            # (see _cached_answer: score 1.0 + similarity 0.98 replays forever).
            # Refuse that specific contradiction rather than trusting the verdict.
            body = a.answer.strip()
            if a.verdict == "PASS" and len(body) < 30 and len(task) >= 80:
                a.verdict = "FAIL"
                a.note = "answer too thin to resolve a long request"
                self._log("grade: overrode PASS on a bare-token answer")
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
        # A translation that carries no symbol from the task itself is a guess, not a
        # computation. When "give the exact fix in order" was misrouted here, the
        # translator produced a bare literal and the result replaced a real answer
        # with a meaningless integer. Require the expression to share a number with
        # the task (or be a real operator/function expression).
        task_nums = set(re.findall(r"\d+(?:\.\d+)?", task or ""))
        expr_nums = set(re.findall(r"\d+(?:\.\d+)?", expr))
        if task_nums and expr_nums and not (task_nums & expr_nums):
            self._log(f"calc fallback: expression shares no number with task, rejected {expr[:60]}")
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

    def _vote(self, attempts: list[Attempt], task: str = "") -> Attempt:
        live = [a for a in attempts if a.text.strip()]
        if not live:
            return attempts[-1] if attempts else Attempt(text="", model=self.model, error="no output")
        # Execution beats opinion: a verified run outranks a critic's PASS.
        order = {"CACHE": 0, "TOOL": 1, "PASS": 2, "REFINED": 3, "": 4, "FAIL": 5}

        # A calc result is only authoritative when the task is actually arithmetic.
        # Verified execution normally outranks opinion, but that rule is what let a
        # bare "200000" replace a full SQL tuning answer: the task was misrouted into
        # the compute path, so the tool "won" on an unrelated integer. If the task is
        # not arithmetic, a bare-number tool result is demoted below prose instead of
        # being trusted just because it came from a tool.
        arithmetic_task = wants_compute(task)

        def is_bare_number(a: Attempt) -> bool:
            return bool(re.fullmatch(r"[-+]?\d+(\.\d+)?", a.answer.strip() or "x"))

        def substantive(a: Attempt) -> int:
            """0 for an answer too thin to resolve any real request.

            Earlier this ranked shorter answers FIRST ("short = 0 if len <= 120"),
            which made a bare "1" outrank a correct paragraph whenever the drafts
            disagreed. Concision is not evidence of correctness: a one-character
            answer to a "give the exact fix in order" question is a failure, not a
            win. Length now only breaks ties between answers that are both real.
            """
            body = a.answer.strip()
            if len(body) < 30 and len(a.text.strip()) > 400:
                # The extractor found a short value inside a long derivation; that
                # is a parsing artefact, not a terse answer.
                return 1
            return 0 if len(body) >= 30 else 1

        def rank(a: Attempt):
            tool = a.tool if isinstance(a.tool, dict) else {}
            # A focused translation step is the most trustworthy computation: the
            # model wrote one expression for the whole problem, so there is no
            # half-finished intermediate to launder a guess through.
            focused = 0 if tool.get("kind") == "calc-fallback" else 1
            # Among equally-graded answers prefer the substantial one; among
            # substantial ones prefer the tighter. Never a bare token over prose.
            demoted = 6 if (not arithmetic_task and is_bare_number(a)) else order.get(a.verdict, 3)
            return (demoted, substantive(a), focused, len(a.answer))

        live.sort(key=rank)
        return live[0]

    # ---------------- main ----------------
    def solve(self, task: str, *, mode: str = "", attempts: int | None = None) -> Result:
        t0 = time.time()
        mode = mode or classify(task)
        n = attempts or self.n_attempts

        # Shape-based routing (Phase 3.2). Exact arithmetic has one right answer and
        # the calc tool computes it deterministically, so three sampled drafts are
        # three chances to differ from arithmetic. One attempt plus the tool is both
        # more accurate and ~3x cheaper. Sampling is only useful when there is no
        # single correct string, which is the non-compute case.
        if attempts is None and self.tools and wants_compute(task):
            n = 1

        exemplars = self._recall(task)

        # Short-circuit: a previously verified answer to essentially the same task
        # does not need the whole pipeline again. "Essentially the same" means a
        # very high similarity AND a stored run that was actually verified; a 0.5
        # score means the earlier answer was ungraded, so it is not reused.
        cached = self._cached_answer(exemplars, task)
        if cached is not None:
            self._log(f"cache: hit (sim {cached['sim']})")
            res = Result(
                task=task,
                answer=cached["answer"],
                mode=mode,
                attempts=[cached["attempt"]],
                passed=1,
                total=1,
                seconds=time.time() - t0,
                exemplars=len(exemplars),
            )
            res.notes.append(f"served from memory (similarity {cached['sim']})")
            return res

        plan = self._plan(task, mode) if (self.plan and len(task) > 120) else ""
        t_plan = time.time()
        drafts = self._draft(task, mode, plan, exemplars, n)
        t_draft = time.time()

        # Compute first, grade second. An attempt whose answer was verified by an
        # interpreter or an exact calculation does not need a model's opinion: the
        # grader would either agree (wasted 30B pass) or disagree with arithmetic
        # (wrong, and it would be overruled by _vote anyway). Skipping those grades
        # is the single cheapest latency cut in the pipeline.
        drafts = [self._try_tools(a) for a in drafts]
        t_tools = time.time()

        to_grade = [a for a in drafts if a.verdict != "TOOL"]
        graded = {id(a): self._grade(task, a) for a in to_grade}
        drafts = [graded.get(id(a), a) for a in drafts]
        t_grade = time.time()

        drafts = [self._refine(task, mode, a) for a in drafts]
        t_refine = time.time()

        # If nothing produced a verified computation, derive one directly.
        if self.tools and wants_compute(task):
            extra = self._calc_fallback(task)
            if extra is not None:
                drafts.append(extra)

        best = self._vote(drafts, task=task)
        t_vote = time.time()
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
        # Stage durations, so a slowdown is attributable without a profiler.
        res.notes.append(
            "stages ms: "
            f"plan={int((t_plan - t0) * 1000)} "
            f"draft={int((t_draft - t_plan) * 1000)} "
            f"tools={int((t_tools - t_draft) * 1000)} "
            f"grade={int((t_grade - t_tools) * 1000)} "
            f"refine={int((t_refine - t_grade) * 1000)} "
            f"vote={int((t_vote - t_refine) * 1000)}"
        )
        res.notes.append(f"graded {len(to_grade)}/{len(drafts)} attempt(s); tool-verified skipped")

        if self.learn and res.answer:
            try:
                vec = self.llm.embed(self.embed_model, task)
                # Only a PASS or TOOL answer is safe to replay from cache later. An
                # ungraded answer (verdict "") was never actually checked, so storing
                # it at 1.0 lets a wrong answer become permanent: the cache only
                # requires score 1.0 and similarity 0.98.
                score = 1.0 if best.verdict in ("PASS", "TOOL") else 0.5
                if best.verdict not in ("PASS", "TOOL") and len(res.answer.strip()) < 30:
                    self._log("learn: skipped storing a thin unverified answer")
                    score = -1.0  # sentinel: do not store at all
                if score < 0:
                    raise _SkipStore()
                res.episode_id = self.memory.add(
                    task,
                    res.answer,
                    vec,
                    model=best.model,
                    score=score,
                    meta={"mode": mode, "verdict": best.verdict},
                )
                self._log(f"learn: stored {res.episode_id[:8]}")
            except _SkipStore:
                res.notes.append("not stored: thin unverified answer")
            except Exception as e:
                res.notes.append(f"memory write failed: {e}")

        return res

    def close(self) -> None:
        self.memory.close()
