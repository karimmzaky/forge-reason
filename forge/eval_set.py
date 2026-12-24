"""`forge eval`: measure the harness against a fixed, locally-verified task set.

Why this exists: every optimisation in this repo (parallel drafts, cached
answers, skipping the grader) is a trade. Without a repeatable measurement you
cannot tell an improvement from a regression, and the latency numbers alone
encourage changes that make answers worse.

Ground truth is computed here with Python, never taken from the model, so the
harness cannot mark its own homework.
"""
from __future__ import annotations

import json
import math
import re
import time

TASKS = [
    ("7-digit multiply", "Compute 4839201 x 7654 exactly. Give the full integer.",
     "4839201 * 7654"),
    ("factorial 25", "What is 25 factorial (25!)? Give the exact integer.",
     "math.factorial(25)"),
    ("integer sqrt", "What is the integer square root of 123456789012345? Give just the integer.",
     "math.isqrt(123456789012345)"),
    ("compound interest",
     "What is 1000 compounded at 7.5% annually for 12 years? Give the amount to two decimal places.",
     "round(1000 * 1.075 ** 12, 2)"),
    ("percent reduction",
     "What is 847392 reduced by 27.5%? Give the exact value to two decimal places.",
     "round(847392 * (1 - 0.275), 2)"),
    ("big division",
     "What is 987654321987 divided by 12345? Give the integer quotient.",
     "987654321987 // 12345"),
    ("modulo", "What is (123456789 x 987654321) mod 1000? Give the integer.",
     "(123456789 * 987654321) % 1000"),
    ("power of two", "What is 2 to the power 40? Give the exact integer.",
     "2 ** 40"),
]

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def truth_of(expr: str) -> str:
    """Evaluate one fixed literal expression from TASKS. Never user input."""
    ns = {"math": math, "round": round, "abs": abs, "__builtins__": {}}
    value = eval(expr, ns)  # noqa: S307 - literals are ours, not the caller's
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def last_number(text: str) -> str:
    if not text:
        return ""
    found = NUM_RE.findall(text.replace(",", ""))
    return found[-1] if found else ""


def matches(answer: str, truth: str) -> bool:
    """Numeric comparison with a relative tolerance, so 614359.2 == 614359.20."""
    got = last_number(answer)
    if not got:
        return False
    try:
        a, b = float(got), float(truth)
    except ValueError:
        return got.strip() == truth.strip()
    if a == b:
        return True
    scale = max(abs(a), abs(b))
    return abs(a - b) <= max(1e-9, scale * 1e-9)


def run(engine, *, only: str = "", verbose: bool = False) -> dict:
    """Solve every task through the given Engine and score it.

    Returns a dict so callers (CLI, tests) can assert on it rather than scrape
    stdout.

    Measurement runs must not learn. If they did, a second run would answer every
    task from cache in ~0.01 s and report a perfect score, which measures the cache
    and not the harness. Any caller that wants a real number has to defeat this.
    """
    engine.learn = False
    rows = []
    solved = 0
    total_seconds = 0.0
    for label, prompt, expr in TASKS:
        if only and only.lower() not in label.lower():
            continue
        truth = truth_of(expr)
        t0 = time.time()
        try:
            res = engine.solve(prompt)
            answer = res.answer
            notes = list(res.notes)
            verdicts = [a.verdict for a in res.attempts]
        except Exception as exc:  # a crash is a failed task, not a failed run
            answer = ""
            notes = [f"error: {exc}"]
            verdicts = []
        secs = time.time() - t0
        total_seconds += secs
        ok = matches(answer, truth)
        solved += 1 if ok else 0
        rows.append(
            {
                "task": label,
                "prompt": prompt,
                "truth": truth,
                "answer": answer,
                "ok": ok,
                "seconds": round(secs, 2),
                "verdicts": verdicts,
                "notes": notes,
            }
        )
        if verbose:
            mark = "PASS" if ok else "FAIL"
            print(f"  [{mark}] {label}: got {last_number(answer) or '(none)'} want {truth}  {secs:.1f}s")

    n = len(rows) or 1
    return {
        "rows": rows,
        "solved": solved,
        "total": len(rows),
        "accuracy": round(solved / n, 3),
        "seconds": round(total_seconds, 2),
        "mean_seconds": round(total_seconds / n, 2),
    }


def format_report(result: dict) -> str:
    lines = []
    for r in result["rows"]:
        mark = "PASS" if r["ok"] else "FAIL"
        lines.append(
            f"  [{mark}] {r['task']:<20} want {r['truth']:<24} got {last_number(r['answer']) or '(none)'}"
        )
    lines.append("")
    lines.append(
        f"  score {result['solved']}/{result['total']} "
        f"({result['accuracy'] * 100:.0f}%)  "
        f"mean {result['mean_seconds']}s  total {result['seconds']}s"
    )
    return "\n".join(lines)
