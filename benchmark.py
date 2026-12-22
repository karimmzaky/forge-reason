#!/usr/bin/env python3
"""Reproduce the FORGE benchmark on your own hardware.

The landing page claims FORGE answers exact-computation questions correctly
where a single-shot call does not. Do not take that on faith — run this.

Each task has a truth value computed here, in this file, by Python. Neither the
model nor FORGE is asked what the right answer is, so neither can mark its own
homework. The one-shot column is the same Ollama model with a single plain
request; the FORGE column goes through the harness.

Usage:
    python3 benchmark.py                       # default model from OLLAMA env
    python3 benchmark.py --model qwen3:8b
    python3 benchmark.py --json results.json

Exit code is 0 always: a low score is a measurement, not an error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

# Tasks are (label, prompt, python expression that produces the truth).
# The expression is evaluated locally with math available, never by the model.
TASKS = [
    ("7-digit multiply", "Compute 4839201 x 7654 exactly. Give the full integer.",
     "4839201 * 7654"),
    ("factorial 25", "What is 25 factorial (25!)? Give the exact integer.",
     "math.factorial(25)"),
    ("integer sqrt", "What is the integer square root of 123456789012345? Give just the integer.",
     "math.isqrt(123456789012345)"),
    ("compound interest", "What is 1000 compounded at 7.5% annually for 12 years? Give the amount to two decimal places.",
     "round(1000 * 1.075 ** 12, 2)"),
    ("percent reduction", "What is 847392 reduced by 27.5%? Give the exact value to two decimal places.",
     "round(847392 * (1 - 0.275), 2)"),
    ("big division", "What is 987654321987 divided by 12345? Give the integer quotient.",
     "987654321987 // 12345"),
    ("modulo", "What is (123456789 x 987654321) mod 1000? Give the integer.",
     "(123456789 * 987654321) % 1000"),
    ("power of two", "What is 2 to the power 40? Give the exact integer.",
     "2 ** 40"),
]

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def truth_of(expr: str) -> str:
    """Compute the correct answer locally. This is the only source of truth."""
    # The expression is a fixed literal from TASKS above, never user input. The
    # namespace is restricted so a future edit cannot silently reach builtins.
    ns = {"math": math, "round": round, "abs": abs, "__builtins__": {}}
    value = eval(expr, ns)  # noqa: S307 - fixed literals above
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def last_number(text: str) -> str:
    """The conclusion of an answer is its final number, not any earlier one."""
    if not text:
        return ""
    found = NUM_RE.findall(text.replace(",", ""))
    return found[-1] if found else ""


def matches(answer: str, truth: str) -> bool:
    """Numeric comparison with tolerance, so 614359.2 == 614359.20."""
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


def post(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read() or b"{}")


def plain_answer(host: str, model: str, prompt: str, timeout: int) -> tuple[str, float]:
    """One shot, no harness: what you get from Ollama alone."""
    t0 = time.time()
    body = post(
        host.rstrip("/") + "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": prompt}],
         "temperature": 0.2, "stream": False},
        timeout=timeout,
    )
    text = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return text, time.time() - t0


def forge_answer(model: str, prompt: str, timeout: int) -> tuple[str, float]:
    """The same model, wrapped in the harness."""
    from forge.engine import Engine

    eng = Engine(
        model=model,
        host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        memory_path=os.environ.get("FORGE_MEMORY", "~/.forge/memory-bench.db"),
        attempts=2,
        verify=True,
        learn=False,  # benchmark runs must not pollute real memory
    )
    t0 = time.time()
    res = eng.solve(prompt)
    return res.answer, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce the FORGE benchmark locally.")
    ap.add_argument("--model", default=os.environ.get("FORGE_MODEL", "qwen3:8b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--only", choices=["forge", "plain", "both"], default="both")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--json", default="", help="write full results here")
    args = ap.parse_args(argv)

    print(f"FORGE benchmark  model={args.model}  host={args.host}")
    print(f"tasks={len(TASKS)}  truth computed locally, never by the model\n")

    rows = []
    f_ok = p_ok = 0
    for label, prompt, expr in TASKS:
        truth = truth_of(expr)
        rec = {"task": label, "prompt": prompt, "truth": truth}

        if args.only in ("plain", "both"):
            try:
                ptext, psecs = plain_answer(args.host, args.model, prompt, args.timeout)
            except Exception as exc:  # noqa: BLE001
                ptext, psecs = f"<error: {exc}>", 0.0
            rec["plain"] = ptext
            rec["plain_seconds"] = round(psecs, 1)
            rec["plain_ok"] = matches(ptext, truth)
            p_ok += rec["plain_ok"]

        if args.only in ("forge", "both"):
            try:
                ftext, fsecs = forge_answer(args.model, prompt, args.timeout)
            except Exception as exc:  # noqa: BLE001
                ftext, fsecs = f"<error: {exc}>", 0.0
            rec["forge"] = ftext
            rec["forge_seconds"] = round(fsecs, 1)
            rec["forge_ok"] = matches(ftext, truth)
            f_ok += rec["forge_ok"]

        rows.append(rec)

        mark = lambda ok: "correct" if ok else "WRONG"  # noqa: E731
        line = f"  {label:20s} truth={truth[:26]:28s}"
        if "forge_ok" in rec:
            line += f" forge={mark(rec['forge_ok']):8s}"
        if "plain_ok" in rec:
            line += f" one-shot={mark(rec['plain_ok'])}"
        print(line, flush=True)

    n = len(rows)
    print()
    if args.only in ("forge", "both"):
        print(f"  FORGE:    {f_ok}/{n}")
    if args.only in ("plain", "both"):
        print(f"  one-shot: {p_ok}/{n}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"model": args.model, "rows": rows}, fh, indent=2)
        print(f"\n  written to {args.json}")

    print("\nLatency note: the harness makes several passes, so it is slower by\n"
          "design. Compare correctness first, then decide if the trade is worth it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
