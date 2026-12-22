"""Minimal tool layer: pull python out of model output and execute it.

Safety: runs in a temp dir with a hard timeout. This is local execution of
model-written code, so treat the machine as the trust boundary. No network
sandboxing is applied.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

ANSWER_TAG_RE = re.compile(r"</?answer>", re.I)
FENCE_RE = re.compile(r"```[ \t]*(python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)


def sanitize_code(code: str) -> str:
    """Strip answer markup that models append inside the code fence.

    Small models routinely emit the closing tag *inside* the block:

        print(result)
        <answer>75025</answer>

    Stripping the tags leaves `75025`, a harmless expression statement. Left
    alone it is a SyntaxError, which kills the run and silently disables the
    whole verification path. This is the single most common way tool use fails
    in practice, so it is handled here rather than upstream.
    """
    lines = []
    for line in (code or "").splitlines():
        if ANSWER_TAG_RE.search(line):
            line = ANSWER_TAG_RE.sub("", line).rstrip()
            if not line.strip():
                continue
        lines.append(line)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")


def extract_code(text: str, lang: str = "python") -> list[str]:
    """Return every fenced code block, sanitised and ready to execute."""
    blocks: list[str] = []
    aliases = {"python", "py", "python3"} if lang == "python" else {lang}
    for m in FENCE_RE.finditer(text or ""):
        fence_lang = (m.group(1) or "").lower()
        if fence_lang and fence_lang not in aliases:
            continue
        body = sanitize_code(m.group(2))
        if body.strip():
            blocks.append(body)
    return blocks


def run_python(code: str, timeout: int = 20) -> dict:
    code = sanitize_code(code)
    if not code.strip():
        return {"ok": False, "stdout": "", "stderr": "empty code", "code": -1}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as fh:
            fh.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=d,
            )
            return {
                "ok": proc.returncode == 0,
                "stdout": (proc.stdout or "")[-4000:],
                "stderr": (proc.stderr or "")[-2000:],
                "code": proc.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr": f"timeout after {timeout}s", "code": -1}
        except OSError as exc:
            return {"ok": False, "stdout": "", "stderr": f"exec failed: {exc}", "code": -1}

# ---- appended: safe arithmetic evaluation (no code execution) ----
import ast as _ast
import math as _math
import operator as _operator

_CALC_RE = re.compile(r"<calc>(.*?)</calc>", re.S | re.I)
_MAX_EXPR_LEN = 400
_MAX_EXPONENT = 10000
_MAX_RESULT_DIGITS = 4000

_BINOPS = {
    _ast.Add: _operator.add,
    _ast.Sub: _operator.sub,
    _ast.Mult: _operator.mul,
    _ast.Div: _operator.truediv,
    _ast.FloorDiv: _operator.floordiv,
    _ast.Mod: _operator.mod,
    _ast.Pow: _operator.pow,
}
_FUNCS = {
    "sqrt": _math.sqrt,
    "isqrt": _math.isqrt,
    "factorial": _math.factorial,
    "gcd": _math.gcd,
    "lcm": _math.lcm,
    "log": _math.log,
    "log10": _math.log10,
    "log2": _math.log2,
    "exp": _math.exp,
    "comb": _math.comb,
    "perm": _math.perm,
    "floor": _math.floor,
    "ceil": _math.ceil,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
}


def _safe_eval(node):
    """Evaluate one AST node, refusing anything that is not pure arithmetic."""
    if isinstance(node, _ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, _ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("only numeric literals allowed")
    if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.UAdd, _ast.USub)):
        val = _safe_eval(node.operand)
        return val if isinstance(node.op, _ast.UAdd) else -val
    if isinstance(node, _ast.BinOp):
        fn = _BINOPS.get(type(node.op))
        if fn is None:
            raise ValueError("operator not allowed")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, _ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return fn(left, right)
    if isinstance(node, _ast.Call):
        if not isinstance(node.func, _ast.Name) or node.keywords:
            raise ValueError("only simple function calls allowed")
        fn = _FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"function not allowed: {node.func.id}")
        return fn(*[_safe_eval(a) for a in node.args])
    raise ValueError("expression not allowed")


def safe_calc(expr: str) -> dict:
    """Evaluate a pure-arithmetic expression from model output.

    No names, no attributes, no imports, no code execution -- the model supplies
    an expression, not a program. Safe to call from an unauthenticated endpoint.
    """
    src = (expr or "").strip().rstrip("=").strip()
    if not src:
        return {"ok": False, "value": "", "error": "empty expression"}
    if len(src) > _MAX_EXPR_LEN:
        return {"ok": False, "value": "", "error": "expression too long"}
    try:
        tree = _ast.parse(src, mode="eval")
        value = _safe_eval(tree)
    except ZeroDivisionError:
        return {"ok": False, "value": "", "error": "division by zero"}
    except Exception as exc:
        return {"ok": False, "value": "", "error": str(exc)[:200]}
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return {"ok": False, "value": "", "error": "non-finite result"}
        if abs(value) < 1e15 and value.is_integer():
            text = str(int(value))
        else:
            text = repr(round(value, 10))
    else:
        text = str(value)
    if len(text.lstrip("-")) > _MAX_RESULT_DIGITS:
        return {"ok": False, "value": "", "error": "result too large"}
    return {"ok": True, "value": text, "error": ""}


def extract_calc(text: str) -> list[str]:
    """Every <calc>...</calc> expression in the model's output."""
    return [m.group(1).strip() for m in _CALC_RE.finditer(text or "") if m.group(1).strip()]
