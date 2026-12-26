"""Repair tool calls that the model emitted as text instead of structure.

Qwen-family models occasionally write a tool call into the message body:

    I'll check your workspace files first.

    <function=exec>
    <parameter=command>
    grep -n "vps-a" /path/AGENTS.md
    </parameter>
    </function>
    </tool_call>

instead of returning it in ``tool_calls``. The client then sees prose that
looks like a plan and never executes anything, so the turn silently does
nothing. Observed on this shim at 4/4 on one phrasing and 0/4 on another, i.e.
it is real, intermittent, and not fixable by prompting.

The fix belongs in the proxy, not the client: parse the text form back into a
proper tool call. This is a normalisation, not an invention -- the model did
choose that command, it just serialised it in the wrong dialect.

Deliberately conservative:

  * only runs when the request actually offered tools; otherwise a mention of
    "<function=...>" is just prose about a function and must be left alone
  * only fires when there is no real ``tool_calls`` (never overwrite a
    structured call with a parsed one)
  * refuses anything it cannot parse with a name and at least one parameter
  * removes the XML from the visible text, so the user is not shown raw markup
"""

from __future__ import annotations

import json
import re
import uuid

# "<function=name>" ... "</function>", with any number of "<parameter=k>v</parameter>".
_FUNC_RE = re.compile(
    r"<function\s*=\s*([A-Za-z_][\w.\-]*)>\s*(.*?)</function>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z_][\w.\-]*)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
# Leftover wrapper tags to strip from the human-visible text.
_TAG_RE = re.compile(r"</?tool_call>|</?function[^>]*>|</?parameter[^>]*>", re.IGNORECASE)


def _coerce(value: str):
    """Turn a parameter body into the type a JSON schema would expect.

    Tool arguments are JSON, so a bare number or a true/false should not be
    sent as a string -- but anything ambiguous stays a string, because a
    wrongly typed value is worse than a quoted one.
    """
    v = value.strip()
    low = v.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if re.fullmatch(r"-?\d+", v):
        try:
            return int(v)
        except ValueError:
            return v
    if re.fullmatch(r"-?\d*\.\d+", v):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def extract(text: str) -> list[dict]:
    """Return tool_calls parsed out of ``text``. Empty when nothing usable."""
    if not text or "<function" not in text:
        return []
    calls = []
    for m in _FUNC_RE.finditer(text):
        name = m.group(1).strip()
        body = m.group(2)
        args = {pm.group(1).strip(): _coerce(pm.group(2)) for pm in _PARAM_RE.finditer(body)}
        if not name or not args:
            # A name with no arguments is usually a syntax example, not a call.
            continue
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "index": len(calls),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        })
    return calls


def repair(payload: dict, offered_tools: bool) -> dict:
    """Return ``payload`` with text-form tool calls promoted, or unchanged.

    ``offered_tools`` must reflect the *request*: without tools on the wire the
    model has no business calling anything, and a parsed fragment would be a
    hallucination rather than a mis-serialised call.
    """
    if not offered_tools:
        return payload
    try:
        choices = payload.get("choices") or []
        if not choices:
            return payload
        msg = choices[0].get("message") or {}
        if msg.get("tool_calls"):
            return payload  # already structured; nothing to do

        content = msg.get("content")
        if not isinstance(content, str) or "<function" not in content:
            return payload

        calls = extract(content)
        if not calls:
            return payload

        cleaned = _TAG_RE.sub("", content).strip()
        out = json.loads(json.dumps(payload))  # deep copy, keep the caller's intact
        new_msg = out["choices"][0]["message"]
        new_msg["tool_calls"] = calls
        new_msg["content"] = cleaned
        out["choices"][0]["finish_reason"] = "tool_calls"
        return out
    except Exception:
        return payload
