"""Tests for promoting text-form tool calls back into structure.

The defect: Qwen writes the call into the message body instead of tool_calls,
so the client executes nothing and the turn silently dies. Observed at 4/4 on
one phrasing. These tests pin both the repair and its refusal cases, because a
repair pass that fires too eagerly invents tool calls that were never made.
"""

import json

from forge.toolrepair import StreamRepair, extract, repair

XML = (
    "I'll check your workspace files to determine which VPS is production.\n\n"
    "<function=exec>\n"
    "<parameter=command>\n"
    'grep -n "vps-a" /Users/zaky/.openclaw/workspace/AGENTS.md\n'
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def test_extracts_a_single_call():
    calls = extract(XML)
    assert len(calls) == 1
    fn = calls[0]["function"]
    assert fn["name"] == "exec"
    args = json.loads(fn["arguments"])
    assert args["command"].startswith("grep -n")


def test_repair_promotes_and_cleans_text():
    payload = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": XML}, "finish_reason": "stop"}
        ]
    }
    out = repair(payload, offered_tools=True)
    msg = out["choices"][0]["message"]
    assert msg["tool_calls"], "must produce a structured call"
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert "<function" not in msg["content"], "raw markup must not reach the user"
    assert "workspace files" in msg["content"], "the prose lead-in is kept"


def test_never_invents_calls_when_no_tools_were_offered():
    payload = {"choices": [{"message": {"role": "assistant", "content": XML}}]}
    assert repair(payload, offered_tools=False) == payload


def test_leaves_structured_calls_alone():
    structured = [{"id": "call_x", "type": "function",
                   "function": {"name": "exec", "arguments": '{"command":"ls"}'}}]
    payload = {"choices": [{"message": {"role": "assistant", "content": XML,
                                        "tool_calls": structured}}]}
    out = repair(payload, offered_tools=True)
    assert out == payload, "must not overwrite a real tool call with a parsed one"


def test_plain_prose_is_untouched():
    payload = {"choices": [{"message": {"role": "assistant",
                                        "content": "The function of this is to sort."}}]}
    assert repair(payload, offered_tools=True) == payload


def test_uses_the_first_of_several_calls():
    two = ("<function=exec><parameter=command>ls</parameter></function>"
           "<function=exec><parameter=command>pwd</parameter></function>")
    calls = extract(two)
    assert len(calls) == 2
    assert json.loads(calls[0]["function"]["arguments"])["command"] == "ls"


def test_parameter_types_are_coerced():
    raw = "<function=f><parameter=n>42</parameter><parameter=b>true</parameter></function>"
    args = json.loads(extract(raw)[0]["function"]["arguments"])
    assert args["n"] == 42
    assert args["b"] is True


def test_refuses_calls_without_parameters():
    # A bare <function=exec></function> is almost always a syntax example.
    assert extract("<function=exec>\n</function>") == []


def test_repair_is_inert_without_content():
    payload = {"choices": [{"message": {"role": "assistant", "content": None}}]}
    assert repair(payload, offered_tools=True) == payload


def test_stream_holds_back_and_never_leaks_markup():
    r = StreamRepair()
    text = "I'll look it up.\n\n<function=exec>\n<parameter=command>\ngrep -n vps-a AGENTS.md\n</parameter>\n</function>"
    out = "".join(r.feed(ch) for ch in text)
    assert "<function" not in out
    assert out.startswith("I'll look it up.")
    calls = r.calls()
    assert len(calls) == 1
    assert json.loads(calls[0]["function"]["arguments"])["command"].startswith("grep -n")


def test_stream_plain_prose_comes_through_intact():
    r = StreamRepair()
    text = "The answer is 42 and there is nothing else."
    out = "".join(r.feed(ch) for ch in text) + r.tail()
    assert out == text, "no bytes lost, none duplicated"
    assert r.calls() == []
    assert r.markup is False


def test_stream_split_marker_across_chunks_is_still_caught():
    # Upstream chunks can split the tag; the hold-back must catch it anyway.
    r = StreamRepair()
    parts = ["Hello there\n\n<fun", "ction=exec>\n<parameter=command>\nls\n</parameter>\n</function>"]
    out = "".join(r.feed(p) for p in parts)
    assert "<fun" not in out
    assert r.markup and len(r.calls()) == 1


def test_stream_body_is_imported_where_needed():
    import inspect
    from forge import toolrepair
    assert hasattr(toolrepair, "StreamRepair")
