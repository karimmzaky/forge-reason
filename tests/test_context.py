"""Tests for workspace context injection.

The behaviour that matters is restraint: load the small identity files, index
the big ones, never blow the token budget, and stay completely inert when the
feature is off.
"""

import os

from forge.context import build_brief, inject, enabled


def _ws(tmp_path, **files):
    for name, body in files.items():
        p = tmp_path / name.replace("__", ".")
        p.write_text(body, encoding="utf-8")
    return str(tmp_path)


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("FORGE_CONTEXT_DIR", raising=False)
    assert enabled() is False
    assert build_brief() == ""
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert inject(body) == body


def test_missing_directory_is_a_noop():
    assert build_brief("/nonexistent/place/xyz") == ""


def test_small_files_are_included_whole(tmp_path):
    d = _ws(
        tmp_path,
        IDENTITY__md="# IDENTITY.md - Who Am I?\n\n- Name: Zak",
        SOUL__md="# SOUL.md\n\nAct like an operator.",
        USER__md="# USER.md\n\n- Always do exactly what I say.",
    )
    brief = build_brief(d)
    assert "Zak" in brief
    assert "Act like an operator." in brief
    assert "Always do exactly what I say." in brief


def test_large_memory_is_indexed_not_inlined(tmp_path):
    # 200 KB of memory. Inlining this would be ~50k tokens and would swallow a
    # 65536-token window whole. Only its headings may appear.
    big = "# MEMORY.md\n\n## Quran site\n\n" + ("filler line\n" * 15000) + "## SAEKA dashboard\n"
    d = _ws(tmp_path, MEMORY__md=big, IDENTITY__md="# IDENTITY.md")
    brief = build_brief(d)
    assert "Quran site" in brief
    assert "SAEKA dashboard" in brief
    assert "filler line" not in brief


def test_brief_respects_the_budget(tmp_path):
    d = _ws(
        tmp_path,
        IDENTITY__md="# IDENTITY.md\n" + ("x" * 40000),
        SOUL__md="# SOUL.md\n" + ("y" * 40000),
        USER__md="# USER.md\n" + ("z" * 40000),
        MEMORY__md="# MEMORY.md\n\n## A\n",
    )
    brief = build_brief(d, total_cap=3000)
    assert len(brief) <= 3000 + 40  # cap plus the truncation marker
    assert "truncated" in brief


def test_inject_merges_into_existing_system_turn(tmp_path):
    d = _ws(tmp_path, IDENTITY__md="# IDENTITY.md\n\n- Name: Zak")
    body = {
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "what is 2+2"},
        ]
    }
    out = inject(body, d)
    roles = [m["role"] for m in out["messages"]]
    assert roles.count("system") == 1, "must not add a second system turn"
    assert "You are a coding agent." in out["messages"][0]["content"]
    assert "Name: Zak" in out["messages"][0]["content"]
    # The original body must not be mutated.
    assert body["messages"][0]["content"] == "You are a coding agent."


def test_inject_creates_system_turn_when_absent(tmp_path):
    d = _ws(tmp_path, IDENTITY__md="# IDENTITY.md\n\n- Name: Zak")
    body = {"messages": [{"role": "user", "content": "hello"}]}
    out = inject(body, d)
    assert out["messages"][0]["role"] == "system"
    assert "Name: Zak" in out["messages"][0]["content"]
    assert out["messages"][1]["content"] == "hello"


def test_no_files_yields_no_brief(tmp_path):
    # An empty directory must not inject a bare header with no content.
    assert build_brief(str(tmp_path)) == ""


def test_brief_states_that_tools_exist(tmp_path):
    """The whole point: the model must be told it can inspect the machine."""
    d = _ws(tmp_path, IDENTITY__md="# IDENTITY.md")
    brief = build_brief(d)
    low = brief.lower()
    assert "tool" in low
    assert "access" in low
