"""Workspace context for FORGE.

The problem this solves: FORGE is a model behind a shim. It has no idea where
it is running, what it is allowed to touch, or what the user's standing
instructions are. Asked to "update the website", it answers that it has no
access -- because nothing ever told it otherwise. That answer was correct
given an empty context, and useless.

The obvious fix, inlining the whole workspace, is wrong. A real MEMORY.md is
60-100 KB, i.e. 16-25k tokens. Loading that into a 65536-token window spends a
third of the budget on every single turn, including "what is 2+2". It also
drowns the actual request.

So this module builds a *brief*, not a dump:

  * the small identity files in full -- SOUL, IDENTITY, USER: a few hundred
    tokens each, and they are exactly the standing instructions a model needs
  * a section index of the large files (MEMORY, AGENTS) -- their headings, so
    the model knows what exists and can grep for the detail it wants
  * a pointer telling it how to read more, and that it has tools to do so

Everything is capped, and a file that is missing is simply skipped. If the
directory is unset the whole thing is a no-op, so this cannot change behaviour
for anyone who has not opted in.
"""

from __future__ import annotations

import os
import re

# Files small enough to include whole. Order matters: later files are appended
# after earlier ones, and the budget trims from the tail, so the most important
# identity comes first.
FULL_FILES = ("IDENTITY.md", "SOUL.md", "USER.md")

# Files far too big to inline. Only their headings are included.
INDEXED_FILES = ("AGENTS.md", "MEMORY.md")

# Default per-file ceiling for whole files. SOUL and USER are well under this;
# the cap exists so an unusually long file cannot crowd out the request.
FULL_FILE_CAP = 6000

# Default ceiling for the whole brief. ~4000 tokens at 4 chars/token, which is
# about 6% of a 65536 window -- cheap enough to pay on every turn.
TOTAL_CAP = 16000

MAX_HEADINGS = 60

# Files offered in the listing, so the model knows what exists instead of
# inventing plausible names. Asking it to read TOOLS.md when no such file is
# present produced exactly that failure: a confident grep against a path that
# never existed.
LIST_SUFFIXES = (".md",)
MAX_LISTED = 40


def _read(path: str, cap: int) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(cap)[:cap].strip()
    except OSError:
        return ""


def _headings(path: str) -> list[str]:
    """Top-level and second-level headings, as a readable outline."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(400_000)
    except OSError:
        return []
    out: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^(#{1,2})\s+(.{1,90})$", line.strip())
        if m:
            depth = len(m.group(1))
            out.append(("  " * (depth - 1)) + m.group(2).strip())
            if len(out) >= MAX_HEADINGS:
                out.append("  ... (more sections; grep the file)")
                break
    return out


def _listing(directory: str) -> list[str]:
    """Names of readable docs at the top level, sorted, capped."""
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    out = [
        n for n in names
        if n.lower().endswith(LIST_SUFFIXES) and os.path.isfile(os.path.join(directory, n))
    ]
    return out[:MAX_LISTED]


def context_dir() -> str:
    return os.environ.get("FORGE_CONTEXT_DIR", "").strip()


def enabled() -> bool:
    return bool(context_dir())


def build_brief(directory: str = "", total_cap: int = 0) -> str:
    """Assemble the system block. Returns "" when disabled or empty."""
    root = directory or context_dir()
    if not root or not os.path.isdir(root):
        return ""
    cap = total_cap or int(os.environ.get("FORGE_CONTEXT_BUDGET", TOTAL_CAP))

    # Collect file content first. An empty directory must produce no brief at
    # all -- emitting a bare header would inject instructions into a workspace
    # that has nothing to say, which is worse than staying inert.
    parts: list[str] = []
    found = False

    header = [
        "## Where you are",
        "",
        "You are running as FORGE inside an OpenClaw workspace on the user's own",
        "machine. You have real access: shell execution and file reading through",
        "your tools. You are not a hosted chatbot and you are not sandboxed away",
        "from the host.",
        "",
        f"Workspace directory: {root}",
        "",
        "When a request touches this machine or the user's infrastructure, look it",
        "up instead of assuming. Use your exec/read tools to inspect a file or run a",
        "command, and tell the user what you found. Do not answer that you lack",
        "access to something you can inspect -- check first, then say what happened.",
        "The exception is a credential or permission that is genuinely absent: state",
        "precisely which one and do the rest.",
    ]
    for name in FULL_FILES:
        body = _read(os.path.join(root, name), FULL_FILE_CAP)
        if body:
            found = True
            parts.append(f"## {name}\n\n{body}")

    for name in INDEXED_FILES:
        path = os.path.join(root, name)
        heads = _headings(path)
        if heads:
            found = True
            listing = "\n".join(f"- {h}" if not h.startswith(" ") else f"  {h.strip()}"
                                for h in heads)
            parts.append(
                f"## {name} (outline only)\n\n"
                f"This file is too large to include in full. Its sections:\n\n"
                f"{listing}\n\n"
                f"Read the detail you need with a tool, e.g. "
                f"`grep -n -A20 '<heading>' {os.path.join(root, name)}`."
            )

    if not found:
        return ""
    parts.insert(0, "\n".join(header))

    brief = "\n\n".join(parts).strip()
    if not brief:
        return ""

    # Append a real listing last, so it survives truncation least often but is
    # still present in the normal case. Naming only files that exist is the
    # whole point: it stops the model guessing at paths.
    listed = _listing(root)
    if listed:
        brief += (
            "\n\n## Files actually present\n\n"
            + ", ".join(listed)
            + "\n\nRead these by path. Do not assume a file exists because a name "
            "seems likely -- check the list above first."
        )
    if len(brief) > cap:
        brief = brief[:cap].rstrip() + "\n\n... (context truncated to fit)"
    return brief


def inject(body: dict, directory: str = "") -> dict:
    """Return a copy of an OpenAI-style body with the brief in the system turn.

    Merges into a leading system message when one exists rather than adding a
    second; some clients reject multiple system turns, and prepending would
    displace the client's own instructions below ours. Best-effort: on any
    failure the caller's body is returned unchanged.
    """
    try:
        if not body.get("messages"):
            return body
        brief = build_brief(directory)
        if not brief:
            return body
        out = dict(body)
        msgs = list(body["messages"])
        for i, msg in enumerate(msgs):
            if msg.get("role") in ("system", "developer"):
                merged = dict(msg)
                content = merged.get("content")
                base = content if isinstance(content, str) else ""
                merged["content"] = (brief + "\n\n" + base) if base else brief
                msgs[i] = merged
                break
        else:
            msgs.insert(0, {"role": "system", "content": brief})
        out["messages"] = msgs
        return out
    except Exception:
        return body
