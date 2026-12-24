"""FORGE as an MCP server (stdio transport, newline-delimited JSON-RPC 2.0).

Exposes the reasoning loop to OpenClaw as first-class tools, so the agent calls
`forge_ask` instead of shelling out and parsing text.

Protocol: MCP 2024-11-05. Stdlib only.
"""
from __future__ import annotations

import json
import sys
import traceback

from . import __version__
from .engine import Engine

PROTOCOL = "2024-11-05"

TOOLS = [
    {
        "name": "forge_ask",
        "description": (
            "Solve a hard task using the local reasoning loop: multiple drafts, a strict "
            "critic pass, a repair round, code execution, and voting, backed by episodic "
            "memory. Slower than a raw model call (tens of seconds) but materially more "
            "reliable on maths, code, and multi-step logic. Use for problems where a wrong "
            "answer is costly; skip it for trivia."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The problem to solve."},
                "mode": {
                    "type": "string",
                    "enum": ["", "code", "math", "analysis", "write", "general"],
                    "description": "Force a reasoning mode. Empty means auto-detect.",
                },
                "attempts": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 7,
                    "description": "Independent drafts to sample (default 3).",
                },
            },
            "required": ["task"],
        },
    },
    {
        "name": "forge_stats",
        "description": "Report FORGE episodic memory statistics and the models in use.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "forge_recent",
        "description": "List recently solved tasks from FORGE memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10}
            },
        },
    },
]


class Server:
    def __init__(self) -> None:
        self.engine: Engine | None = None

    def engine_or_build(self) -> Engine:
        if self.engine is None:
            self.engine = Engine(
                model=__import__("os").environ.get("FORGE_MODEL", "qwen2.5:3b"),
                strong_model=__import__("os").environ.get("FORGE_STRONG", ""),
                memory_path=__import__("os").environ.get(
                    "FORGE_MEMORY", "~/.forge/memory.db"
                ),
                attempts=int(__import__("os").environ.get("FORGE_ATTEMPTS", "3")),
                embed_model=__import__("os").environ.get("FORGE_EMBED", ""),
            )
        return self.engine

    # ---------- handlers ----------
    def initialize(self, _params: dict) -> dict:
        return {
            "protocolVersion": PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "forge", "version": __version__},
        }

    def tools_list(self, _params: dict) -> dict:
        return {"tools": TOOLS}

    def tools_call(self, params: dict) -> dict:
        name = params.get("name", "")
        args = params.get("arguments") or {}
        eng = self.engine_or_build()

        if name == "forge_ask":
            task = (args.get("task") or "").strip()
            if not task:
                return self._error("task is required")
            n = args.get("attempts")
            res = eng.solve(task, mode=args.get("mode", ""), attempts=n)
            body = {
                "answer": res.answer,
                "mode": res.mode,
                "passed": res.passed,
                "total": res.total,
                "seconds": round(res.seconds, 1),
                "exemplars_used": res.exemplars,
                "verdicts": [a.verdict for a in res.attempts],
                "tool_runs": [a.tool for a in res.attempts if a.tool],
                "notes": res.notes,
            }
            return self._text(json.dumps(body, indent=2))

        if name == "forge_stats":
            st = eng.memory.stats()
            st["model"] = eng.model
            st["strong_model"] = eng.strong
            return self._text(json.dumps(st, indent=2))

        if name == "forge_recent":
            rows = eng.memory.recent(int(args.get("limit", 10)))
            lines = [f"- [{r.get('ts', 0):.0f}] {r['task'][:160]}" for r in rows]
            return self._text("\n".join(lines) if lines else "(memory is empty)")

        return self._error(f"unknown tool: {name}")

    # ---------- helpers ----------
    @staticmethod
    def _text(text: str) -> dict:
        return {"content": [{"type": "text", "text": text}]}

    @staticmethod
    def _error(msg: str) -> dict:
        return {"content": [{"type": "text", "text": msg}], "isError": True}

    def handle(self, req: dict) -> dict | None:
        method = req.get("method", "")
        rid = req.get("id")
        params = req.get("params") or {}

        if rid is None:  # notification, no reply
            return None

        table = {
            "initialize": self.initialize,
            "tools/list": self.tools_list,
            "tools/call": self.tools_call,
            "ping": lambda _p: {},
        }
        fn = table.get(method)
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            }
        try:
            result = fn(params)
            return {"jsonrpc": "2.0", "id": rid, "result": result}
        except Exception as exc:  # never kill the transport on a tool error
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }


def main() -> int:
    server = Server()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = server.handle(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)
