"""FORGE command line: one binary, seven verbs."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .engine import Engine


def _engine(args) -> Engine:
    return Engine(
        model=args.model,
        strong_model=getattr(args, "strong", "") or "",
        host=getattr(args, "host", None),
        memory_path=getattr(args, "memory", "~/.forge/memory.db"),
        temperature=getattr(args, "temperature", 0.7),
        attempts=getattr(args, "attempts", 3),
        verify=not getattr(args, "no_verify", False),
        plan=not getattr(args, "no_plan", False),
        tools=not getattr(args, "no_tools", False),
        learn=not getattr(args, "no_learn", False),
        verbose=getattr(args, "verbose", False),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="forge",
        description="Local reasoning amplifier for Ollama models.",
    )
    p.add_argument("--version", action="version", version=f"forge {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-m", "--model", default=os.environ.get("FORGE_MODEL", "qwen3:8b"))
        sp.add_argument("--strong", default=os.environ.get("FORGE_STRONG", ""),
                        help="model used for grading/repair; defaults to main")
        sp.add_argument("--host", default=None, help="Ollama host, default from OLLAMA_HOST")
        sp.add_argument("--memory", default=os.environ.get("FORGE_MEMORY", "~/.forge/memory.db"))
        sp.add_argument("--attempts", type=int, default=3, help="parallel candidates")
        sp.add_argument("--temperature", type=float, default=0.7)
        sp.add_argument("--no-verify", action="store_true")
        sp.add_argument("--no-plan", action="store_true")
        sp.add_argument("--no-tools", action="store_true")
        sp.add_argument("--no-learn", action="store_true")
        sp.add_argument("-v", "--verbose", action="store_true")

    s = sub.add_parser("ask", help="solve one task")
    common(s)
    s.add_argument("task", nargs="+")
    s.add_argument("--mode", default="", choices=["", "code", "math", "analysis", "write", "general"])
    s.add_argument("--json", action="store_true", help="emit machine-readable result")

    s = sub.add_parser("chat", help="interactive REPL")
    common(s)

    s = sub.add_parser("doctor", help="check the local stack")
    common(s)

    s = sub.add_parser("models", help="list local models")
    common(s)

    s = sub.add_parser("stats", help="memory statistics")
    common(s)

    s = sub.add_parser("recent", help="last solved tasks")
    common(s)
    s.add_argument("-n", type=int, default=10)

    s = sub.add_parser("forget", help="wipe episodic memory")
    common(s)
    s.add_argument("--yes", action="store_true")

    s = sub.add_parser("serve", help="local web UI + OpenAI-compatible API")
    common(s)
    s.add_argument("--port", type=int, default=int(os.environ.get("FORGE_API_PORT", "11500")))
    s.add_argument("--bind", default=os.environ.get("FORGE_API_HOST", "127.0.0.1"),
                   help="bind address; defaults to loopback only")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eng = _engine(args)

    if args.cmd == "models":
        health = eng.llm.health()
        print(json.dumps(health, indent=2))
        for m in eng.llm.models():
            mark = " <-" if m == eng.model else ""
            print(f"  {m}{mark}")
        return 0

    if args.cmd == "doctor":
        h = eng.llm.health()
        st = eng.memory.stats()
        print(f"forge {__version__}")
        print(f"ollama   {h.get('host')}  ok={h.get('ok')}  version={h.get('version', '-')}")
        print(f"main     {eng.model}")
        print(f"strong   {eng.strong}")
        print(f"memory   {st['episodes']} episodes / {st['vectors']} vectors / {st['db_bytes']} bytes")
        if not h.get("ok"):
            print("\nOllama is not reachable. Start it with:  ollama serve")
            print("Then pull a model:                      ollama pull qwen3:8b")
            return 2
        return 0

    if args.cmd == "stats":
        print(json.dumps(eng.memory.stats(), indent=2))
        return 0

    if args.cmd == "recent":
        rows = eng.memory.recent(args.n)
        if not rows:
            print("(memory is empty)")
        for r in rows:
            print(f"- {r['task'][:110]}")
        return 0

    if args.cmd == "forget":
        if not args.yes:
            print("refusing without --yes")
            return 1
        eng.memory.clear()
        print("memory cleared")
        return 0

    if args.cmd == "serve":
        # Reuse the same HTTP shim the hosted demo runs: web UI, comparison
        # page, and an OpenAI-compatible /v1 endpoint. Loopback by default so a
        # default install never exposes inference to the local network.
        os.environ["FORGE_API_PORT"] = str(args.port)
        os.environ["FORGE_API_HOST"] = args.bind
        os.environ.setdefault("FORGE_API_MODEL", "forge-reason")
        try:
            from .openai_server import main as serve_main
        except Exception as exc:
            print(f"serve unavailable: {exc}", file=sys.stderr)
            return 1
        return serve_main()

    if args.cmd == "ask":
        task = " ".join(args.task).strip()
        res = eng.solve(task, mode=args.mode)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(res.answer)
            print(
                f"\n[{res.mode} · {res.passed}/{res.total} passed · "
                f"{res.seconds:.1f}s · {res.exemplars} exemplars]",
                file=sys.stderr,
            )
        return 0

    if args.cmd == "chat":
        print(f"forge {__version__} · model={eng.model} · /exit to quit")
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in ("/exit", "/quit"):
                return 0
            if line == "/stats":
                print(json.dumps(eng.memory.stats()))
                continue
            res = eng.solve(line)
            print(f"\n{res.answer}")
            print(f"[{res.mode} · {res.passed}/{res.total} · {res.seconds:.1f}s]", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
