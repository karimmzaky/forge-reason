# FORGE

**A local reasoning amplifier for Ollama models.** Free, MIT licensed, zero
dependencies — it works with the model you already have installed.

FORGE does not make your model bigger. It makes it *draft, check itself, compute
with a real calculator, and remember* — which is where most of the gap between a
small local model and a frontier model actually lives on exact work.

```
                  same model, same prompt
   ┌────────────────────────┐      ┌────────────────────────┐
   │  one-shot              │      │  FORGE                 │
   │  "4839201 × 7654 =     │      │  drafts → grades itself│
   │   36972371754"   ✗     │      │  → computes → 370392…  │
   └────────────────────────┘      └────────────────────────┘
```

## The honest pitch

Most "make your LLM better" projects overclaim. Here is the measured truth, and
you can reproduce all of it in about two minutes:

| Task | Correct answer | FORGE | One-shot |
|---|---|---|---|
| 4,839,201 × 7,654 | 37039244454 | ✅ | ❌ |
| 25! | 15511210043330985984000000 | ✅ | ❌ |
| √123456789012345 | 11111111 | ✅ | ❌ |
| $1,000 at 7.5% for 12y | 2381.78 | ✅ | ❌ |
| 847,392 − 27.5% | 614359.20 | ✅ | ❌ |
| 987,654,321,987 ÷ 12,345 | 80004400 | ✅ | ❌ |

**6/6 vs 0/6**, measured on a 30B local model. Every "correct" above was computed
by Python, not asserted by a model.

And here is what it does **not** do:

- On riddles and prose, FORGE and a single shot perform about the same. Riddles
  were tested and dropped from the benchmark for exactly this reason.
- A frontier model still beats a harnessed small model on most open-ended work.
- It is **2–10× slower**. Multiple drafts plus a grading pass cost time.
- It will not make a model that cannot reason into one that can.

If you want free, private, and correct-on-arithmetic, this is a good trade. If
you want the best possible answer regardless of cost, use a bigger model.

## Install

Requires Python 3.9+ and [Ollama](https://ollama.com/download). Nothing else —
no pip dependencies, no build step, no API key.

```bash
git clone https://github.com/karimmzaky/forge-reason.git
cd forge-reason
sh install.sh            # creates ~/.forge/venv, touches nothing global

ollama pull qwen3:8b
export OLLAMA_HOST=http://127.0.0.1:11434

forge ask "Compute 4839201 x 7654 exactly."
forge serve              # web UI + OpenAI-compatible API on 127.0.0.1:11500
```

The installer uses a private virtualenv on purpose: modern Python blocks global
`pip install` (PEP 668), and overriding that can break your system Python.

## Reproduce the benchmark

```bash
python3 benchmark.py --model qwen3:8b
```

Truths are computed locally by `benchmark.py`; neither column grades itself.
Expect lower scores on smaller models — that is the point of measuring.

## How it works

```
task
 ├─ route      heuristic mode pick (code / math / analysis / write / general)
 ├─ recall     vector search over past solved tasks → few-shot exemplars
 ├─ plan       decompose into 2–5 steps
 ├─ draft      N independent attempts at different temperatures
 ├─ verify     strict grader pass → PASS / FAIL + a named defect
 ├─ refine     one repair round with the defect attached
 ├─ tools      arithmetic runs through an AST-whitelisted calculator
 ├─ vote       prefer computed > PASS > REFINED > ungraded > FAIL
 └─ learn      store the winner + embedding for next time
```

Four ideas do the work, and none of them need a bigger model:

1. **More samples.** One answer is one draw from a distribution. Several
   independent drafts with voting beat a single draft, consistently.
2. **A critic.** A model asked to *grade* an answer catches errors it would
   never catch while *generating* it. This is the highest-yield trick here.
3. **Real computation.** Arithmetic is evaluated by a whitelisted AST parser
   (`tools.py`), so the number is computed rather than hallucinated. No
   model-written Python is ever executed — that would be an RCE on any endpoint.
4. **Local memory.** Solved tasks go into SQLite and come back as context.

Every stage is skippable: `forge ask --no-verify --attempts 1` is plain Ollama.

## Commands

```
forge ask "..."        solve one task        --json for machine-readable output
forge chat             interactive REPL
forge serve            local web UI + OpenAI-compatible /v1 endpoint
forge doctor           check your local stack
forge models           list installed models
forge stats            memory statistics
forge recent           last solved tasks
forge forget --yes     wipe episodic memory
```

## Use it from other tools

`forge serve` exposes an OpenAI-compatible endpoint, so anything that speaks the
OpenAI API can use it as a provider:

```bash
curl http://127.0.0.1:11500/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"forge-reason","messages":[{"role":"user","content":"2**40?"}]}'
```

There is also an MCP server (`mcp_server.py`) for agent frameworks.

## Privacy

Everything runs against your local Ollama. No telemetry, no network calls except
to the Ollama host you configure. The web UI binds to loopback by default.

## License

MIT. See [LICENSE](LICENSE).
