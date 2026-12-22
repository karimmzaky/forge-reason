"""Ollama transport + mock backend (stdlib only, runs on macOS out of the box)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MOCK = os.environ.get("FORGE_MOCK") == "1"


class LLMError(RuntimeError):
    pass


def _hash_embed(text: str, dim: int = 256) -> list[float]:
    """Dependency-free embedding fallback (char/word hashing)."""
    v = [0.0] * dim
    for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
        h = int(hashlib.blake2b(tok.encode(), digest_size=8).hexdigest(), 16)
        v[h % dim] += 1.0
        v[(h >> 11) % dim] += 0.5
        v[(h >> 23) % dim] += 0.25
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _res(text: str, tokens: int = 40) -> dict:
    return {
        "text": text,
        "raw": {},
        "eval_count": tokens,
        "prompt_eval_count": 120,
        "seconds": 0.01,
    }


def _mock_chat(model: str, messages: list, temperature: float, seed) -> dict:
    """Deterministic fake model so the pipeline can be smoke-tested without Ollama."""
    prompt = "\n".join(str(m.get("content", "")) for m in messages)
    key = f"{model}|{prompt}|{seed}|{round(temperature, 3)}"
    h = int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16)

    if re.search(r"VERDICT|strict grader", prompt, re.I):
        return _res("VERDICT: PASS\nNOTE: mock backend", 20)
    if "execution output" in prompt.lower():
        return _res("<answer>mock-tool-result</answer>", 20)
    if "```" in prompt or "python" in prompt.lower():
        return _res("Working (mock).\n```python\nprint(42)\n```\n<answer>42</answer>", 50)
    return _res(f"Mock reasoning.\n<answer>{h % 997}</answer>", 30)


class Ollama:
    """Thin, dependency-free client for a local Ollama daemon."""

    def __init__(self, host: str | None = None, timeout: int = 900):
        self.host = (host or DEFAULT_HOST).rstrip("/")
        self.timeout = timeout

    # ---------------- transport ----------------
    def _req(self, path: str, payload: dict | None = None, method: str = "POST") -> dict:
        url = f"{self.host}{path}"
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code} {e.reason}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, OSError) as e:
            raise LLMError(f"cannot reach Ollama at {self.host} ({e})") from e

    # ---------------- api ----------------
    def health(self) -> dict:
        if MOCK:
            return {"ok": True, "mock": True, "host": self.host}
        try:
            v = self._req("/api/version", method="GET")
            return {"ok": True, "host": self.host, **v}
        except LLMError as e:
            return {"ok": False, "host": self.host, "error": str(e)}

    def models(self) -> list[str]:
        if MOCK:
            return ["forge-mock:small", "forge-mock:large"]
        tags = self._req("/api/tags", method="GET")
        return sorted(m.get("name", "") for m in tags.get("models", []) if m.get("name"))

    def chat(
        self,
        model: str,
        messages: list,
        *,
        temperature: float = 0.7,
        num_predict: int = 1024,
        seed: int | None = None,
        stop: list[str] | None = None,
        draft: str | None = None,
        think: bool | None = None,
    ) -> dict:
        if MOCK:
            return _mock_chat(model, messages, temperature, seed)

        opts: dict = {"temperature": temperature, "num_predict": num_predict}
        if seed is not None:
            opts["seed"] = seed
        if stop:
            opts["stop"] = stop
        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": opts,
        }
        # Keep the model resident between calls. forge.zak-technologies.com is a
        # synchronous public endpoint, so a 10-minute idle eviction meant every
        # cold request paid a ~57s reload of qwen3-coder:30b on the Mac.
        keep_alive = os.environ.get("FORGE_KEEP_ALIVE", "-1").strip()
        if keep_alive:
            payload["keep_alive"] = (
                int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive
            )
        if draft:
            payload["draft_model"] = draft
        if think is not None:
            # Thinking models (qwen3:*) otherwise burn the whole token budget on
            # reasoning and return empty content for constrained replies.
            payload["think"] = think

        t0 = time.time()
        out = self._req("/api/chat", payload)
        content = (out.get("message") or {}).get("content", "") or ""
        return {
            "text": content.strip(),
            "raw": out,
            "eval_count": out.get("eval_count", 0),
            "prompt_eval_count": out.get("prompt_eval_count", 0),
            "seconds": round(time.time() - t0, 2),
        }

    def embed(self, model: str, text: str) -> list[float]:
        if MOCK:
            return _hash_embed(text)
        try:
            out = self._req("/api/embeddings", {"model": model, "prompt": text})
            vec = out.get("embedding") or []
            if vec:
                return [float(x) for x in vec]
        except LLMError:
            pass
        return _hash_embed(text)


def pick_models(available: list[str], want: str, strong: str) -> tuple[str, str]:
    """Return (main, strong) that actually exist locally."""

    def has(name: str) -> bool:
        base = name.split(":")[0]
        return any(m == name or m.split(":")[0] == base for m in available)

    main = want if has(want) else None
    if main is None:
        prefer = [m for m in available if re.search(r"qwen3|qwen2\.5|llama3|mistral|gemma", m)]
        pool = prefer or available
        main = max(pool, key=lambda m: _size_hint(m)) if pool else want

    hard = strong if has(strong) else main
    return main, hard


def _size_hint(name: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*b", name.lower())
    return float(m.group(1)) if m else 0.0
