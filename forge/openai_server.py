"""OpenAI-compatible HTTP shim so FORGE appears as a model provider in OpenClaw.

Two modes, chosen per request, because an agent and a one-shot question want
different things:

  passthrough  - full fidelity. System prompt, entire message history, and tool
                 schemas are forwarded verbatim to Ollama's native /v1 endpoint
                 and the reply (including tool_calls) is returned untouched.
                 Used whenever the client supplies tools or multi-turn history.

  harness      - the FORGE reasoning loop (plan / draft xN / grade / refine /
                 tools / vote / learn). Only for a self-contained single-turn
                 question with no tools, which is what it was designed for.

An earlier version flattened every request to just the last user message. That
silently dropped the system prompt, the conversation, and every tool definition,
so OpenClaw's agent loop lost memory and could never call a tool. Correctness of
the agent loop outranks showing off the harness.

Stdlib only.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import hmac
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from . import context as workspace_context
from . import toolrepair as tool_repair
from .webui import PAGE as WEBUI_PAGE
from .compare_webui import PAGE as COMPARE_PAGE
from .landing import PAGE as LANDING_PAGE
from .engine import Engine

MODEL_ID = os.environ.get("FORGE_API_MODEL", "forge-reason")
MODEL_NAME = os.environ.get("FORGE_API_MODEL_NAME", "FORGE Reason (local harness)")
PORT = int(os.environ.get("FORGE_API_PORT", "11500"))
HOST = os.environ.get("FORGE_API_HOST", "127.0.0.1")

# Public exposure is opt-in and always authenticated. The loopback listener
# stays keyless so the local agent config never changes; the public listener
# (normally reachable only via a reverse tunnel) demands a bearer token.
PUBLIC_PORT = int(os.environ.get("FORGE_API_PUBLIC_PORT", "0") or 0)
PUBLIC_HOST = os.environ.get("FORGE_API_PUBLIC_HOST", "127.0.0.1")


# Releases offered at /download/. Whitelisted so the handler cannot be turned
# into an arbitrary-file reader.
_DIST_DIR = os.environ.get(
    "FORGE_DIST_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist"),
)
_RELEASES = {
    "forge-0.1.0.tar.gz",
}


def _load_token() -> str:
    tok = os.environ.get("FORGE_API_TOKEN", "")
    path = os.environ.get("FORGE_API_TOKEN_FILE", "")
    if not tok and path:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                tok = fh.read().strip()
        except OSError:
            tok = ""
    return tok.strip()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
UPSTREAM_URL = f"{OLLAMA_HOST}/v1/chat/completions"
UPSTREAM_MODEL = os.environ.get("FORGE_UPSTREAM_MODEL", "qwen2.5:3b")

_engine: Engine | None = None
_engine_lock = threading.Lock()
_solve_lock = threading.Lock()
# Rate-limit state for the public comparison demo.
_compare_lock = threading.Lock()
_compare_hits: dict = {}

# Background job store for the comparison demo.
#
# A harness run takes 12-100s. Holding one HTTP request open that long gets
# aborted by phone browsers (iOS Safari shows "Load failed") and by any proxy
# with a read timeout. So POST returns a job id immediately and the page polls;
# every individual request stays sub-second.
_compare_jobs: dict = {}
_compare_jobs_lock = threading.Lock()
_COMPARE_JOB_TTL = 900.0


def get_engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine(
                model=os.environ.get("FORGE_MODEL", "qwen2.5:3b"),
                strong_model=os.environ.get("FORGE_STRONG", ""),
                memory_path=os.environ.get("FORGE_MEMORY", "~/.forge/memory.db"),
                attempts=int(os.environ.get("FORGE_ATTEMPTS", "2")),
            )
        return _engine


def flatten_content(content) -> str:
    """Text of one message, tolerant of string or block-list shapes."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                parts.append(str(p.get("text", "")))
        return "\n".join(x for x in parts if x)
    return ""


def last_user_text(messages) -> str:
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        got = flatten_content(msg.get("content")).strip()
        if got:
            return got
    return ""


def system_text(messages) -> str:
    parts = []
    for msg in messages or []:
        if msg.get("role") in ("system", "developer"):
            got = flatten_content(msg.get("content")).strip()
            if got:
                parts.append(got)
    return "\n\n".join(parts)


def count_user_turns(messages) -> int:
    return sum(1 for m in messages or [] if m.get("role") == "user")


# ---------- cross-session recall ----------
# Agent traffic never reaches the harness, so without this the episodic memory is
# write-only. Recall is best-effort: any failure returns None and the request is
# forwarded exactly as it arrived.
# Measured on this store: genuinely relevant hits score 0.75-1.00, unrelated
# chatter 0.40-0.67. 0.72 sits in the gap, so idle turns get no injected noise.
RECALL_MIN_SIM = float(os.environ.get("FORGE_RECALL_MIN_SIM", "0.72"))
RECALL_TOP_K = int(os.environ.get("FORGE_RECALL_TOP_K", "3"))
RECALL_MAX_CHARS = int(os.environ.get("FORGE_RECALL_MAX_CHARS", "900"))
RECALL_MAX_ANSWER = int(os.environ.get("FORGE_RECALL_MAX_ANSWER", "220"))


def _last_real_user_text(messages):
    """Last user string that is a genuine question, not tool plumbing."""
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        txt = flatten_content(msg.get("content")).strip()
        if not txt:
            continue
        low = txt.lower()
        if low.startswith("[tool") or low.startswith("tool result"):
            continue
        return txt
    return ""


def recall_block(messages):
    """Similar past episodes as a compact prompt block, or None.

    Gated three ways so irrelevant history cannot pollute every turn:
    a similarity floor, a cap on how many episodes, and a hard character budget.
    """
    if RECALL_MIN_SIM > 1.0 or RECALL_TOP_K < 1:
        return None
    task = _last_real_user_text(messages)
    # Very short prompts ("ok", "yes") match almost anything; skip them.
    if len(task) < 12:
        return None

    try:
        eng = get_engine()
        vec = eng.llm.embed(eng.embed_model, task)
        if not vec:
            return None
        hits = eng.memory.search_vec(vec, k=RECALL_TOP_K, min_sim=RECALL_MIN_SIM)
    except Exception:
        return None
    if not hits:
        return None

    lines = []
    used = 0
    cur = task.strip().lower()
    for h in hits:
        prev = (h.get("task") or "").strip().replace("\n", " ")
        ans = (h.get("answer") or "").strip().replace("\n", " ")
        if not prev or not ans:
            continue
        # A near-verbatim repeat of the current question would inject its own
        # earlier answer back at the model. That is not memory, it is an echo.
        if h.get("sim", 0) >= 0.985 or prev.strip().lower() == cur:
            continue
        entry = f"- Q: {prev[:180]}\n  A: {ans[:RECALL_MAX_ANSWER]}"
        if used + len(entry) > RECALL_MAX_CHARS:
            break
        lines.append(entry)
        used += len(entry)
    if not lines:
        return None

    return (
        "Notes from this assistant's own earlier sessions (retrieved by similarity;\n"
        "they may be unrelated, and your current instructions take precedence):\n"
        + "\n".join(lines)
    )


def apply_recall(body):
    """Return a shallow copy of body with recall injected, or body unchanged."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return body

    block = recall_block(messages)
    if not block:
        return body

    out = dict(body)
    new_msgs = list(messages)
    # Append to an existing leading system message rather than adding a second
    # one: some clients reject multiple system turns, and prepending would
    # displace instruction priority.
    for i, msg in enumerate(new_msgs):
        if msg.get("role") in ("system", "developer"):
            merged = dict(msg)
            base = flatten_content(msg.get("content"))
            merged["content"] = (base + "\n\n" + block) if base else block
            new_msgs[i] = merged
            break
    else:
        new_msgs.insert(0, {"role": "system", "content": block})

    out["messages"] = new_msgs
    return out


# Recall is useless unless agent turns are also recorded; passthrough is a pure
# proxy by nature, so storing happens here. Kept deliberately cheap and capped.
LEARN_PASSTHROUGH = os.environ.get("FORGE_LEARN_PASSTHROUGH", "1") not in ("0", "false", "False", "")
PASSTHROUGH_MAX_EPISODES = int(os.environ.get("FORGE_MAX_EPISODES", "400"))
STORE_MIN_CHARS = 12


def record_episode(user_text, answer_text, model_id=""):
    """Store one completed turn for later recall. Best-effort; never raises."""
    if not LEARN_PASSTHROUGH:
        return
    task = (user_text or "").strip()
    answer = (answer_text or "").strip()
    if len(task) < STORE_MIN_CHARS or not answer:
        return
    # Do not memorise tool plumbing or the assistant's own meta-answers.
    low = task.lower()
    if low.startswith("[tool") or low.startswith("tool result"):
        return
    try:
        eng = get_engine()
        vec = eng.llm.embed(eng.embed_model, task)
        if not vec:
            return
        eng.memory.add(task, answer[:2000], vec, model=model_id or eng.model,
                       score=0.5, meta={"route": "passthrough"})
        _prune_episodes(eng.memory)
    except Exception:
        return


def _prune_episodes(memory, keep=None):
    """Keep the episodic store bounded; chat turns accumulate fast."""
    keep = keep or PASSTHROUGH_MAX_EPISODES
    try:
        with memory._lock:
            total = memory.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            if total <= keep:
                return
            doomed = [
                r[0] for r in memory.db.execute(
                    "SELECT id FROM episodes ORDER BY ts ASC LIMIT ?", (total - keep,)
                ).fetchall()
            ]
            for eid in doomed:
                memory.db.execute("DELETE FROM vectors WHERE episode_id=?", (eid,))
                memory.db.execute("DELETE FROM episodes WHERE id=?", (eid,))
            memory.db.commit()
    except Exception:
        return


def wants_harness(body: dict) -> bool:
    """Harness only for a bare, self-contained question.

    An agent call always carries a system prompt (persona, tool rules, workspace
    context). A bare question does not. Requiring "no system prompt" is what
    separates ``curl "what's 2+2"`` from an OpenClaw turn, and it matters: the
    harness runs several 30B drafts and ignores max_tokens and stream, so
    routing ordinary agent traffic into it made every turn take ~60-90s.

    Anything with tools, history, or a system prompt goes straight through,
    because the harness collapses context into one prompt and cannot emit
    tool_calls.
    """
    if body.get("tools") or body.get("functions"):
        return False
    if os.environ.get("FORGE_API_FORCE_HARNESS", "").lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("FORGE_API_FORCE_PASSTHROUGH", "").lower() in ("1", "true", "yes"):
        return False
    messages = body.get("messages") or []
    if system_text(messages):
        return False
    return count_user_turns(messages) <= 1


def _forge_payload(res) -> dict:
    """Shape a harness Result for the comparison UI.

    Carries each draft's full reasoning text, not just the extracted answer. The
    engine's extractor deliberately reduces output to the bare answer ("0.05"),
    which reads as less informative than the plain model and hides the work. The
    reasoning is exactly what is being demonstrated, so it is included.
    """
    best_text = ""
    for a in res.attempts:
        if (a.answer or "").strip() == (res.answer or "").strip():
            best_text = a.text or ""
            break
    if not best_text and res.attempts:
        best_text = res.attempts[-1].text or ""

    drafts = []
    for i, a in enumerate(res.attempts):
        drafts.append({
            "i": i + 1,
            "verdict": a.verdict or "?",
            "seconds": round(a.seconds, 1),
            "answer": (a.answer or "")[:400],
            "text": (a.text or "")[:1800],
            "note": (a.note or "")[:240],
            "model": a.model,
        })

    verdicts = [a.verdict or "?" for a in res.attempts]
    return {
        "answer": (res.answer or "").strip() or "(no answer produced)",
        "text": best_text[:4000],
        "seconds": round(res.seconds, 1),
        "passed": res.passed,
        "total": res.total,
        "mode": res.mode,
        "verdicts": verdicts,
        "drafts": drafts,
        # Value signals the UI turns into plain-English "added value" lines.
        "repaired": sum(1 for v in verdicts if v == "REFINED"),
        "failed": sum(1 for v in verdicts if v not in ("PASS", "TOOL", "REFINED")),
        "unique_drafts": len({(a.answer or "").strip().lower() for a in res.attempts}),
    }


def _answers_agree(a: str, b: str) -> bool:
    """Loose agreement check between the plain and harness final answers."""
    def norm(x: str) -> str:
        x = (x or "").lower()
        x = re.sub(r"[^a-z0-9.$ ]+", " ", x)
        return re.sub(r"\s+", " ", x).strip()

    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    fa = re.findall(r"\d+(?:\.\d+)?", na)
    fb = re.findall(r"\d+(?:\.\d+)?", nb)
    if fa and fb and fa[-1] == fb[-1]:
        return True
    return na in nb or nb in na


def approx_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"forge/{__version__}"

    def log_message(self, fmt, *args):  # keep stderr quiet; the launcher logs
        pass

    # ---------- auth ----------
    def _required_token(self) -> str:
        """Token this connection must present, or "" when the listener is open.

        Only the public listener sets ``required_token``, so the loopback
        listener that the local agent talks to stays keyless.
        """
        return getattr(self.server, "required_token", "") or ""

    def _auth_ok(self) -> bool:
        want = self._required_token()
        if not want:
            return True
        hdr = self.headers.get("Authorization") or ""
        if not hdr.lower().startswith("bearer "):
            return False
        got = hdr[len("bearer "):].strip()
        return hmac.compare_digest(got, want)

    def _deny(self) -> None:
        # Drain the request body BEFORE replying. This connection is HTTP/1.1
        # keep-alive, so leaving unread body bytes in the socket makes the next
        # request line parse as garbage: the client's JSON body got executed as
        # a method name, producing "501 Unsupported method ('{"model":...')" on
        # the following request over the same connection. Draining keeps the
        # stream framed correctly whether or not the client reuses the socket.
        try:
            self._read_body()
        except Exception:
            self.close_connection = True
        self._send(401, {
            "error": {
                "message": "unauthorized: send 'Authorization: Bearer <token>'",
                "type": "unauthorized",
            }
        })

    # ---------- plumbing ----------
    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        raw = self._read_body()
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def _read_body(self) -> bytes:
        """Read the request body, honouring both framing styles.

        HTTP/1.1 clients may send either Content-Length or chunked transfer
        encoding. Reading only Content-Length silently treated chunked bodies as
        empty, which surfaced to the client as a bogus "no messages" 400.
        """
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            while True:
                line = self.rfile.readline(65536).strip()
                if not line:
                    break
                try:
                    size = int(line.split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    # consume trailers up to the blank line
                    while True:
                        trailer = self.rfile.readline(65536)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)  # trailing CRLF
            return b"".join(chunks)

        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return b""
        # Cap generously but not unboundedly; agent prompts can be large.
        limit = int(os.environ.get("FORGE_MAX_BODY", str(32 * 1024 * 1024)))
        if length > limit:
            return b""
        return self.rfile.read(length)

    def _download(self, path: str) -> None:
        """Serve a release tarball from ./dist. Path-traversal safe.

        Only files literally named in _RELEASES are reachable, so a crafted
        path cannot walk out of the directory and read anything else.
        """
        name = path[len("/download/"):]
        if name not in _RELEASES:
            self._send(404, {"error": {"message": "no such release", "type": "not_found"}})
            return
        full = os.path.join(_DIST_DIR, name)
        try:
            with open(full, "rb") as fh:
                body = fh.read()
        except OSError:
            self._send(404, {"error": {"message": "release file missing", "type": "not_found"}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    # ---------- routes ----------
    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/") or "/"
        # The chat UI is a static shell with no secrets in it: the browser
        # supplies the bearer token, which it keeps in its own localStorage.
        # Serving it unauthenticated is what lets a human open the URL at all;
        # it does NOT expose inference, because /v1/* stays token-gated below.
        # Landing page first: a visitor should learn what this is and be able
        # to take it home before being shown a benchmark.
        if path in ("/", "/home", "/index.html"):
            body = LANDING_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/compare", "/vs"):
            body = COMPARE_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # The download is public and unauthenticated by design: the whole point
        # is a free, frictionless grab. It is a static tarball, no inference.
        if path.startswith("/download/"):
            self._download(path)
            return
        if path in ("/api/compare/job", "/api/compare/status"):
            self._compare_job_status()
            return
        if path in ("/chat", "/ui"):
            body = WEBUI_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # /health stays open so tunnels and load balancers can probe it;
        # everything else on the public listener needs the token.
        if path not in ("/health", "/healthz") and not self._auth_ok():
            self._deny()
            return
        if path in ("/health", "/healthz"):
            eng = get_engine()
            payload = {
                "ok": True,
                "version": __version__,
                "model": eng.model,
            }
            # On the authenticated (public) listener, omit the upstream URL: it
            # names an internal tailnet address and /health has to stay open for
            # tunnel and load-balancer probes.
            if not self._required_token():
                payload["upstream"] = UPSTREAM_URL
            self._send(200, payload)
            return
        if path in ("/v1/models", "/models"):
            self._send(200, {
                "object": "list",
                "data": [
                    {"id": MODEL_ID, "object": "model", "created": int(time.time()), "owned_by": "forge"},
                ],
            })
            return
        self._send(404, {"error": {"message": f"no route: {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        # The comparison demo runs both models server-side, so it is effectively
        # open inference: rate limit per client IP instead of demanding a token,
        # because pasting a token to see a side-by-side defeats the purpose.
        if path in ("/api/compare", "/compare"):
            self._compare()
            return
        if not self._auth_ok():
            self._deny()
            return
        if path not in ("/v1/chat/completions", "/chat/completions"):
            # Consume the body first for the same keep-alive framing reason as
            # _deny(); otherwise the next request on this socket desyncs.
            try:
                self._read_body()
            except Exception:
                self.close_connection = True
            self._send(404, {"error": {"message": f"no route: {path}", "type": "not_found"}})
            return

        body = self._read_json()
        messages = body.get("messages") or []
        if not messages:
            self._send(400, {"error": {"message": "no messages", "type": "bad_request"}})
            return

        try:
            if wants_harness(body):
                self._harness(body, messages)
            else:
                self._passthrough(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    # ---------- comparison demo: harness vs plain single pass ----------
    def _client_ip(self) -> str:
        """Best-effort client identity behind the Traefik/reverse-tunnel hop."""
        xff = self.headers.get("X-Forwarded-For") or ""
        if xff:
            return xff.split(",")[0].strip()
        real = self.headers.get("X-Real-IP") or ""
        if real.strip():
            return real.strip()
        return self.client_address[0] if self.client_address else "unknown"

    def _rate_ok(self) -> bool:
        """Simple sliding window: N compares per window, per IP.

        Purpose is keeping a public demo from becoming a free GPU, not precise
        accounting, so in-process state is fine.
        """
        # The page fires plain+forge together, so the limit is per pair.
        limit = int(os.environ.get("FORGE_COMPARE_LIMIT", "12") or 12) * 2
        window = float(os.environ.get("FORGE_COMPARE_WINDOW", "60") or 60)
        ip = self._client_ip()
        now = time.time()
        with _compare_lock:
            hits = [t for t in _compare_hits.get(ip, []) if now - t < window]
            if len(hits) >= limit:
                _compare_hits[ip] = hits
                return False
            hits.append(now)
            _compare_hits[ip] = hits
            # Keep the map from growing without bound.
            if len(_compare_hits) > 512:
                for k in [k for k, v in _compare_hits.items()
                          if not v or now - v[-1] > window * 4]:
                    _compare_hits.pop(k, None)
        return True

    def _plain_call(self, prompt: str) -> dict:
        """One raw pass through the base model. No planning, no grading."""
        fwd = {
            "model": os.environ.get("FORGE_UPSTREAM_MODEL") or UPSTREAM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": int(os.environ.get("FORGE_COMPARE_MAXTOK", "600") or 600),
        }
        keep_alive = os.environ.get("FORGE_KEEP_ALIVE", "-1").strip()
        if keep_alive:
            fwd["keep_alive"] = (
                int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive
            )
        data = json.dumps(fwd).encode("utf-8")
        req = urllib.request.Request(
            UPSTREAM_URL, data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        started = time.time()
        with urllib.request.urlopen(
            req, timeout=float(os.environ.get("FORGE_UPSTREAM_TIMEOUT", "600"))
        ) as resp:
            j = json.loads(resp.read().decode("utf-8", "replace"))
        msg = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        usage = j.get("usage") or {}
        return {
            "answer": msg.strip(),
            "seconds": round(time.time() - started, 1),
            "tokens": usage.get("completion_tokens"),
        }

    def _compare(self) -> None:
        """Start a comparison job and return its id immediately.

        Never blocks on inference: the caller polls /api/compare/job?id=... so no
        HTTP request lives longer than a second or two.
        """
        if not self._rate_ok():
            self._send(429, {"error": {
                "message": "too many comparisons from this address; wait a minute",
                "type": "rate_limited",
            }})
            return
        try:
            body = self._read_json()
        except Exception:
            self._send(400, {"error": {"message": "bad json", "type": "bad_request"}})
            return
        prompt = (body.get("prompt") or "").strip()
        if not prompt:
            self._send(400, {"error": {"message": "no prompt", "type": "bad_request"}})
            return
        if len(prompt) > 4000:
            self._send(400, {"error": {"message": "prompt too long", "type": "bad_request"}})
            return

        only = (body.get("only") or "").strip().lower()
        if only not in ("plain", "forge"):
            only = "both"

        job_id = "%x%x" % (int(time.time() * 1000), threading.get_ident() & 0xFFF)
        job = {
            "id": job_id,
            "state": "running",
            "only": only,
            "model": os.environ.get("FORGE_MODEL", "qwen3-coder:30b"),
            "started": time.time(),
            "plain": None,
            "plain_error": None,
            "forge": None,
            "forge_error": None,
        }
        with _compare_jobs_lock:
            cutoff = time.time() - _COMPARE_JOB_TTL
            for k in [k for k, v in _compare_jobs.items() if v["started"] < cutoff]:
                _compare_jobs.pop(k, None)
            _compare_jobs[job_id] = job

        threading.Thread(
            target=self._compare_worker, args=(job, prompt), daemon=True
        ).start()

        self._send(202, {"job": job_id, "state": "running", "model": job["model"]})

    def _compare_worker(self, job: dict, prompt: str) -> None:
        """Run the requested side(s) in the background, filling the job dict."""
        def setv(k, v):
            with _compare_jobs_lock:
                job[k] = v

        try:
            if job["only"] in ("plain", "both"):
                try:
                    setv("plain", self._plain_call(prompt))
                except Exception as exc:
                    setv("plain_error", "%s: %s" % (type(exc).__name__, exc))

            if job["only"] in ("forge", "both"):
                try:
                    with _solve_lock:
                        res = get_engine().solve(prompt)
                    setv("forge", _forge_payload(res))
                except Exception as exc:
                    setv("forge_error", "%s: %s" % (type(exc).__name__, exc))
        finally:
            setv("finished", time.time())
            setv("state", "done")

    def _compare_job_status(self) -> None:
        from urllib.parse import parse_qs, urlparse
        qs = parse_qs(urlparse(self.path).query)
        jid = (qs.get("id") or [""])[0]
        if not jid:
            self._send(400, {"error": {"message": "missing id", "type": "bad_request"}})
            return
        with _compare_jobs_lock:
            job = _compare_jobs.get(jid)
            if job is None:
                self._send(404, {"error": {"message": "unknown job", "type": "not_found"}})
                return
            snap = dict(job)
        snap["elapsed"] = round(
            (snap.get("finished") or time.time()) - snap["started"], 1
        )
        if snap.get("plain") and snap.get("forge"):
            snap["agree"] = _answers_agree(
                snap["plain"].get("answer", ""), snap["forge"].get("answer", "")
            )
        self._send(200, snap)


    # ---------- harness: one-shot reasoning loop ----------
    def _harness(self, body: dict, messages) -> None:
        task = last_user_text(messages)
        if not task:
            self._send(400, {"error": {"message": "no user message", "type": "bad_request"}})
            return

        sys_ctx = system_text(messages)
        # Give the loop the client's own instructions instead of discarding them.
        if sys_ctx:
            task = f"CONTEXT AND INSTRUCTIONS:\n{sys_ctx[:4000]}\n\n---\n\nREQUEST:\n{task}"

        created = int(time.time())
        try:
            with _solve_lock:  # one solve at a time; CPU inference is the bottleneck
                res = get_engine().solve(task)
        except Exception as exc:
            self._send(500, {"error": {
                "message": f"{type(exc).__name__}: {exc}",
                "type": "forge_error",
            }})
            return

        text = res.answer.strip() or "(no answer produced)"
        meta = {
            "mode": res.mode,
            "passed": res.passed,
            "total": res.total,
            "seconds": round(res.seconds, 1),
            "verdicts": [a.verdict for a in res.attempts],
            "route": "harness",
        }

        prompt_tokens = sum(approx_tokens(flatten_content(m.get("content"))) for m in messages)

        if body.get("stream"):
            self._stream_harness(text, created, meta)
            return

        self._send(200, {
            "id": f"chatcmpl-forge-{created}",
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": approx_tokens(text),
                "total_tokens": prompt_tokens + approx_tokens(text),
            },
            "forge": meta,
        })

    # ---------- passthrough: full agent fidelity ----------
    def _passthrough(self, body: dict) -> None:
        """Forward the request untouched and relay Ollama's reply verbatim.

        Rewrites only the model id (clients ask for forge-reason, Ollama needs a
        real tag) and the tool/tool_choice dialect is preserved as sent.
        """
        fwd = dict(body)
        fwd["model"] = os.environ.get("FORGE_UPSTREAM_MODEL") or UPSTREAM_MODEL
        # Give the model a picture of where it is running before anything else.
        # Without this it answers "I don't have access" to requests it could
        # actually carry out -- it was never told it has tools or a workspace.
        # Applied only here, in passthrough: the harness collapses context into
        # a single prompt and cannot emit tool_calls, so it would be wasted.
        # Inert unless FORGE_CONTEXT_DIR is set.
        if workspace_context.enabled():
            fwd = workspace_context.inject(fwd)
        # Snapshot before recall so a recall failure can fall back without also
        # dropping the workspace context injected above.
        base_fwd = fwd
        # Inject recalled episodes. Best-effort: on any failure the request is
        # forwarded byte-identical to what the client sent.
        if os.environ.get("FORGE_RECALL", "1") not in ("0", "false", "False", ""):
            try:
                fwd = apply_recall(fwd)
            except Exception:
                # Rebuild from the pre-recall body rather than the client's raw
                # one, so a recall failure does not also discard workspace
                # context.
                fwd = base_fwd
        # Keep the upstream model resident. Clients never send keep_alive, and the
        # Mac's ollama default (10m) would evict the 30B between calls, making
        # every cold public request pay a ~57s reload. FORGE_KEEP_ALIVE overrides.
        keep_alive = os.environ.get("FORGE_KEEP_ALIVE", "-1").strip()
        if keep_alive:
            fwd["keep_alive"] = (
                int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive
            )
        stream = bool(fwd.get("stream"))

        data = json.dumps(fwd).encode("utf-8")
        req = urllib.request.Request(
            UPSTREAM_URL,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"},
        )

        timeout = float(os.environ.get("FORGE_UPSTREAM_TIMEOUT", "600"))
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read()[:1000].decode("utf-8", "replace")
            self._send(e.code, {"error": {"message": detail or str(e), "type": "upstream_error"}})
            return
        except (urllib.error.URLError, OSError) as e:
            self._send(503, {"error": {
                "message": f"cannot reach Ollama at {OLLAMA_HOST}: {e}",
                "type": "upstream_unreachable",
            }})
            return

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            collected = []
            # A streamed answer cannot be edited after it is sent, so a text-form
            # tool call has to be caught while reading. Same repair as the
            # non-stream path -- without this the streaming client (OpenClaw
            # agents stream) sees the defect untouched while the non-stream test
            # looks healthy. Confirmed: streaming this exact question reproduced
            # it at 0 tool-call deltas.
            offered = bool(body.get("tools") or body.get("functions"))
            rep = tool_repair.StreamRepair() if offered else None
            pending_finish = None
            last_obj = {}
            native_calls = False

            def _emit(obj):
                try:
                    self.wfile.write(
                        b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n"
                    )
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _chunk(obj, delta, finish=None):
                return {
                    "id": obj.get("id", "chatcmpl-stream"),
                    "object": obj.get("object", "chat.completion.chunk"),
                    "created": obj.get("created", 0),
                    "model": obj.get("model", MODEL_ID),
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }

            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if not line.startswith(b"data: "):
                        continue  # upstream keep-alives/blank lines; we frame our own
                    payload_line = line[6:].strip()
                    if not payload_line or payload_line == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(payload_line)
                    except Exception:
                        continue
                    last_obj = obj
                    ch = (obj.get("choices") or [{}])[0]
                    delta = ch.get("delta") or {}
                    fr = ch.get("finish_reason")
                    piece = delta.get("content") or ""
                    if piece:
                        collected.append(piece)
                    if rep is not None and piece:
                        safe = rep.feed(piece)
                        if safe:
                            _emit(_chunk(obj, {"content": safe}))
                        continue
                    if fr:
                        pending_finish = obj
                        continue
                    if rep is not None and delta.get("tool_calls"):
                        native_calls = True
                        _emit(obj)  # already structured; nothing to repair
                        continue
                    if rep is not None:
                        if delta.get("role"):
                            _emit(_chunk(obj, {"role": delta["role"]}))
                        continue
                    _emit(obj)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
                if rep is not None and rep.markup and not native_calls:
                    calls = rep.calls()
                    if calls:
                        _emit(_chunk(last_obj, {"tool_calls": calls}))
                        _emit(_chunk(last_obj, {}, finish="tool_calls"))
                        pending_finish = None
                    else:
                        # Could not parse a usable call. Fall back to showing the
                        # raw text rather than swallowing the reply.
                        raw_text = "".join(collected)
                        if raw_text:
                            _emit(_chunk(last_obj, {"content": raw_text}))
                elif rep is not None:
                    tail = rep.tail()
                    if tail:
                        _emit(_chunk(last_obj, {"content": tail}))
                if pending_finish is not None:
                    _emit(pending_finish)
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                if collected:
                    try:
                        record_episode(_last_real_user_text(fwd.get("messages")),
                                       "".join(collected))
                    except Exception:
                        pass
            self.close_connection = True
            return

        try:
            raw = resp.read()
        finally:
            resp.close()

        # Promote tool calls that the model wrote into the text body instead of
        # returning as structure. Left alone, the client sees a plan-shaped
        # paragraph, executes nothing, and the turn dies silently. Gated on the
        # request having offered tools, so prose about a function is untouched.
        if body.get("tools") or body.get("functions"):
            try:
                parsed_for_repair = json.loads(raw)
                fixed = tool_repair.repair(parsed_for_repair, offered_tools=True)
                if fixed is not parsed_for_repair:
                    raw = json.dumps(fixed).encode("utf-8")
            except Exception:
                pass

        # Relay as-is; patching the JSON risks losing tool_calls or usage detail.
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        try:
            self.wfile.flush()
        except Exception:
            pass
        # Record after the client already has its answer, so embedding never
        # delays the response.
        try:
            parsed = json.loads(raw)
            choice = (parsed.get("choices") or [{}])[0]
            reply = choice.get("message") or {}
            reply_text = flatten_content(reply.get("content"))
            # Skip tool-call turns: they are intermediate plumbing, and storing a
            # bare tool call would poison recall with context-free fragments.
            if reply_text and not reply.get("tool_calls"):
                record_episode(_last_real_user_text(fwd.get("messages")),
                               reply_text, parsed.get("model", ""))
        except Exception:
            pass

    def _stream_harness(self, text: str, created: int, meta: dict) -> None:
        """Emit one content delta then DONE.

        Clients that ask for streaming still expect SSE framing; a single chunk
        keeps them happy without pretending the harness is incremental.
        """
        cid = f"chatcmpl-forge-{created}"

        def chunk(delta: dict, finish=None) -> bytes:
            payload = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n".encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(chunk({"role": "assistant", "content": text}))
            self.wfile.write(chunk({}, finish="stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


def main() -> int:
    token = _load_token()
    servers = []

    # Loopback listener: what the local agent uses. Keyless on purpose so the
    # OpenClaw provider config needs no apiKey and nothing local changes.
    local = ThreadingHTTPServer((HOST, PORT), Handler)
    local.daemon_threads = True
    local.required_token = ""
    servers.append(local)
    print(
        f"forge api listening on http://{HOST}:{PORT} (model {MODEL_ID}, upstream {UPSTREAM_URL})",
        flush=True,
    )

    # Public listener: refuses to start without a token, so an exposed port is
    # never open to the world. Bound separately from the local one.
    if PUBLIC_PORT:
        if not token:
            print(
                "refusing to open public listener: set FORGE_API_TOKEN "
                "or FORGE_API_TOKEN_FILE",
                flush=True,
            )
            return 2
        pub = ThreadingHTTPServer((PUBLIC_HOST, PUBLIC_PORT), Handler)
        pub.daemon_threads = True
        pub.required_token = token
        servers.append(pub)
        print(
            f"forge api public listener on http://{PUBLIC_HOST}:{PUBLIC_PORT} (auth: bearer)",
            flush=True,
        )

    threads = []
    for srv in servers[1:]:
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        threads.append(t)

    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            try:
                srv.server_close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
