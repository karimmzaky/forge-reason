"""Episodic memory: every solved task is stored and later retrieved as an exemplar.

This is what makes the system improve on *your* machine without retraining:
the weights stay the same, the context gets sharper.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
import uuid
from array import array

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes(
  id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  task TEXT NOT NULL,
  answer TEXT NOT NULL,
  model TEXT DEFAULT '',
  score REAL DEFAULT 0,
  meta TEXT DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS vectors(
  episode_id TEXT PRIMARY KEY,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,
  FOREIGN KEY(episode_id) REFERENCES episodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts);
"""


class Memory:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # The HTTP shim is a ThreadingHTTPServer: every request runs on its own
        # thread. A default sqlite3 connection is bound to the thread that made
        # it, so sharing one across handlers raised "SQLite objects created in a
        # thread can only be used in that same thread" on every request after the
        # first. Disable the check and serialise access with a real lock.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        # WAL lets readers proceed while a writer commits; without it the lock
        # would serialise everything including pure reads.
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA busy_timeout=5000")
        except sqlite3.Error:
            pass
        self._lock = threading.RLock()
        with self._lock:
            self.db.executescript(SCHEMA)
            self.db.commit()

    # ---------------- write ----------------
    def add(self, task: str, answer: str, vec: list[float] | None, *,
            model: str = "", score: float = 0.0, meta: dict | None = None) -> str:
        eid = uuid.uuid4().hex
        with self._lock:
            self.db.execute(
                "INSERT INTO episodes(id,ts,task,answer,model,score,meta) VALUES(?,?,?,?,?,?,?)",
                (eid, time.time(), task, answer, model, score, json.dumps(meta or {})),
            )
            if vec:
                self.db.execute(
                    "INSERT OR REPLACE INTO vectors(episode_id,dim,vec) VALUES(?,?,?)",
                    (eid, len(vec), array("f", vec).tobytes()),
                )
            self.db.commit()
        return eid

    # ---------------- read ----------------
    def search_vec(self, qv: list[float], k: int = 4, min_sim: float = 0.15) -> list[dict]:
        if not qv:
            return []
        qn = math.sqrt(sum(x * x for x in qv)) or 1.0
        with self._lock:
            rows = self.db.execute(
                "SELECT v.episode_id, v.vec, e.task, e.answer, e.model "
                "FROM vectors v JOIN episodes e ON e.id = v.episode_id"
            ).fetchall()
        scored: list[tuple[float, str, str, str, str]] = []
        for eid, blob, task, answer, model in rows:
            v = array("f")
            v.frombytes(blob)
            if len(v) != len(qv):
                continue
            dot = sum(a * b for a, b in zip(v, qv))
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            sim = dot / (vn * qn)
            if sim >= min_sim:
                scored.append((sim, task, answer, eid, model))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [
            {"sim": round(s, 3), "task": t, "answer": a, "id": i, "model": m}
            for s, t, a, i, m in scored[:k]
        ]

    def stats(self) -> dict:
        with self._lock:
            n = self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            nv = self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
            span = self.db.execute("SELECT MIN(ts), MAX(ts) FROM episodes").fetchone()
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        return {
            "episodes": n,
            "vectors": nv,
            "db_bytes": size,
            "first": span[0],
            "last": span[1],
            "path": self.path,
        }

    def recent(self, n: int = 10) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT ts, task, answer, model FROM episodes ORDER BY ts DESC LIMIT ?", (n,)
            ).fetchall()
        return [
            {"ts": r[0], "task": r[1][:160], "answer": r[2][:160], "model": r[3]} for r in rows
        ]

    def clear(self) -> None:
        with self._lock:
            self.db.execute("DELETE FROM vectors")
            self.db.execute("DELETE FROM episodes")
            self.db.commit()

    def close(self) -> None:
        with self._lock:
            self.db.close()
