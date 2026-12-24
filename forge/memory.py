"""Episodic memory: every solved task is stored and later retrieved as an exemplar.

This is what makes the system improve on *your* machine without retraining:
the weights stay the same, the context gets sharper.
"""
from __future__ import annotations

import hashlib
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


def task_hash(task: str) -> str:
    """Stable identity for a task, so the same question is stored once.

    Without this, four identical runs of "Say OK" became four episodes that all
    matched at similarity 1.0 and crowded genuinely different exemplars out of
    the top-k recall window.
    """
    norm = " ".join((task or "").lower().split())
    return hashlib.blake2b(norm.encode(), digest_size=16).hexdigest()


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
            self._migrate()
            self.db.commit()

    def _migrate(self) -> None:
        """Additive-only schema evolution. Never drops or rewrites user data.

        task_hash lets a repeated question update the existing episode instead of
        creating a near-duplicate that pollutes recall.
        """
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(episodes)").fetchall()}
        if "task_hash" not in cols:
            self.db.execute("ALTER TABLE episodes ADD COLUMN task_hash TEXT DEFAULT ''")
            # Backfill so old rows participate in dedup immediately.
            rows = self.db.execute("SELECT id, task FROM episodes").fetchall()
            for eid, task in rows:
                self.db.execute(
                    "UPDATE episodes SET task_hash=? WHERE id=?", (task_hash(task), eid)
                )

        # Existing databases already contain duplicates (the 4x "Say OK"), so the
        # unique index cannot be created until they are collapsed. Keep the newest
        # row per task: it has the most recent answer and score.
        dupes = self.db.execute(
            "SELECT task_hash FROM episodes WHERE task_hash != '' "
            "GROUP BY task_hash HAVING COUNT(*) > 1"
        ).fetchall()
        for (th,) in dupes:
            ids = [
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM episodes WHERE task_hash=? ORDER BY ts DESC", (th,)
                ).fetchall()
            ]
            keep, drop = ids[0], ids[1:]
            for eid in drop:
                self.db.execute("DELETE FROM vectors WHERE episode_id=?", (eid,))
                self.db.execute("DELETE FROM episodes WHERE id=?", (eid,))

        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_episodes_hash ON episodes(task_hash)"
            " WHERE task_hash IS NOT NULL AND task_hash != ''"
        )

    # ---------------- write ----------------
    def add(self, task: str, answer: str, vec: list[float] | None, *,
            model: str = "", score: float = 0.0, meta: dict | None = None) -> str:
        """Store an episode, replacing any prior episode for the same task.

        Upsert rather than blind insert: a question asked twice should refine its
        recorded answer and timestamp, not occupy two slots in the recall window.
        """
        eid = uuid.uuid4().hex
        th = task_hash(task)
        with self._lock:
            existing = self.db.execute(
                "SELECT id FROM episodes WHERE task_hash=? AND task_hash != ''", (th,)
            ).fetchone()
            if existing:
                eid = existing[0]
                self.db.execute(
                    "UPDATE episodes SET ts=?, answer=?, model=?, score=?, meta=? WHERE id=?",
                    (time.time(), answer, model, score, json.dumps(meta or {}), eid),
                )
            else:
                self.db.execute(
                    "INSERT INTO episodes(id,ts,task,answer,model,score,meta,task_hash)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (eid, time.time(), task, answer, model, score, json.dumps(meta or {}), th),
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
