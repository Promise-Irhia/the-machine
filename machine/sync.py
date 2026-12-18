"""Keeping memory safe in the cloud.

The phone app runs on a free host whose disk is wiped on every restart, so the whole memory database is
saved as a compressed snapshot in a free cloud database (Neon Postgres, or Upstash Redis) and restored when
the host starts. The same store lets your PC and your phone share one memory:
    /pushmemory   (PC)  -> upload this PC's memory to the cloud
    /pullmemory   (PC)  -> download the cloud memory; it takes effect at the next start
Only one side should be used at a time: the last one to save wins.
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

KEY = "machine:snapshot"


class UpstashStore:
    """Tiny client for Upstash's REST API (no extra packages)."""

    def __init__(self, url: str, token: str, key: str = KEY, opener=urllib.request.urlopen, timeout: int = 20):
        self.url, self.token, self.key = url.rstrip("/"), token, key
        self.opener, self.timeout = opener, timeout

    def _cmd(self, *args):
        req = urllib.request.Request(self.url, data=json.dumps(list(args)).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        with self.opener(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode())
        if isinstance(body, dict) and body.get("error"):
            raise RuntimeError(f"cloud store error: {body['error']}")
        return body.get("result") if isinstance(body, dict) else None

    def load(self) -> bytes | None:
        value = self._cmd("GET", self.key)
        return base64.b64decode(value) if value else None

    def save(self, data: bytes) -> None:
        self._cmd("SET", self.key, base64.b64encode(data).decode())


class NeonStore:
    """Keeps the snapshot in one row of a Neon (Postgres) database. Needs: pip install psycopg[binary]."""

    def __init__(self, dsn: str, connect=None, key: str = KEY):
        if not re.match(r"^postgres(ql)?://", dsn or ""):
            raise ValueError("DATABASE_URL must be the Neon connection string (it starts with postgresql://)")
        self.dsn, self.key, self._connect_fn = dsn, key, connect

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn(self.dsn)
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("The cloud database needs a package. Run:  pip install -r requirements-cloud.txt") from exc
        return psycopg.connect(self.dsn, connect_timeout=15)

    _TABLE = ("CREATE TABLE IF NOT EXISTS machine_snapshot (key text PRIMARY KEY, data bytea NOT NULL, "
              "updated timestamptz NOT NULL DEFAULT now())")

    def load(self) -> bytes | None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(self._TABLE)
            cur.execute("SELECT data FROM machine_snapshot WHERE key = %s", (self.key,))
            row = cur.fetchone()
        return bytes(row[0]) if row else None

    def save(self, data: bytes) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(self._TABLE)
            cur.execute("INSERT INTO machine_snapshot (key, data) VALUES (%s, %s) "
                        "ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data, updated = now()",
                        (self.key, data))


def make_store(cfg):
    dsn = getattr(cfg, "database_url", "")
    if dsn:
        return NeonStore(dsn)
    url = getattr(cfg, "cloud_url", "")
    token = getattr(cfg, "cloud_token", "")
    return UpstashStore(url, token) if url and token else None


def snapshot(memory) -> bytes:
    """A consistent, gzip-compressed copy of the whole database."""
    fd, tmp = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        dest = sqlite3.connect(tmp)
        with memory._lock:
            memory.db.backup(dest)
        dest.close()
        return gzip.compress(Path(tmp).read_bytes(), compresslevel=6)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def write_snapshot(data: bytes, path: Path) -> None:
    raw = gzip.decompress(data)
    if not raw.startswith(b"SQLite format 3"):
        raise ValueError("that is not a memory snapshot")
    path.write_bytes(raw)


def restore_if_empty(path: Path, store) -> bool:
    """On a fresh host: bring the saved memory back before the database is opened."""
    if store is None or path.exists():
        return False
    data = store.load()
    if not data:
        return False
    write_snapshot(data, path)
    return True


def apply_pulled(path: Path) -> str | None:
    """At start-up: swap in a memory downloaded earlier by /pullmemory (the old one is kept as .bak)."""
    pulled = path.with_suffix(".db.pulled")
    if not pulled.exists():
        return None
    if path.exists():
        backup = path.with_suffix(".db.bak")
        backup.write_bytes(path.read_bytes())
    pulled.replace(path)
    return "Cloud memory loaded (your previous memory is saved as machine.db.bak)."


class Syncer:
    """Saves a snapshot soon after anything changes, never more often than min_interval seconds."""

    def __init__(self, memory, store, min_interval: float = 20.0, clock=time.time):
        self.memory, self.store, self.min_interval, self.clock = memory, store, min_interval, clock
        self.dirty, self.last, self.error = False, 0.0, None
        self._lock = threading.Lock()

    def touch(self) -> None:
        self.dirty = True
        if self.clock() - self.last >= self.min_interval:
            self.flush()

    def flush(self) -> bool:
        if self.store is None or not self.dirty:
            return False
        with self._lock:
            if not self.dirty:
                return False
            try:
                self.store.save(snapshot(self.memory))
                self.dirty, self.error = False, None
            except Exception as exc:        # keep running; try again on the next change
                self.error = str(exc)
                return False
            finally:
                self.last = self.clock()
        return True

    def start_background(self, every: float = 30.0) -> None:
        def loop():
            while True:
                time.sleep(every)
                self.flush()
        threading.Thread(target=loop, daemon=True, name="sync").start()
