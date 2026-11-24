"""SQLite persistence for the broker.

Jobs and nodes are stored as JSON documents keyed by id. That is simple and
easy to inspect, and fine at this scale: hundreds of jobs and ten nodes. The cost
ledger is append-only, with real columns so it can be queried.

The broker flushes everything it changed during one public operation (submit,
cancel, complete, advance) in one transaction. A crash therefore loses at most
the operation in flight, never half of one.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from typing import Iterable

from .models import Job, LedgerEntry, Node

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs   (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes  (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ledger (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT, team TEXT, kind TEXT NOT NULL,
    start REAL NOT NULL, "end" REAL NOT NULL,
    gpu_seconds REAL NOT NULL, cost REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, job_id TEXT NOT NULL, request_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    # -------------------------------------------------------------------- loading
    def load_jobs(self) -> list[Job]:
        return [Job(**json.loads(d)) for (d,) in self.db.execute("SELECT data FROM jobs")]

    def load_nodes(self) -> list[Node]:
        return [Node(**json.loads(d)) for (d,) in self.db.execute("SELECT data FROM nodes")]

    def load_ledger(self) -> list[LedgerEntry]:
        rows = self.db.execute(
            'SELECT node_id, team, kind, start, "end", gpu_seconds, cost FROM ledger ORDER BY seq')
        return [LedgerEntry(*r) for r in rows]

    def load_idempotency(self) -> dict[str, tuple[str, str]]:
        return {k: (j, h) for k, j, h in self.db.execute("SELECT key, job_id, request_hash FROM idempotency")}

    def load_kv(self) -> dict[str, object]:
        return {k: json.loads(v) for k, v in self.db.execute("SELECT k, v FROM kv")}

    # -------------------------------------------------------------------- writing
    def commit(self, jobs: Iterable[Job], nodes: Iterable[Node], ledger: Iterable[LedgerEntry],
               idempotency: dict[str, tuple[str, str]], kv: dict[str, object]) -> None:
        with self.db:  # one transaction
            self.db.executemany("INSERT OR REPLACE INTO jobs VALUES (?, ?)",
                                [(j.id, json.dumps(asdict(j))) for j in jobs])
            self.db.executemany("INSERT OR REPLACE INTO nodes VALUES (?, ?)",
                                [(n.id, json.dumps(asdict(n))) for n in nodes])
            self.db.executemany(
                'INSERT INTO ledger (node_id, team, kind, start, "end", gpu_seconds, cost) '
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(e.node_id, e.team, e.kind, e.start, e.end, e.gpu_seconds, e.cost) for e in ledger])
            self.db.executemany("INSERT OR REPLACE INTO idempotency VALUES (?, ?, ?)",
                                [(k, j, h) for k, (j, h) in idempotency.items()])
            self.db.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?)",
                                [(k, json.dumps(v)) for k, v in kv.items()])

    def close(self) -> None:
        self.db.close()
