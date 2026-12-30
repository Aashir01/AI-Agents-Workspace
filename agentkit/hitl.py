"""Human-in-the-loop primitives.

* ``Approver``       - decides whether a sensitive tool call may run (auto, CLI prompt,
  policy, or queued for a reviewer).
* ``ApprovalQueue``  - persistent SQLite queue of pending decisions / human handoffs that
  a dashboard or reviewer works through.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .llm import ToolCall


class Approver:
    def approve(self, call: ToolCall, reason: str = "") -> bool:  # pragma: no cover
        raise NotImplementedError


class AutoApprover(Approver):
    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.seen: list[ToolCall] = []

    def approve(self, call, reason=""):
        self.seen.append(call)
        return self.allow


class PolicyApprover(Approver):
    """Approve via a predicate, e.g. ``lambda c: c.input['amount'] < 500``."""

    def __init__(self, predicate: Callable[[ToolCall], bool]) -> None:
        self.predicate = predicate

    def approve(self, call, reason=""):
        return bool(self.predicate(call))


class ConsoleApprover(Approver):
    def approve(self, call, reason=""):
        print(f"\n[APPROVAL NEEDED] {call.name}({json.dumps(call.input)[:400]}) {reason}")
        return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


@dataclass
class QueueItem:
    id: int
    kind: str
    status: str
    payload: dict[str, Any]
    created: float
    resolution: dict[str, Any] | None
    project: str = "default"
    updated: float | None = None


class ApprovalQueue:
    """Durable queue for approvals and handoffs.

    Status flow: ``pending`` -> ``approved`` / ``rejected`` / ``resolved`` -> ``done``
    (``done`` = the application has carried out an approved action, see ``claim``).

    Many projects can share one file (``ApprovalQueue.shared(project)``) so a single
    dashboard can work through every queue.
    """

    def __init__(self, path: str | Path = ":memory:", project: str = "default") -> None:
        self.path, self.project = str(path), project
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.RLock()
        self.db.execute("""CREATE TABLE IF NOT EXISTS queue (id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, status TEXT, payload TEXT, created REAL, resolution TEXT)""")
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(queue)")}
        if "project" not in cols:  # migrate files created by older versions
            self.db.execute("ALTER TABLE queue ADD COLUMN project TEXT DEFAULT 'default'")
        if "updated" not in cols:
            self.db.execute("ALTER TABLE queue ADD COLUMN updated REAL")
        self.db.commit()

    @classmethod
    def shared(cls, project: str) -> "ApprovalQueue":
        """Queue in the shared ops DB when ``AGENTKIT_OPS_DB`` is set, else in memory."""
        return cls(os.getenv("AGENTKIT_OPS_DB") or ":memory:", project)

    def submit(self, kind: str, payload: dict[str, Any], project: str | None = None) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO queue(kind,status,payload,created,project,updated) VALUES (?,?,?,?,?,?)",
                (kind, "pending", json.dumps(payload, default=str), time.time(), project or self.project, time.time()))
            self.db.commit()
            return int(cur.lastrowid)

    def resolve(self, item_id: int, status: str, **resolution: Any) -> None:
        with self.lock:
            self.db.execute("UPDATE queue SET status=?, resolution=?, updated=? WHERE id=?",
                            (status, json.dumps(resolution, default=str), time.time(), item_id))
            self.db.commit()

    def get(self, item_id: int) -> QueueItem | None:
        with self.lock:
            row = self.db.execute(f"SELECT {self._COLS} FROM queue WHERE id=?", (item_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, status: str | None = "pending", kind: str | None = None, project: str | None = None,
             all_projects: bool = False) -> list[QueueItem]:
        q, args = f"SELECT {self._COLS} FROM queue WHERE 1=1", []
        if status:
            q += " AND status=?"
            args.append(status)
        if kind:
            q += " AND kind=?"
            args.append(kind)
        if not all_projects:
            q += " AND project=?"
            args.append(project or self.project)
        with self.lock:
            return [self._row(r) for r in self.db.execute(q + " ORDER BY id", args).fetchall()]

    def counts(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT project, kind, status, COUNT(*) FROM queue GROUP BY 1,2,3").fetchall()
        return [{"project": p, "kind": k, "status": s, "count": n} for p, k, s, n in rows]

    def claim(self, kind: str, status: str = "approved") -> list[QueueItem]:
        """Atomically take decided items of ``kind`` for this project and mark them done.

        A worker calls this to carry out what a reviewer approved in the dashboard
        (send the email, place the trade...)."""
        with self.lock:
            items = self.list(status=status, kind=kind)
            for it in items:
                self.db.execute("UPDATE queue SET status='done', updated=? WHERE id=? AND status=?",
                                (time.time(), it.id, status))
            self.db.commit()
        return items

    _COLS = "id, kind, status, payload, created, resolution, project, updated"

    @staticmethod
    def _row(r) -> QueueItem:
        return QueueItem(r[0], r[1], r[2], json.loads(r[3]), r[4], json.loads(r[5]) if r[5] else None,
                         r[6] or "default", r[7])


class QueueApprover(Approver):
    """Never blocks: records the request in the queue and declines for now.

    The agent tells the user a human will confirm; a reviewer later approves the
    item and the action is replayed by the application.
    """

    def __init__(self, queue: ApprovalQueue) -> None:
        self.queue = queue

    def approve(self, call, reason=""):
        self.queue.submit("approval", {"tool": call.name, "input": call.input, "reason": reason})
        return False
