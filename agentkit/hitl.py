"""Human-in-the-loop primitives.

* ``Approver``       - decides whether a sensitive tool call may run (auto, CLI prompt,
  policy, or queued for a reviewer).
* ``ApprovalQueue``  - persistent SQLite queue of pending decisions / human handoffs that
  a dashboard or reviewer works through.
"""
from __future__ import annotations

import json
import sqlite3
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


class ApprovalQueue:
    """Durable queue for approvals and handoffs (status: pending -> approved/rejected/resolved)."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS queue (id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, status TEXT, payload TEXT, created REAL, resolution TEXT)""")
        self.db.commit()

    def submit(self, kind: str, payload: dict[str, Any]) -> int:
        cur = self.db.execute("INSERT INTO queue(kind,status,payload,created) VALUES (?,?,?,?)",
                              (kind, "pending", json.dumps(payload, default=str), time.time()))
        self.db.commit()
        return int(cur.lastrowid)

    def resolve(self, item_id: int, status: str, **resolution: Any) -> None:
        self.db.execute("UPDATE queue SET status=?, resolution=? WHERE id=?",
                        (status, json.dumps(resolution, default=str), item_id))
        self.db.commit()

    def get(self, item_id: int) -> QueueItem | None:
        row = self.db.execute("SELECT * FROM queue WHERE id=?", (item_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, status: str | None = "pending", kind: str | None = None) -> list[QueueItem]:
        q, args = "SELECT * FROM queue WHERE 1=1", []
        if status:
            q += " AND status=?"
            args.append(status)
        if kind:
            q += " AND kind=?"
            args.append(kind)
        return [self._row(r) for r in self.db.execute(q + " ORDER BY id", args).fetchall()]

    @staticmethod
    def _row(r) -> QueueItem:
        return QueueItem(r[0], r[1], r[2], json.loads(r[3]), r[4], json.loads(r[5]) if r[5] else None)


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
