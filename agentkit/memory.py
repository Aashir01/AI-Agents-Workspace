"""Long-term memory: durable facts about a person or account, recalled across sessions.

    mem = MemoryStore("memory.sqlite3")
    mem.observe("+15551234567", "Hi, I'm Amina Yusuf, I prefer morning appointments", llm=llm)
    mem.context("+15551234567", "book a cleaning")   # -> "- Name: Amina Yusuf\n- Prefers morning appointments"

* One row per fact, scoped to a *subject* (phone number, email, account id) and namespace
  (tenant), so one business never sees another's memories.
* ``observe`` extracts durable facts with a structured LLM call (offline: regex heuristics),
  de-duplicates them, and supersedes older values of the same key (a new email replaces the old).
* ``recall`` ranks facts by relevance to the current request (hashed embeddings + recency).
* ``forget`` deletes everything about a subject (right-to-erasure requests).
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .rag import HashingEmbedder


class Fact(BaseModel):
    key: str = Field(description="short snake_case category, e.g. name, email, preference, condition, company")
    value: str = Field(description="the fact, written so it makes sense on its own")


class Facts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


EXTRACT_PROMPT = """Extract durable facts about the customer from their message: who they are, contact details,
preferences, constraints and ongoing situations that will still matter in a future conversation.
Skip one-off questions, small talk and anything said about other people. Never store payment card
numbers, passwords, government ids or health details beyond what the customer asked us to remember.
Return an empty list when there is nothing durable."""

# Keys where a new value replaces the old one instead of adding another fact.
SINGLE_VALUED = {"name", "email", "phone", "company", "role", "address", "timezone", "language"}

_HEURISTICS = [
    ("name", re.compile(r"(?i:my name is|i am|i'm|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"), "Name: {0}"),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "Email: {0}"),
    ("preference", re.compile(r"(?i)\bi (?:prefer|like|want|need) ([^.!?]{3,80})"), "Prefers {0}"),
    ("preference", re.compile(r"(?i)\b(?:only|best) (?:available|free) ([^.!?]{3,60})"), "Available {0}"),
    ("company", re.compile(r"(?i)\bi work (?:at|for) ([A-Z][\w&.\- ]{1,40})"), "Works at {0}"),
    ("language", re.compile(r"(?i)\b(?:please )?(?:speak|reply|answer) in (\w+)"), "Prefers replies in {0}"),
]


def heuristic_facts(text: str) -> list[Fact]:
    out = []
    for key, rx, tmpl in _HEURISTICS:
        m = rx.search(text)
        if m:
            val = m.group(1) if m.groups() else m.group(0)
            out.append(Fact(key=key, value=tmpl.format(val.strip().rstrip(","))))
    return out


@dataclass
class Memory:
    id: int
    subject: str
    key: str
    value: str
    source: str
    created: float
    score: float = 0.0


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:", namespace: str = "default",
                 embedder: Any | None = None) -> None:
        self.namespace = namespace
        self.embedder = embedder or HashingEmbedder(512)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, namespace TEXT, subject TEXT, key TEXT,
                value TEXT, source TEXT, created REAL, superseded REAL);
            CREATE INDEX IF NOT EXISTS mem_subject ON memories(namespace, subject);""")

    # ------------------------------------------------------------------ write
    def remember(self, subject: str, value: str, kind: str = "note", source: str = "") -> int | None:
        subject, value = subject.strip().lower(), value.strip()
        if not subject or not value:
            return None
        with self._lock:
            cur = self.db.execute("SELECT id FROM memories WHERE namespace=? AND subject=? AND lower(value)=lower(?) "
                                  "AND superseded IS NULL", (self.namespace, subject, value))
            if (row := cur.fetchone()):
                return int(row[0])  # already known
            now = time.time()
            if kind in SINGLE_VALUED:
                self.db.execute("UPDATE memories SET superseded=? WHERE namespace=? AND subject=? AND key=? "
                                "AND superseded IS NULL", (now, self.namespace, subject, kind))
            cur = self.db.execute("INSERT INTO memories (namespace,subject,key,value,source,created) VALUES (?,?,?,?,?,?)",
                                  (self.namespace, subject, kind, value, source, now))
            self.db.commit()
            return int(cur.lastrowid)

    def observe(self, subject: str, text: str, llm: Any | None = None, source: str = "conversation") -> list[Fact]:
        """Extract durable facts from something the person said and store them."""
        facts: list[Fact]
        from .llm import is_mock

        if llm is not None and not is_mock(llm):
            facts = llm.structured(system=EXTRACT_PROMPT, messages=[{"role": "user", "content": text}],
                                   schema=Facts, effort="low").facts
        else:
            facts = heuristic_facts(text)
        for f in facts:
            self.remember(subject, f.value, kind=f.key, source=source)
        return facts

    def forget(self, subject: str) -> int:
        with self._lock:
            n = self.db.execute("DELETE FROM memories WHERE namespace=? AND subject=?",
                                (self.namespace, subject.strip().lower())).rowcount
            self.db.commit()
            return n

    # ------------------------------------------------------------------- read
    def all(self, subject: str, include_superseded: bool = False) -> list[Memory]:
        q = "SELECT id,subject,key,value,source,created FROM memories WHERE namespace=? AND subject=?"
        q += "" if include_superseded else " AND superseded IS NULL"
        with self._lock:
            rows = self.db.execute(q + " ORDER BY created", (self.namespace, subject.strip().lower())).fetchall()
        return [Memory(*r) for r in rows]

    def recall(self, subject: str, query: str = "", k: int = 8, half_life_days: float = 90.0) -> list[Memory]:
        mems = self.all(subject)
        if not mems:
            return []
        now = time.time()
        recency = np.array([0.5 ** ((now - m.created) / 86400 / half_life_days) for m in mems])
        if query:
            v = self.embedder.embed([f"{m.key} {m.value}" for m in mems])
            rel = v @ self.embedder.embed([query])[0]
        else:
            rel = np.zeros(len(mems))
        # Identity facts are always useful; others rank by relevance, then recency.
        base = np.array([1.0 if m.key in SINGLE_VALUED else 0.0 for m in mems])
        scores = base + rel + 0.3 * recency
        order = np.argsort(-scores)[:k]
        out = []
        for i in order:
            m = mems[int(i)]
            m.score = round(float(scores[i]), 3)
            out.append(m)
        return out

    def context(self, subject: str, query: str = "", k: int = 8) -> str:
        return "\n".join(f"- {m.value}" for m in self.recall(subject, query, k))
