"""Shared operations store.

Every project can write its approval items and trace spans into one SQLite file
(``AGENTKIT_OPS_DB``). The dashboard reads that file to show approval queues, cost
per agent, traces and audit trails across all eight projects in one place.

SQLite in WAL mode is safe for several processes on one host. For a multi-host
deployment, point each service at its own file and run the dashboard per host, or
swap this module for Postgres (the SQL is deliberately plain).
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

_CONNS: dict[str, sqlite3.Connection] = {}
_LOCK = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT, project TEXT, kind TEXT, name TEXT, started REAL, duration_ms REAL,
    model TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, attrs TEXT);
CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS spans_project ON spans(project, kind, started);
"""


def ops_db_path() -> str | None:
    return os.getenv("AGENTKIT_OPS_DB") or None


def connect(path: str | Path) -> sqlite3.Connection:
    """One shared connection per file (thread-safe via a module lock)."""
    key = str(path)
    with _LOCK:
        if key not in _CONNS:
            if key != ":memory:":
                Path(key).parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(key, check_same_thread=False, timeout=10)
            if key != ":memory:":
                db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.commit()
            _CONNS[key] = db
        return _CONNS[key]


class SQLiteSpanExporter:
    """Tracer exporter that stores spans in the ops database."""

    def __init__(self, path: str | Path, project: str = "default") -> None:
        self.path, self.project = str(path), project
        self.db = connect(self.path)

    def export(self, span: Any) -> None:
        a = span.attrs
        with _LOCK:
            self.db.execute(
                "INSERT INTO spans(trace_id,project,kind,name,started,duration_ms,model,input_tokens,output_tokens,"
                "cost_usd,attrs) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (span.trace_id, self.project, span.kind, span.name, span.started, span.duration_ms, a.get("model"),
                 a.get("input_tokens", 0), a.get("output_tokens", 0), a.get("cost_usd", 0.0),
                 json.dumps(a, default=str)))
            self.db.commit()


_GLOBAL_EXPORTERS: list[Any] = []


def add_global_exporter(exporter: Any) -> None:
    """Receive spans from every Tracer created with default exporters (used by the eval cost meter)."""
    _GLOBAL_EXPORTERS.append(exporter)


def remove_global_exporter(exporter: Any) -> None:
    if exporter in _GLOBAL_EXPORTERS:
        _GLOBAL_EXPORTERS.remove(exporter)


class CostMeter:
    """Exporter that sums LLM cost and tokens across all tracers."""

    def __init__(self) -> None:
        self.cost_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()

    def export(self, span: Any) -> None:
        if span.kind == "llm":
            with self._lock:
                self.cost_usd += float(span.attrs.get("cost_usd", 0.0))
                self.input_tokens += int(span.attrs.get("input_tokens", 0))
                self.output_tokens += int(span.attrs.get("output_tokens", 0))


def default_exporters(project: str) -> list[Any]:
    """Exporters switched on by environment: the ops DB and/or OpenTelemetry (OTLP)."""
    out: list[Any] = list(_GLOBAL_EXPORTERS)
    path = ops_db_path()
    if path:
        out.append(SQLiteSpanExporter(path, project))
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        try:
            from .telemetry import OTelExporter

            out.append(OTelExporter.from_env(project))
        except ImportError:  # opentelemetry not installed: skip silently
            pass
    return out


# ------------------------------------------------------------------ read side (dashboard)
def cost_by(path: str | Path, group: str = "project", since: float = 0.0) -> list[dict[str, Any]]:
    cols = {"project": "project", "agent": "project, name", "model": "model",
            "day": "date(started, 'unixepoch')"}[group]
    db = connect(path)
    rows = db.execute(
        f"SELECT {cols}, COUNT(*), SUM(input_tokens), SUM(output_tokens), ROUND(SUM(cost_usd), 6), "
        f"ROUND(AVG(duration_ms), 1) FROM spans WHERE kind='llm' AND started>=? GROUP BY {cols} ORDER BY 1",
        (since,)).fetchall()
    keys = cols.replace("date(started, 'unixepoch')", "day").replace(" ", "").split(",")
    keys += ["llm_calls", "input_tokens", "output_tokens", "cost_usd", "avg_latency_ms"]
    return [dict(zip(keys, r)) for r in rows]


def recent_traces(path: str | Path, project: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    db = connect(path)
    q = ("SELECT trace_id, project, MIN(started), COUNT(*), SUM(CASE WHEN kind='llm' THEN 1 ELSE 0 END), "
         "SUM(CASE WHEN kind='tool' THEN 1 ELSE 0 END), ROUND(SUM(cost_usd), 6), "
         "SUM(CASE WHEN kind='guardrail' AND attrs LIKE '%\"passed\": false%' THEN 1 ELSE 0 END) FROM spans")
    args: list[Any] = []
    if project:
        q += " WHERE project=?"
        args.append(project)
    q += " GROUP BY trace_id, project ORDER BY MAX(started) DESC LIMIT ?"
    args.append(limit)
    keys = ["trace_id", "project", "started", "spans", "llm_calls", "tool_calls", "cost_usd", "guardrail_blocks"]
    return [dict(zip(keys, r)) for r in db.execute(q, args).fetchall()]


def trace_spans(path: str | Path, trace_id: str) -> list[dict[str, Any]]:
    db = connect(path)
    rows = db.execute("SELECT project, kind, name, started, duration_ms, model, input_tokens, output_tokens, "
                      "cost_usd, attrs FROM spans WHERE trace_id=? ORDER BY id", (trace_id,)).fetchall()
    keys = ["project", "kind", "name", "started", "duration_ms", "model", "input_tokens", "output_tokens",
            "cost_usd", "attrs"]
    out = []
    for r in rows:
        d = dict(zip(keys, r))
        d["attrs"] = json.loads(d["attrs"] or "{}")
        out.append(d)
    return out
