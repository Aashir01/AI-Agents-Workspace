"""Operations dashboard for all eight agents: approvals, costs, traces and the MCP audit log.

    AGENTKIT_OPS_DB=ops.sqlite3 uvicorn dashboard.app:app --port 8100

Every project writes to the same ops database when ``AGENTKIT_OPS_DB`` is set: queue items
(SDR emails awaiting approval, documents for review, support handoffs, trades...) and trace
spans (LLM calls with tokens and cost, tool calls, guardrail verdicts). This app reads that
database; approving an item here marks it approved, and the owning worker carries it out
on its next run (``ApprovalQueue.claim``), e.g. ``python -m ai_sdr --send-approved``.

Auth: the same ``AGENTKIT_API_KEYS`` as the other services. Reads need any key; decisions
need an ``admin`` key. With no keys configured it runs open, for local use only.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agentkit.hitl import ApprovalQueue
from agentkit.ops import connect, cost_by, recent_traces, trace_spans
from agentkit.security import Principal, Security

PROJECTS = ["support_agent", "ai_sdr", "deep_research", "fin_research", "browser_sidekick", "software_team",
            "doc_workflows", "mcp_servers"]


class Decision(BaseModel):
    status: Literal["approved", "rejected"]
    note: str = Field("", max_length=2000)


def create_app(ops_db: str | Path | None = None, mcp_data_dir: str | Path | None = None,
               security: Security | None = None) -> FastAPI:
    db_path = str(ops_db or os.getenv("AGENTKIT_OPS_DB") or "ops.sqlite3")
    mcp_dir = Path(mcp_data_dir or os.getenv("MCP_DATA_DIR", Path.home() / ".ai-agents-workspace"))
    sec = security or Security()
    queue = ApprovalQueue(db_path)
    connect(db_path)  # make sure the spans table exists
    app = FastAPI(title="Agent operations dashboard")

    @app.get("/api/overview")
    def overview(_: Principal = Depends(sec.principal)) -> dict[str, Any]:
        day = time.time() - 86400
        today = {r["project"]: r for r in cost_by(db_path, "project", since=day)}
        total = {r["project"]: r for r in cost_by(db_path, "project")}
        counts = queue.counts()
        rows = []
        for p in sorted(set(PROJECTS) | set(total) | {c["project"] for c in counts}):
            rows.append({"project": p,
                         "pending": sum(c["count"] for c in counts if c["project"] == p and c["status"] == "pending"),
                         "cost_today": (today.get(p) or {}).get("cost_usd") or 0.0,
                         "cost_total": (total.get(p) or {}).get("cost_usd") or 0.0,
                         "llm_calls": (total.get(p) or {}).get("llm_calls") or 0})
        return {"projects": rows, "pending": sum(r["pending"] for r in rows),
                "cost_today": round(sum(r["cost_today"] for r in rows), 4),
                "cost_total": round(sum(r["cost_total"] for r in rows), 4)}

    @app.get("/api/queue")
    def list_queue(status: str = "pending", project: str | None = None, kind: str | None = None,
                   _: Principal = Depends(sec.principal)) -> list[dict[str, Any]]:
        items = queue.list(status=status or None, kind=kind, project=project, all_projects=project is None)
        return [i.__dict__ for i in reversed(items)]

    @app.post("/api/queue/{item_id}")
    def decide(item_id: int, body: Decision, p: Principal = Depends(sec.admin)) -> dict[str, Any]:
        item = queue.get(item_id)
        if not item:
            raise HTTPException(404, "item not found")
        if item.status != "pending":
            raise HTTPException(409, f"already {item.status}")
        queue.resolve(item_id, body.status, note=body.note, by=p.key_id, at=time.time())
        return {"ok": True, "id": item_id, "status": body.status}

    @app.get("/api/costs")
    def costs(group: Literal["project", "agent", "model", "day"] = "project", days: float = 30,
              _: Principal = Depends(sec.principal)) -> list[dict[str, Any]]:
        return cost_by(db_path, group, since=time.time() - days * 86400)

    @app.get("/api/traces")
    def traces(project: str | None = None, limit: int = 50, _: Principal = Depends(sec.principal)):
        return recent_traces(db_path, project, min(limit, 500))

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str, _: Principal = Depends(sec.principal)):
        spans = trace_spans(db_path, trace_id)
        if not spans:
            raise HTTPException(404, "trace not found")
        return spans

    @app.get("/api/audit")
    def audit(limit: int = 100, failed_only: bool = False, _: Principal = Depends(sec.principal)):
        """Every MCP tool call (who/what/args/ok) from the company-system servers' audit logs."""
        out: list[dict[str, Any]] = []
        for f in sorted(mcp_dir.glob("*.sqlite3")) if mcp_dir.exists() else []:
            try:
                db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
                q = "SELECT ts, server, tool, args, ok, error FROM audit_log"
                q += " WHERE ok=0" if failed_only else ""
                for r in db.execute(q + " ORDER BY id DESC LIMIT ?", (limit,)):
                    out.append(dict(zip(["ts", "server", "tool", "args", "ok", "error"], r)))
                db.close()
            except sqlite3.Error:
                continue
        return sorted(out, key=lambda r: -r["ts"])[:limit]

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "db": db_path}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "index.html").read_text()

    return app


app = create_app()
