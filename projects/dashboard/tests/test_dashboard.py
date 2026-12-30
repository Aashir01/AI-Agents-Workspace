"""Dashboard end to end: agents write to one ops DB, the dashboard reads it and approvals flow back."""
from __future__ import annotations

from fastapi.testclient import TestClient

from agentkit.hitl import ApprovalQueue, QueueApprover
from agentkit.security import KeyStore, RateLimiter, Security
from dashboard.app import create_app


def test_dashboard_sees_every_project_and_approval_reaches_the_worker(tmp_path, monkeypatch):
    db = tmp_path / "ops.sqlite3"
    monkeypatch.setenv("AGENTKIT_OPS_DB", str(db))
    monkeypatch.setenv("MCP_DATA_DIR", str(tmp_path / "mcp"))
    (tmp_path / "mcp").mkdir()
    from ai_sdr.pipeline import Outbox, SDRPipeline
    from doc_workflows.pipeline import DocumentProcessor
    from mcp_servers.ops_agent import build_agent
    from support_agent.agent import SupportAgent

    SupportAgent("clinic").chat("I want to talk to a person")                    # handoff ticket + spans
    DocumentProcessor().process("projects/doc_workflows/data/inbox/contract_cloudhost_msa.txt")  # review item
    sdr_queue = ApprovalQueue.shared("ai_sdr")
    outbox = Outbox(tmp_path / "outbox.sqlite3")
    crm = str(tmp_path / "sdr_crm.sqlite3")
    SDRPipeline(approver=QueueApprover(sdr_queue), outbox=outbox, crm_db=crm).run(limit=2)   # emails await approval
    build_agent(crm_db=str(tmp_path / "mcp/crm.sqlite3"), erp_db=str(tmp_path / "mcp/erp.sqlite3")).run(
        "Which products are below their reorder point?")                         # MCP audit rows

    sec = Security(KeyStore("sk_admin:ops:admin,sk_view:ops"), RateLimiter(1000))
    c = TestClient(create_app(db, tmp_path / "mcp", security=sec))
    admin, view = {"X-API-Key": "sk_admin"}, {"X-API-Key": "sk_view"}
    assert c.get("/api/overview").status_code == 401
    o = c.get("/api/overview", headers=view).json()
    by = {p["project"]: p for p in o["projects"]}
    assert by["support_agent"]["pending"] >= 1 and by["doc_workflows"]["pending"] >= 1 and by["ai_sdr"]["pending"] >= 1
    assert by["support_agent"]["llm_calls"] >= 1 and by["mcp_servers"]["llm_calls"] >= 1

    emails = c.get("/api/queue?project=ai_sdr", headers=view).json()
    assert emails and all(e["kind"] == "approval" for e in emails)
    assert c.post(f"/api/queue/{emails[0]['id']}", json={"status": "approved"}, headers=view).status_code == 403
    assert c.post(f"/api/queue/{emails[0]['id']}", json={"status": "approved", "note": "looks good"},
                  headers=admin).json()["ok"]
    assert c.post(f"/api/queue/{emails[0]['id']}", json={"status": "rejected"}, headers=admin).status_code == 409
    sent = SDRPipeline(outbox=outbox, crm_db=crm).send_approved(sdr_queue)                   # worker picks it up
    assert len(sent) == 1 and len(outbox.sent()) == 1

    costs = c.get("/api/costs?group=agent", headers=view).json()
    assert any(r["project"] == "support_agent" for r in costs)
    traces = c.get("/api/traces", headers=view).json()
    assert traces and c.get(f"/api/traces/{traces[0]['trace_id']}", headers=view).json()
    audit = c.get("/api/audit", headers=view).json()
    assert any(a["tool"] == "low_stock_report" for a in audit)
    assert "Agent operations" in c.get("/").text
