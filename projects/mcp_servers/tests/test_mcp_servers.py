import json
import sqlite3
import sys

import pytest

from agentkit import AutoApprover, MockLLM
from agentkit.hitl import ApprovalQueue, QueueApprover
from agentkit.mcp_bridge import MCPStdioToolset, tools_from_server
from mcp_servers import crm_server, erp_server, sql_server
from mcp_servers.ops_agent import build_agent, mock_policy


def tools(server):
    return {t.name: t for t in tools_from_server(server)}


def test_crm_crud_and_audit(tmp_path):
    srv = crm_server.create_server(tmp_path / "crm.db")
    t = tools(srv)
    r = json.loads(t["upsert_lead"].run({"company": "Zen Spa", "domain": "zenspa.com", "name": "Kim Ito",
                                         "title": "Owner", "email": "Kim@ZenSpa.com", "score": 70}))
    assert r["created"] and r["stage"] == "new" and r["email"] == "kim@zenspa.com"
    again = json.loads(t["upsert_lead"].run({"company": "Zen Spa", "domain": "zenspa.com", "name": "Kim Ito",
                                             "title": "CEO", "email": "kim@zenspa.com"}))
    assert not again["created"] and again["title"] == "CEO"
    t["update_stage"].run({"email": "kim@zenspa.com", "stage": "meeting", "value": 9000})
    assert json.loads(t["pipeline_summary"].run({}))["meeting"]["count"] == 1
    t["set_do_not_contact"].run({"email": "kim@zenspa.com"})
    with pytest.raises(RuntimeError, match="opted out"):
        t["log_activity"].run({"email": "kim@zenspa.com", "kind": "email_sent", "subject": "hi"})
    audit = srv.db.execute("SELECT tool, ok FROM audit_log").fetchall()
    assert ("log_activity", 0) in [tuple(a) for a in audit]


def test_readonly_role_blocks_writes(tmp_path):
    t = tools(crm_server.create_server(tmp_path / "c.db", role="readonly"))
    assert json.loads(t["search_contacts"].run({"query": ""}))
    with pytest.raises(RuntimeError, match="read-only"):
        t["update_stage"].run({"email": "priya@acmedental.com", "stage": "won"})


def test_erp_reorder_and_po_threshold(tmp_path):
    t = tools(erp_server.create_server(tmp_path / "erp.db"))
    low = json.loads(t["low_stock_report"].run({}))
    assert {i["sku"] for i in low} == {"CH-065", "WC-4K"}
    small = json.loads(t["create_purchase_order"].run({"sku": "WC-4K", "qty": 10}))
    big = json.loads(t["create_purchase_order"].run({"sku": "WC-4K", "qty": 200}))
    assert small["status"] == "approved" and big["status"] == "pending_approval"
    assert json.loads(t["check_stock"].run({"sku": "WC-4K"}))["incoming"] == 210


def test_sql_server_is_read_only(tmp_path):
    db = tmp_path / "erp.db"
    erp_server.create_server(db)
    t = tools(sql_server.create_server(db))
    assert "products" in json.loads(t["list_tables"].run({}))
    out = json.loads(t["run_query"].run({"sql": "SELECT sku, stock FROM products ORDER BY stock DESC LIMIT 2"}))
    assert out["rows"][0][0] == "CB-200"
    for bad in ["DELETE FROM products", "SELECT 1; DROP TABLE products", "PRAGMA writable_schema=1",
                "WITH x AS (SELECT 1) DELETE FROM products"]:
        with pytest.raises(RuntimeError):
            t["run_query"].run({"sql": bad})
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM products").fetchone()[0] == 5


def test_ops_agent_with_approval_gate(tmp_path):
    q = ApprovalQueue()
    agent = build_agent(MockLLM(mock_policy), QueueApprover(q), str(tmp_path / "c.db"), str(tmp_path / "e.db"))
    res = agent.run("Which products need reordering? Raise purchase orders for them.")
    assert "CH-065" in res.text and "Not executed" in res.text
    assert {i.payload["input"]["sku"] for i in q.list()} == {"CH-065", "WC-4K"}
    ok = build_agent(MockLLM(mock_policy), AutoApprover(True), str(tmp_path / "c2.db"), str(tmp_path / "e2.db"))
    assert "PO 1" in ok.run("Low stock? create purchase orders please").text
    assert "revenue" in ok.run("What was revenue last month?").text


def test_stdio_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_DATA_DIR", str(tmp_path))
    with MCPStdioToolset(sys.executable, ["-m", "mcp_servers", "erp"], env={"MCP_DATA_DIR": str(tmp_path),
                                                                          "PATH": "/usr/bin:/bin"}) as ts:
        by = {t.name: t for t in ts.tools}
        assert "check_stock" in by
        assert json.loads(by["check_stock"].run({"sku": "KB-MX"}))["on_hand"] == 64
