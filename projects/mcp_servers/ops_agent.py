"""Operations copilot: one agent that works across CRM, ERP and SQL through MCP.

Demonstrates that any MCP-speaking agent can use the company's systems. Write tools
(purchase orders, CRM updates) go through a human approval gate.

    python -m mcp_servers.ops_agent "Which products need reordering? Raise POs for them."
    python -m mcp_servers.ops_agent --stdio "What's in our sales pipeline?"   # servers as subprocesses
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import ExitStack
from typing import Any

from agentkit import Agent, AutoApprover, ConsoleApprover, Tracer, get_llm
from agentkit.hitl import Approver
from agentkit.llm import MockRequest, call, call_many, say
from agentkit.mcp_bridge import MCPStdioToolset, tools_from_server

from . import crm_server, erp_server, sql_server

WRITE_TOOLS = {"create_purchase_order", "approve_purchase_order", "upsert_lead", "update_stage", "log_activity",
               "set_do_not_contact"}

INSTRUCTIONS = """You are the operations copilot for NovaGear. You have live access to the CRM, the ERP and a
read-only SQL warehouse through tools. Always fetch data with tools instead of guessing; quote exact figures.
For write actions (purchase orders, CRM changes) explain what you will do; a human approves each one.
Be concise: a short answer, then a compact table or list of the key numbers."""


def build_agent(llm: Any | None = None, approver: Approver | None = None, crm_db: str | None = None,
                erp_db: str | None = None) -> Agent:
    crm = crm_server.create_server(crm_db)
    erp = erp_server.create_server(erp_db)
    tools = tools_from_server(crm, approval_for=WRITE_TOOLS) + tools_from_server(erp, approval_for=WRITE_TOOLS)
    if erp_db and erp_db != ":memory:":
        tools += tools_from_server(sql_server.create_server(erp_db))
    return Agent("ops-copilot", INSTRUCTIONS, llm or get_llm(mock_policy), tools,
                 approver=approver or AutoApprover(True), max_turns=10, tracer=Tracer(project="mcp_servers"))


def mock_policy(req: MockRequest):
    q = req.first_user_text.lower()
    res = dict(req.tool_results())  # last result per tool
    if re.search(r"reorder|low stock|restock", q):
        if "low_stock_report" not in res:
            return call("low_stock_report")
        items = json.loads(res["low_stock_report"])
        if re.search(r"\b(raise|create|order)\b.*\bpo|purchase order", q) and "create_purchase_order" not in res:
            return call_many(*[("create_purchase_order", {"sku": i["sku"], "qty": i["suggested_qty"],
                                                          "reason": "below reorder point"}) for i in items])
        lines = [f"- {i['sku']} {i['name']}: {i['available']} available vs reorder point {i['reorder_point']} "
                 f"(suggest {i['suggested_qty']})" for i in items]
        pos = [r for n, r in req.tool_results() if n == "create_purchase_order"]
        po_txt = ""
        if pos:
            po_txt = "\n\nPurchase orders:\n" + "\n".join(
                (f"- PO {(p := json.loads(r))['po_id']}: {p['qty']} x {p['sku']} from {p['supplier']} "
                 f"${p['cost']:,.2f} [{p['status']}]") if not r.startswith(("Error", "Not executed")) else f"- {r}"
                for r in pos)
        return say(f"{len(items)} SKUs need reordering:\n" + "\n".join(lines) + po_txt)
    if "pipeline" in q:
        if "pipeline_summary" not in res:
            return call("pipeline_summary")
        p = json.loads(res["pipeline_summary"])
        active = {k: v for k, v in p.items() if v["count"]}
        return say("Pipeline: " + "; ".join(f"{k} {v['count']} (${v['value']:,.0f})" for k, v in active.items()))
    if re.search(r"revenue|sales|top customer", q):
        if "sales_summary" not in res:
            return call("sales_summary", days=30)
        s = json.loads(res["sales_summary"])
        top = s["top_customers"][0] if s["top_customers"] else {"customer": "n/a", "revenue": 0}
        return say(f"Last {s['days']} days: ${s['revenue']:,.0f} revenue from {s['orders']} orders ({s['units']} units). "
                   f"Top customer: {top['customer']} (${top['revenue']:,.0f}).")
    if "stock" in q:
        m = re.search(r"\b([A-Z]{2}-[A-Z0-9]{2,4})\b", req.first_user_text)
        if m and "check_stock" not in res:
            return call("check_stock", sku=m.group(1))
        if "check_stock" in res:
            s = json.loads(res["check_stock"])
            return say(f"{s['name']} ({s['sku']}): {s['available']} available, {s['incoming']} incoming.")
    if "sql" in q or "query" in q:
        if "run_query" not in res and "run_query" in req.tool_names:
            return call("run_query", sql="SELECT category, SUM(stock) AS units FROM products GROUP BY category ORDER BY units DESC")
        if "run_query" in res:
            return say("Query result:\n" + res["run_query"])
    if "search_contacts" not in res:
        return call("search_contacts", query="")
    return say("Here are the CRM contacts:\n" + res["search_contacts"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--stdio", action="store_true", help="spawn the MCP servers as subprocesses over stdio")
    ap.add_argument("--yes", action="store_true", help="auto-approve write actions")
    a = ap.parse_args()
    approver = AutoApprover(True) if a.yes else ConsoleApprover()
    q = " ".join(a.question)
    if a.stdio:
        with ExitStack() as stack:
            tools = []
            for name in ("crm", "erp"):
                ts = stack.enter_context(MCPStdioToolset(sys.executable, ["-m", "mcp_servers", name],
                                                         approval_for=WRITE_TOOLS))
                tools += ts.tools
            agent = Agent("ops-copilot", INSTRUCTIONS, get_llm(mock_policy), tools, approver=approver,
                  tracer=Tracer(project="mcp_servers"))
            print(agent.run(q).text)
    else:
        print(build_agent(approver=approver).run(q).text)


if __name__ == "__main__":
    main()
