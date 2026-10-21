# 08 · Custom MCP Servers for Company Systems

Three production-style **Model Context Protocol** servers that expose a company's own systems to *any* AI
agent: Claude Desktop, Claude Code, the Claude API MCP connector, or the agents in this repo.

**Builds on:** Writing your own MCP server (wk 6)

| Server | Tools | Resources / prompts |
|---|---|---|
| `crm` | `search_contacts`, `get_contact`, `upsert_lead` (idempotent), `update_stage`, `log_activity`, `set_do_not_contact`, `pipeline_summary` | `crm://pipeline`, `follow_up` prompt |
| `erp` | `list_products`, `check_stock`, `low_stock_report`, `create_purchase_order`, `approve_purchase_order`, `sales_summary` | `erp://inventory` |
| `sql` | `list_tables`, `describe_table`, `run_query` | – |

## Enterprise controls

- **Audit trail** – every tool call (args, success, error) is written to an `audit_log` table.
- **Role-based access** – `MCP_ROLE=readonly` disables every write tool on a server.
- **Approval thresholds** – purchase orders over $5,000 are created as `pending_approval`.
- **Compliance** – `do_not_contact` contacts can't be emailed (CAN-SPAM / GDPR opt-out).
- **Defence-in-depth SQL** – read-only connection, single SELECT only, SQLite authorizer denies writes/DDL/PRAGMA/ATTACH, 5s timeout, 200-row cap.
- **Safe errors** – only deliberate `ToolError` messages reach the client; unexpected exceptions stay server-side.

## Run

```bash
python -m mcp_servers crm                                    # stdio
python -m mcp_servers erp --transport streamable-http --port 8001
python -m mcp_servers sql --db ~/.ai-agents-workspace/erp.sqlite3
MCP_ROLE=readonly python -m mcp_servers crm
```

Register with Claude Code / Claude Desktop (see `mcp.example.json`), e.g.
`claude mcp add crm -- python -m mcp_servers crm`.

## Ops copilot (MCP client)

`ops_agent.py` is one agent working across all three servers, with write tools behind a human approval gate:

```bash
python -m mcp_servers.ops_agent "Which products need reordering? Raise purchase orders for them."
python -m mcp_servers.ops_agent --stdio --yes "What's in our sales pipeline?"   # servers as subprocesses
```
