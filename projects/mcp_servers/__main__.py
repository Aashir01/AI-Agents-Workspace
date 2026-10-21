"""Run a company-system MCP server.

    python -m mcp_servers crm                       # stdio (Claude Desktop / Claude Code / agents)
    python -m mcp_servers erp --transport streamable-http --port 8001
    python -m mcp_servers sql --db ~/.ai-agents-workspace/erp.sqlite3
    MCP_ROLE=readonly python -m mcp_servers crm      # disable all write tools
"""
from __future__ import annotations

import argparse

from . import crm_server, erp_server, sql_server


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("server", choices=["crm", "erp", "sql"])
    ap.add_argument("--db", help="SQLite path (default ~/.ai-agents-workspace/<server>.sqlite3)")
    ap.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.server == "sql":
        if not a.db:
            ap.error("--db is required for the sql server")
        srv = sql_server.create_server(a.db)
    else:
        srv = (crm_server if a.server == "crm" else erp_server).create_server(a.db)
    kw = {} if a.transport == "stdio" else {"host": a.host, "port": a.port}
    srv.run(a.transport, **kw)


if __name__ == "__main__":
    main()
