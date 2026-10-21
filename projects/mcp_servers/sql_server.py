"""Read-only SQL analytics MCP server for any SQLite database.

Safety layers: (1) the connection is opened read-only (``mode=ro``); (2) only a
single SELECT/WITH statement is accepted; (3) SQLite's authorizer denies every
write/DDL/PRAGMA/ATTACH action; (4) results are row-capped and the query is time-limited.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

MAX_ROWS = 200
ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _authorizer(action, arg1, arg2, dbname, source):
    if action in ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("only one statement is allowed")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("only SELECT queries are allowed")
    return s


def create_server(db_path: str | Path) -> MCPServer:
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    db = sqlite3.connect(uri, uri=True, check_same_thread=False)
    db.row_factory = sqlite3.Row
    mcp = MCPServer("sql", instructions="Read-only analytics. Call list_tables and describe_table before writing SQL.")

    @mcp.tool()
    def list_tables() -> list[str]:
        """Names of all tables."""
        return [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

    @mcp.tool()
    def describe_table(table: str) -> list[dict[str, Any]]:
        """Columns and types of a table, plus 3 sample rows."""
        if table not in list_tables():
            raise ToolError(f"unknown table {table}")
        cols = [{"column": r[1], "type": r[2]} for r in db.execute(f'PRAGMA table_info("{table}")')]
        sample = [dict(r) for r in db.execute(f'SELECT * FROM "{table}" LIMIT 3')]
        return cols + [{"sample_rows": sample}]

    @mcp.tool()
    def run_query(sql: str) -> dict[str, Any]:
        """Run one read-only SELECT query; returns columns and up to 200 rows."""
        try:
            q = validate_sql(sql)
        except ValueError as e:
            raise ToolError(str(e)) from e
        deadline = time.time() + 5
        db.set_authorizer(_authorizer)
        db.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
        try:
            cur = db.execute(q)
            data = cur.fetchmany(MAX_ROWS + 1)
        except sqlite3.DatabaseError as e:
            raise ToolError(f"query rejected: {e}") from e
        finally:
            db.set_authorizer(None)
            db.set_progress_handler(None, 0)
        cols = [d[0] for d in cur.description or []]
        return {"columns": cols, "rows": [list(r) for r in data[:MAX_ROWS]], "truncated": len(data) > MAX_ROWS}

    return mcp
