"""Shared plumbing for the company-system MCP servers: SQLite access, audit log, access control."""
from __future__ import annotations

import functools
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

from mcp.server.mcpserver.exceptions import ToolError

DATA_DIR = Path(os.getenv("MCP_DATA_DIR", Path.home() / ".ai-agents-workspace"))


def connect(name: str, path: str | Path | None = None) -> sqlite3.Connection:
    if path is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / f"{name}.sqlite3"
    db = sqlite3.connect(str(path), check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
                  server TEXT, tool TEXT, args TEXT, ok INTEGER, error TEXT)""")
    return db


def rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


class AccessDenied(PermissionError):
    pass


class Guard:
    """Role-based access + audit trail for every tool call.

    ``MCP_ROLE=readonly`` disables every tool marked ``write=True`` - point untrusted
    agents at a read-only server and trusted workflows at a read-write one.
    """

    def __init__(self, db: sqlite3.Connection, server: str, role: str | None = None) -> None:
        self.db, self.server = db, server
        self.role = role or os.getenv("MCP_ROLE", "readwrite")
        # One connection is shared by concurrent tool calls; serialise access to it.
        self.lock = threading.RLock()

    def __call__(self, write: bool = False) -> Callable:
        def deco(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.lock:
                    return self._call(fn, write, args, kwargs)

            return wrapper

        return deco

    def _call(self, fn: Callable, write: bool, args: tuple, kwargs: dict) -> Any:
        err = None
        try:
            if write and self.role == "readonly":
                raise AccessDenied(f"{fn.__name__} is a write operation; this server is read-only")
            return fn(*args, **kwargs)
        except (ValueError, PermissionError, LookupError) as e:
            err = str(e)
            # ToolError messages reach the client; other exceptions stay server-side.
            raise ToolError(err) from e
        except Exception as e:
            err = repr(e)
            raise
        finally:
            self.db.execute("INSERT INTO audit_log(ts,server,tool,args,ok,error) VALUES (?,?,?,?,?,?)",
                            (time.time(), self.server, fn.__name__, json.dumps(kwargs, default=str),
                             int(err is None), err))
            self.db.commit()
