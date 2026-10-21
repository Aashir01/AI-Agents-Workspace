"""Model Context Protocol bridge.

* ``tools_from_server(server)`` - expose an in-process ``MCPServer``'s tools as agent tools.
* ``MCPStdioToolset``           - connect to any external MCP server over stdio (e.g. the
  Playwright MCP server, or the servers in ``projects/mcp_servers``) and expose its tools.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict

from .tools import Tool


class _Passthrough(BaseModel):
    model_config = ConfigDict(extra="allow")


def _result_text(result: Any) -> str:
    if getattr(result, "is_error", False):
        texts = [getattr(c, "text", "") for c in getattr(result, "content", [])]
        raise RuntimeError("; ".join(texts) or "MCP tool error")
    sc = getattr(result, "structured_content", None)
    if sc:
        return json.dumps(sc.get("result", sc) if isinstance(sc, dict) else sc, indent=2, default=str)
    return "\n".join(getattr(c, "text", str(c)) for c in getattr(result, "content", []))


class _MCPTool(Tool):
    def __init__(self, name: str, description: str, schema: dict[str, Any], caller, requires_approval=False):
        super().__init__(name, description, caller, _Passthrough, requires_approval)
        self._schema = schema

    @property
    def schema(self) -> dict[str, Any]:
        s = dict(self._schema)
        s.pop("title", None)
        return {"name": self.name, "description": self.description, "input_schema": s}

    def run(self, args: dict[str, Any]) -> str:
        return self.fn(args)


def _run_sync(coro):
    """Run a coroutine from sync code, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def target():
        box["v"] = asyncio.run(coro)

    t = threading.Thread(target=target)
    t.start()
    t.join()
    return box["v"]


def tools_from_server(server: Any, prefix: str = "", approval_for: set[str] | None = None) -> list[Tool]:
    """Wrap every tool on an in-process ``mcp.server.mcpserver.MCPServer``."""
    approval_for = approval_for or set()
    listed = _run_sync(server.list_tools())
    tools = []
    for t in listed:
        def caller(args, _name=t.name):
            try:
                result = _run_sync(server.call_tool(_name, args))
            except Exception as e:  # in-process servers raise instead of returning is_error
                raise RuntimeError(str(e)) from None
            return _result_text(result)

        tools.append(_MCPTool(prefix + t.name, t.description or t.name, t.input_schema, caller,
                              t.name in approval_for))
    return tools


class MCPStdioToolset:
    """Keeps a stdio MCP session open on a background event loop.

    >>> with MCPStdioToolset("npx", ["@playwright/mcp@latest", "--headless"]) as ts:
    ...     agent = Agent("browser", "...", llm, tools=ts.tools)
    """

    def __init__(self, command: str, args: list[str] | None = None, env: dict[str, str] | None = None,
                 approval_for: set[str] | None = None) -> None:
        self.command, self.args, self.env = command, args or [], env
        self.approval_for = approval_for or set()
        self.tools: list[Tool] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._session = None
        self._stack = None

    def _submit(self, coro, timeout: float = 120):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _open(self):
        from contextlib import AsyncExitStack

        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        self._stack = AsyncExitStack()
        params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        return await self._session.list_tools()

    def __enter__(self) -> "MCPStdioToolset":
        self._thread.start()
        listed = self._submit(self._open())
        for t in listed.tools:
            def caller(args, _name=t.name):
                return _result_text(self._submit(self._session.call_tool(_name, args)))

            self.tools.append(_MCPTool(t.name, t.description or t.name, t.input_schema, caller,
                                       t.name in self.approval_for))
        return self

    def __exit__(self, *exc) -> None:
        if self._stack is not None:
            try:
                self._submit(self._stack.aclose(), timeout=15)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
