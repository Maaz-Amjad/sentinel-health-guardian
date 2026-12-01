"""The agents' only way to data and commands: the four MCP tools.

Gateway wraps an MCP client session and refuses to call anything else. open_gateway() starts
the real server as a separate process over stdio; memory_gateway() connects to a server object
inside the same process (tests).
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client

from src import ROOT

TOOLS = frozenset({"get_system_logs", "execute_system_command", "query_knowledge_base", "query_database"})
CALL_TIMEOUT = timedelta(seconds=180)     # a model call inside the server can wait for the rate limit


class GatewayError(RuntimeError):
    """An unknown tool was requested."""


class Gateway:
    def __init__(self, session: ClientSession) -> None:
        self.session = session

    async def call(self, tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call one of the four tools. A transport or server failure becomes status "error"."""
        if tool not in TOOLS:
            raise GatewayError(f"{tool!r} is not one of the gateway tools")
        try:
            result = await self.session.call_tool(tool, arguments or {}, read_timeout_seconds=CALL_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - the loop must be able to escalate instead of crash
            return {"status": "error", "message": f"{tool} could not be reached ({type(exc).__name__})"}
        if result.isError or not isinstance(result.structuredContent, dict):
            return {"status": "error", "message": f"{tool} returned an error"}
        return result.structuredContent


@asynccontextmanager
async def open_gateway(source: str | None = None, offline: bool = False) -> AsyncIterator[Gateway]:
    """Start `python -m mcp_server.server` and connect to it. Startup takes about half a minute
    (it loads the embedding model first)."""
    args = ["-m", "mcp_server.server"] + (["--source", source] if source else [])
    passed_on = {k: os.environ[k] for k in ("SENTINEL_LOG_PATH", "SENTINEL_OFFLINE") if k in os.environ}
    env = get_default_environment() | passed_on | ({"SENTINEL_OFFLINE": "1"} if offline else {})
    params = StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT), env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield Gateway(session)


@asynccontextmanager
async def memory_gateway(server: Any) -> AsyncIterator[Gateway]:
    """Connect to a FastMCP server object in this process (for tests)."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(server._mcp_server) as session:
        yield Gateway(session)
