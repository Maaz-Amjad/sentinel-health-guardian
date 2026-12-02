"""MCP server with exactly four tools, over stdio.

Every tool returns a dict with a "status". A tool that finds nothing says so; it never fills
gaps, and it never raises to the client. A failure inside execute_system_command is a block.

Run: python -m mcp_server.server [--source provided|scenario]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import anyio
from mcp.server.fastmcp import FastMCP

from src import ROOT, load_config
from src.db import active_db, get_schema, reference_time, run_select
from src.observability import log_event
from src import tracing
from src.tracing import span

TOOL_NAMES = ("get_system_logs", "execute_system_command", "query_knowledge_base", "query_database")
LOG_LEVELS = ("INFO", "WARN", "ERROR")
MAX_LOG_ROWS = 200
MAX_SINCE_MINUTES = 7 * 24 * 60
MAX_AGGREGATE_ROWS = 5000
# A log timestamp ('YYYY-MM-DD HH:MM:SS[.ffffff]') as whole microseconds. julianday() would
# round, and put rows on the wrong side of a window boundary.
MICROSECONDS = ("CAST(strftime('%s', substr(timestamp, 1, 19)) AS INTEGER) * 1000000 "
                "+ CAST(substr(substr(timestamp, 21) || '000000', 1, 6) AS INTEGER)")


def _microseconds(stamp: str) -> int:
    """The same number as MICROSECONDS, computed in Python."""
    moment = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
    return (moment - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1)


class _Queries:
    """Runs SELECTs and remembers them, so reports can show the SQL that was used."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.log: list[dict[str, Any]] = []

    def __call__(self, sql: str, params: tuple = (), max_rows: int = MAX_LOG_ROWS) -> list[dict]:
        self.log.append({"sql": sql, "params": list(params)})
        result = run_select(self.path, sql, params, max_rows=max_rows)
        return [dict(zip(result.columns, row)) for row in result.rows]


def system_logs(config: dict[str, Any], root: Path, server_id: str | None, level: str | None,
                since_minutes: int, limit: int) -> dict[str, Any]:
    """Log rows, error counts per time window, level counts and current server metrics."""
    path = active_db(config, root)
    query = _Queries(path)
    servers = query("SELECT server_id, hostname, region, status, cpu_usage_percent, "
                    "memory_usage_percent FROM servers ORDER BY server_id")
    known = [s["server_id"] for s in servers]
    if server_id is not None and server_id not in known:
        return {"status": "not_found", "message": f"unknown server_id; known: {', '.join(known)}"}
    level = level.upper() if level else None
    if level is not None and level not in LOG_LEVELS:
        return {"status": "invalid", "message": f"level must be one of {', '.join(LOG_LEVELS)}"}
    since_minutes = max(1, min(since_minutes, MAX_SINCE_MINUTES))
    limit = max(1, min(limit, MAX_LOG_ROWS))

    if "metrics" in get_schema(path):
        for server in servers:
            disk = query("SELECT disk_usage_percent FROM metrics WHERE server_id = ? "
                         "ORDER BY timestamp DESC LIMIT 1", (server["server_id"],))
            server["disk_usage_percent"] = disk[0]["disk_usage_percent"] if disk else None

    now = reference_time(path)
    if now is None:
        return {"status": "no_data", "message": "the database has no log or metric rows",
                "servers": servers, "logs": [], "queries": query.log}
    since = str(datetime.fromisoformat(now) - timedelta(minutes=since_minutes))
    window = int(config["monitor"]["window_minutes"])

    where, params = "timestamp >= ?", [since]
    if server_id:
        where, params = where + " AND server_id = ?", params + [server_id]
    level_counts = query(
        f"SELECT server_id, log_level, count(*) AS count FROM logs WHERE {where} "
        "GROUP BY server_id, log_level ORDER BY server_id, log_level",
        tuple(params), MAX_AGGREGATE_ROWS)
    if level:
        where, params = where + " AND log_level = ?", params + [level]
    rows = query(
        f"SELECT server_id, timestamp, log_level, service_name, message FROM logs WHERE {where} "
        "ORDER BY timestamp DESC LIMIT ?", (*params, limit), limit)

    # Window k holds rows aged k up to (not including) k+1 windows; window 0 is the newest.
    # Whole microseconds keep the boundaries exact. Windows with no logs are absent here.
    scope, scope_params = ("WHERE server_id = ? ", (server_id,)) if server_id else ("", ())
    error_windows = query(
        f"SELECT server_id, (? - ({MICROSECONDS})) / ? AS windows_ago, "
        "sum(log_level = 'ERROR') AS errors, count(*) AS total FROM logs "
        f"{scope}GROUP BY server_id, windows_ago ORDER BY server_id, windows_ago",
        (_microseconds(now), window * 60 * 1_000_000, *scope_params), MAX_AGGREGATE_ROWS)

    # How far back each server's logs go, in windows. 0 means it has none: no baseline.
    oldest = {r["server_id"]: r["oldest"] for r in query(
        f"SELECT server_id, min(timestamp) AS oldest FROM logs {scope}GROUP BY server_id",
        scope_params)}
    history_by_server = {
        s: 0 if s not in oldest else
        (datetime.fromisoformat(now) - datetime.fromisoformat(oldest[s])) // timedelta(minutes=window) + 1
        for s in ([server_id] if server_id else known)
    }

    result = {
        "status": "ok",
        "reference_time": now,
        "since": since,
        "servers": [s for s in servers if server_id in (None, s["server_id"])],
        "all_servers": servers,
        "logs": rows,
        "level_counts": level_counts,
        "window_minutes": window,
        "history_windows": max(history_by_server.values(), default=0),
        "history_by_server": history_by_server,
        "error_windows": error_windows,
        "queries": query.log,
    }
    if not rows:
        result["status"] = "no_data"
        result["message"] = (f"no log rows match server={server_id or 'any'}, level={level or 'any'} "
                             f"in the last {since_minutes} minutes before {now}")
    return result


def _guarded(tool: str, action: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a tool body; log it; turn failures into a status without internal details."""
    try:
        with span(f"mcp.{tool}", "tool", {"tool": tool}) as run:
            result = action()
            if run is not None:
                run.end(outputs={"status": result.get("status")})
    except FileNotFoundError:
        result = {"status": "unavailable", "message": "the configured database does not exist"}
    except Exception as exc:  # noqa: BLE001 - nothing internal may reach the client
        log_event("tool_failed", "error", tool=tool, error=type(exc).__name__)
        result = {"status": "error", "message": f"{tool} failed"}
    log_event("tool_call", tool=tool, status=result.get("status"))
    return result


def build_server(config: dict[str, Any] | None = None, root: Path = ROOT,
                 client: Any = None, embedder: Any = None, kb: Any = None) -> FastMCP:
    """client, embedder and kb are replaced by fakes in tests."""
    config = config or load_config()
    server = FastMCP("sentinel", log_level="WARNING")
    shared: dict[str, Any] = {}

    @server.tool()
    def get_system_logs(server_id: str | None = None, level: str | None = None,
                        since_minutes: int = 60, limit: int = 50) -> dict[str, Any]:
        """Recent log rows, error counts per time window and current server metrics.
        Times are relative to the newest row in the database."""
        return _guarded("get_system_logs",
                        lambda: system_logs(config, root, server_id, level, since_minutes, limit))

    def run_command(command: str, server_id: str, incident_id: str, runbook_id: str,
                    approval_token: str | None, request_id: str | None) -> dict[str, Any]:
        from src import kb as knowledge
        from src import policy, simulator

        runtime = root / config["data"]["runtime_db"]
        if request_id and active_db(config, root).resolve() == runtime.resolve():
            seen = simulator.lookup(request_id, runtime)     # this request already ran: do not run it again
            if seen is not None:
                if (seen["command"], seen["server"], seen.get("incident")) != (command, server_id, incident_id):
                    return {"status": "blocked", "rule": "P0", "risk": None, "simulated": True,
                            "message": "this request id was already used for another action or incident"}
                return {"status": "executed", "rule": "P5", "risk": None, "simulated": True,
                        "message": "already executed; not run again", "output": seen["output"],
                        "replayed": True}
        try:
            if "kb" not in shared:
                shared["kb"] = kb or knowledge.build(config, root, embedder)
            runbooks = shared["kb"]
        except Exception:  # noqa: BLE001 - without runbooks the policy still runs, and blocks P3
            runbooks = None
        db = active_db(config, root)
        ledger = policy.UsedTokens(root / config["policy"]["ledger_path"])
        decision = policy.decide(command, server_id, incident_id, runbook_id, approval_token, config,
                                 db, runbooks, ledger)
        result = {"status": decision.status, "rule": decision.rule, "risk": decision.risk,
                  "message": decision.message, "simulated": True}
        if decision.status == "executed":
            try:
                # only the database that was checked may be changed
                result["output"] = simulator.apply(command, server_id,
                                                   runtime if db.resolve() == runtime.resolve() else None,
                                                   config["seed"], request_id, incident_id)
            except BaseException:
                if decision.nonce:
                    ledger.release(decision.nonce)      # nothing ran, so the approval is not spent
                raise
        return result

    @server.tool()
    async def execute_system_command(command: str, server_id: str, incident_id: str, runbook_id: str,
                                     approval_token: str | None = None,
                                     request_id: str | None = None) -> dict[str, Any]:
        """Run a simulated remediation command, subject to the command policy. Nothing is run
        for real. Returns executed, blocked (with the rule) or approval_required. With a
        request_id, repeating the request returns the first result instead of running it again."""
        result = await anyio.to_thread.run_sync(
            _guarded, "execute_system_command",
            lambda: run_command(command, server_id, incident_id, runbook_id, approval_token, request_id))
        if result.get("status") == "error":     # a failure never counts as permission
            result = {"status": "blocked", "rule": "P0", "risk": None, "simulated": True,
                      "message": "the command could not be checked; nothing was run"}
        return result

    def search_runbooks(query: str, k: int) -> dict[str, Any]:
        from src import kb as knowledge

        if "kb" not in shared:
            shared["kb"] = kb or knowledge.build(config, root, embedder)
        passages = shared["kb"].search(query[:2000], max(1, min(k, 10)))
        floor = shared["kb"].min_score
        if not passages or passages[0]["score"] < floor:
            return {"status": "no_match", "passages": [], "min_score": floor,
                    "best_score": passages[0]["score"] if passages else None,
                    "message": "no runbook matches this query"}
        return {"status": "ok", "passages": passages, "min_score": floor}

    @server.tool()
    async def query_knowledge_base(query: str, k: int = 3) -> dict[str, Any]:
        """Search the runbooks. Returns passages with ids and scores, or says nothing matches."""
        return await anyio.to_thread.run_sync(
            _guarded, "query_knowledge_base", lambda: search_runbooks(query, k))

    def ask_database(question: str) -> dict[str, Any]:
        from src.embed import default_embedder
        from src.llm import Budget, LLMClient
        from src.nl2sql import Settings, answer_question

        if "client" not in shared:
            shared["client"] = client or LLMClient(config, root=root)
        return answer_question(question, active_db(config, root), Settings.from_config(config),
                               shared["client"], embedder or default_embedder(), Budget(max_calls=1))

    @server.tool()
    async def query_database(nl_query: str) -> dict[str, Any]:
        """Answer a question about the telemetry database. Returns the SQL used and the rows,
        or says why the data cannot answer."""
        # a worker thread: CrewAI refuses to run inside the server's event loop
        return await anyio.to_thread.run_sync(
            _guarded, "query_database", lambda: ask_database(nl_query))

    return server


def preload() -> None:
    """Load the heavy libraries before stdio starts. On Windows a first import in a worker
    thread, while another thread is blocked reading stdin, can hang for good."""
    with redirect_stdout(sys.stderr):
        import crewai  # noqa: F401
        import dotenv  # noqa: F401
        from google import genai  # noqa: F401

        import faiss  # noqa: F401

        import src.nl2sql  # noqa: F401
        from src import kb as knowledge
        from src.embed import default_embedder

        try:
            default_embedder().encode(["warm up"])
            knowledge.build()                      # also writes the embedding cache
        except Exception as exc:  # noqa: BLE001 - e.g. model not downloaded yet
            log_event("preload_failed", "warning", error=type(exc).__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("provided", "scenario"), help="override data.source")
    args = parser.parse_args()
    config = load_config()
    if args.source:
        config["data"]["source"] = args.source
    tracing.setup(config)
    preload()
    build_server(config).run("stdio")


if __name__ == "__main__":
    main()
