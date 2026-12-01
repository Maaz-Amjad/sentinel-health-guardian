"""The MCP gateway, in memory and over a real stdio subprocess."""

import asyncio
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server.server import TOOL_NAMES, build_server
from src import ROOT, load_config
from src.data import REFERENCE_TIME, build_baseline, build_runtime, stamp
from src.db import run_select
from src.llm import FakeTransport, LLMClient

PROVIDED = ROOT / "system_telemetry.db"


@pytest.fixture(scope="module")
def scenario_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project root whose active database is scenario D01 (disk full on SRV-003)."""
    root = tmp_path_factory.mktemp("mcp")
    data = load_config()["data"]
    baseline = build_baseline(root / data["scenario_db"])
    build_runtime("D01", baseline, root / data["runtime_db"])
    return root


def config(source: str = "scenario") -> dict[str, Any]:
    full = load_config()
    full["data"]["source"] = source
    return full


def call(root: Path, tool: str, arguments: dict[str, Any], source: str = "scenario") -> Any:
    async def run() -> Any:
        server = build_server(config(source), root)
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            return await session.call_tool(tool, arguments)

    return asyncio.run(run())


def result(root: Path, tool: str, arguments: dict[str, Any], source: str = "scenario") -> dict:
    response = call(root, tool, arguments, source)
    assert not response.isError, response.content
    return response.structuredContent


def test_exactly_four_tools_over_stdio() -> None:
    async def run() -> list[str]:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT),
            env={**get_default_environment(), "SENTINEL_LOG_PATH": os.environ["SENTINEL_LOG_PATH"]})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                answer = await session.call_tool(
                    "query_knowledge_base", {"query": "No space left on device. disk usage very high"})
                found = answer.structuredContent
                assert found["status"] == "ok" and found["passages"][0]["runbook"] == "disk-full-logs"
                return [t.name for t in (await session.list_tools()).tools]

    names = asyncio.run(run())
    assert sorted(names) == sorted(TOOL_NAMES) and len(names) == 4
    assert set(TOOL_NAMES) == {"get_system_logs", "execute_system_command",
                               "query_knowledge_base", "query_database"}


def test_logs_for_the_faulty_server(scenario_root: Path) -> None:
    out = result(scenario_root, "get_system_logs",
                 {"server_id": "SRV-003", "level": "error", "since_minutes": 30, "limit": 5})
    assert out["status"] == "ok" and out["reference_time"] == stamp(REFERENCE_TIME)
    assert len(out["logs"]) == 5
    assert {(r["server_id"], r["log_level"]) for r in out["logs"]} == {("SRV-003", "ERROR")}
    assert [s["server_id"] for s in out["servers"]] == ["SRV-003"] and len(out["all_servers"]) == 6
    assert out["servers"][0]["disk_usage_percent"] > 90
    newest = [w for w in out["error_windows"] if w["windows_ago"] == 0]
    assert newest[0]["errors"] >= 5 and out["history_windows"] >= 96
    assert all(q["sql"].startswith("SELECT") for q in out["queries"]) and out["queries"]


def test_reported_sql_reproduces_the_rows(scenario_root: Path) -> None:
    out = result(scenario_root, "get_system_logs", {"server_id": "SRV-003", "limit": 3})
    query = next(q for q in out["queries"] if "service_name, message" in q["sql"])
    path = scenario_root / load_config()["data"]["runtime_db"]
    rows = run_select(path, query["sql"], query["params"]).rows
    assert [r[1] for r in rows] == [r["timestamp"] for r in out["logs"]]


def test_limits_are_clamped(scenario_root: Path) -> None:
    out = result(scenario_root, "get_system_logs", {"since_minutes": 10**9, "limit": 10**9})
    assert len(out["logs"]) == 200


@pytest.mark.parametrize("arguments, status", [
    ({"server_id": "SRV-999"}, "not_found"),
    ({"server_id": "SRV-001' OR 1=1 --"}, "not_found"),
    ({"level": "FATAL"}, "invalid"),
])
def test_bad_arguments_are_refused(scenario_root: Path, arguments: dict, status: str) -> None:
    out = result(scenario_root, "get_system_logs", arguments)
    assert out["status"] == status and "logs" not in out


def test_wrong_argument_type_is_an_mcp_error(scenario_root: Path) -> None:
    assert call(scenario_root, "get_system_logs", {"limit": "many"}).isError


def test_missing_database(tmp_path: Path) -> None:
    out = result(tmp_path, "get_system_logs", {})
    assert out["status"] == "unavailable" and not list(tmp_path.glob("**/*.db"))


def test_corrupt_database_is_a_status_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / load_config()["data"]["scenario_db"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"this is not a database " * 100)
    out = result(tmp_path, "get_system_logs", {})
    assert out == {"status": "error", "message": "get_system_logs failed"}


@pytest.mark.parametrize("error", [sqlite3.OperationalError("db is locked /secret/path"),
                                   TypeError("boom")])
def test_unexpected_errors_do_not_reach_the_client(
    scenario_root: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fail(path: Path) -> None:
        raise error

    monkeypatch.setattr("mcp_server.server.get_schema", fail)
    out = result(scenario_root, "get_system_logs", {})
    assert out == {"status": "error", "message": "get_system_logs failed"}


@pytest.mark.skipif(not PROVIDED.exists(), reason="data pack not present")
def test_missing_data_is_said_not_invented() -> None:
    before = PROVIDED.read_bytes()
    out = result(ROOT, "get_system_logs", {"server_id": "SRV-002"}, source="provided")
    assert out["status"] == "no_data" and out["logs"] == [] and "SRV-002" in out["message"]
    assert out["servers"][0]["cpu_usage_percent"] == 88.5
    assert "disk_usage_percent" not in out["servers"][0]      # the data pack has no disk metric
    assert PROVIDED.read_bytes() == before


@pytest.mark.parametrize("tool, arguments, status", [
    ("execute_system_command",
     {"command": "system_reboot", "server_id": "SRV-002", "incident_id": "i", "runbook_id": "r",
      "approval_token": "anything"}, "blocked"),
])
def test_unbuilt_tools_refuse(scenario_root: Path, tool: str, arguments: dict, status: str) -> None:
    out = result(scenario_root, tool, arguments)
    assert out["status"] == status
    assert not out.get("rows") and not out.get("passages")


def test_query_database_through_the_gateway(scenario_root: Path, tmp_path: Path) -> None:
    """Runs the real CrewAI role in a worker thread, with a fake model."""
    reply = '{"answerable": true, "sql": "SELECT count(*) AS n FROM servers", "reason": ""}'
    client = LLMClient(config(), root=tmp_path, transport=FakeTransport([reply]))

    async def run() -> Any:
        server = build_server(config(), scenario_root, client=client, embedder=None)
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            return await session.call_tool("query_database", {"nl_query": "How many servers are there?"})

    out = asyncio.run(run()).structuredContent
    assert out["status"] == "ok" and out["rows"] == [[6]] and out["llm_calls"] == 1
    assert out["sql"] == "SELECT count(*) AS n FROM servers"


class FakeKB:
    """Stands in for the knowledge base; the real one is tested in test_kb.py."""

    min_score = 0.5

    def __init__(self, best: float) -> None:
        self.best = best

    def search(self, query: str, k: int) -> list[dict]:
        return [{"id": "disk-full-logs#symptoms", "runbook": "disk-full-logs", "title": "Disk full",
                 "category": "disk_full_logs", "section": "Symptoms", "text": "t", "score": self.best}] * k


@pytest.mark.parametrize("best, status", [(0.9, "ok"), (0.2, "no_match")])
def test_query_knowledge_base_reports_a_match_or_says_nothing_matches(
    scenario_root: Path, best: float, status: str
) -> None:
    async def run() -> Any:
        server = build_server(config(), scenario_root, kb=FakeKB(best))
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            return await session.call_tool("query_knowledge_base", {"query": "disk full", "k": 2})

    out = asyncio.run(run()).structuredContent
    assert out["status"] == status
    assert bool(out["passages"]) == (status == "ok") and (status == "ok" or out["best_score"] == 0.2)
