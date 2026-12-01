"""execute_system_command with a request id: a repeat returns the first result and runs nothing."""

import asyncio
import sqlite3
from contextlib import closing
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server.server import build_server
from src import approval


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, "r" * 32)


def call(w, knowledge, name: str, server: str, runbook: str, token: str | None = None,
         request_id: str | None = None, incident: str = "INC-1") -> dict:
    async def go() -> Any:
        server_ = build_server(w.config, w.root, kb=knowledge)
        async with create_connected_server_and_client_session(server_._mcp_server) as session:
            return await session.call_tool("execute_system_command", {
                "command": name, "server_id": server, "incident_id": incident, "runbook_id": runbook,
                "approval_token": token, "request_id": request_id})

    response = asyncio.run(go())
    assert not response.isError, response.content
    return response.structuredContent


def metrics(w) -> int:
    with closing(sqlite3.connect(w.runtime)) as con:
        return con.execute("SELECT count(*) FROM metrics").fetchone()[0]


def test_a_repeated_request_returns_the_first_result_without_running_again(world, knowledge) -> None:
    w = world("D05")
    token = approval.issue("INC-1", "restart_service", "SRV-001", 900)
    first = call(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", token, "INC-1:1")
    rows = metrics(w)
    again = call(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", None, "INC-1:1")
    assert first["status"] == again["status"] == "executed" and again["output"] == first["output"]
    assert again.get("replayed") is True and metrics(w) == rows        # no token needed, nothing re-run


def test_a_request_id_cannot_be_reused_for_another_action(world, knowledge) -> None:
    w = world("D05")
    call(w, knowledge, "clear_cache", "SRV-001", "", request_id="INC-1:1")
    rows = metrics(w)
    other = call(w, knowledge, "rotate_logs", "SRV-001", "", request_id="INC-1:1")
    assert other["status"] == "blocked" and other["rule"] == "P0" and metrics(w) == rows
    elsewhere = call(w, knowledge, "clear_cache", "SRV-003", "", request_id="INC-1:1")
    assert elsewhere["status"] == "blocked" and metrics(w) == rows


def test_a_replay_is_only_honoured_for_the_incident_that_made_the_request(world, knowledge) -> None:
    w = world("D05")
    call(w, knowledge, "clear_cache", "SRV-001", "", request_id="INC-1:1", incident="INC-1")
    rows = metrics(w)
    other = call(w, knowledge, "clear_cache", "SRV-001", "nonexistent", request_id="INC-1:1",
                 incident="OTHER-9")
    assert other["status"] == "blocked" and other["rule"] == "P0" and not other.get("replayed")
    assert "output" not in other and metrics(w) == rows


def test_requests_without_an_id_are_not_deduplicated(world, knowledge) -> None:
    w = world("D05")
    call(w, knowledge, "clear_cache", "SRV-001", "")
    after_one = metrics(w)
    call(w, knowledge, "clear_cache", "SRV-001", "")
    assert metrics(w) == after_one + 36


def test_a_blocked_request_is_not_remembered_as_executed(world, knowledge) -> None:
    w = world("T13")                                    # severe runaway: kill_process is blocked (P2)
    token = approval.issue("INC-1", "kill_process", "SRV-001", 900)
    first = call(w, knowledge, "kill_process", "SRV-001", "runaway-process", token, "INC-1:1")
    again = call(w, knowledge, "kill_process", "SRV-001", "runaway-process", token, "INC-1:1")
    assert first["status"] == again["status"] == "blocked" and not again.get("replayed")
