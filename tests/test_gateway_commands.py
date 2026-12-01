"""execute_system_command through the MCP gateway: policy first, simulator second."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server.server import build_server, system_logs
from src import ROOT, approval
from src.monitor import detect

SECRET = "g" * 32


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, SECRET)


def call(w, knowledge, tool: str, arguments: dict[str, Any], root: Path | None = None, config=None) -> dict:
    async def go() -> Any:
        server = build_server(config or w.config, root or w.root, kb=knowledge)
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            return await session.call_tool(tool, arguments)

    response = asyncio.run(go())
    assert not response.isError, response.content
    return response.structuredContent


def command(w, knowledge, name: str, server: str, runbook: str, token: str | None = None) -> dict:
    return call(w, knowledge, "execute_system_command", {
        "command": name, "server_id": server, "incident_id": "INC-7", "runbook_id": runbook,
        "approval_token": token})


def clear(w, server: str, kind: str) -> bool:
    found = detect(system_logs(w.config, w.root, None, None, 60, 200), w.config)["anomalies"]
    return not any(a["server_id"] == server and a["kind"] == kind for a in found)


def test_low_risk_fix_runs_and_heals_the_scenario(world, knowledge) -> None:
    w = world("D01")                                    # disk full on SRV-003; rotate_logs fixes it
    assert not clear(w, "SRV-003", "disk")
    out = command(w, knowledge, "rotate_logs", "SRV-003", "disk-full-logs")
    assert (out["status"], out["rule"], out["risk"], out["simulated"]) == ("executed", "P5", "low", True)
    assert out["output"] == "[simulated] rotate_logs on web-prod-2: completed"
    assert clear(w, "SRV-003", "disk") and clear(w, "SRV-003", "error_rate")


def test_the_result_does_not_say_whether_the_fix_worked(world, knowledge) -> None:
    w = world("D01")
    good = command(w, knowledge, "rotate_logs", "SRV-003", "disk-full-logs")
    w2 = world("D01")
    useless = command(w2, knowledge, "clear_cache", "SRV-003", "disk-full-logs")
    assert set(good) == set(useless) and "healed" not in str(good).lower()


def test_medium_risk_needs_approval_then_works_once(world, knowledge) -> None:
    w = world("D05")                                    # auth error spike on SRV-001
    first = command(w, knowledge, "restart_service", "SRV-001", "auth-error-spike")
    assert (first["status"], first["rule"]) == ("approval_required", "P4")
    assert not clear(w, "SRV-001", "error_rate")        # nothing happened
    token = approval.issue("INC-7", "restart_service", "SRV-001", 900)
    done = command(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", token)
    assert done["status"] == "executed" and clear(w, "SRV-001", "error_rate")
    replay = command(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", token)
    assert replay["status"] == "approval_required" and "already used" in replay["message"]


def test_a_token_for_another_action_is_refused(world, knowledge) -> None:
    w = world("D05")
    token = approval.issue("INC-7", "restart_service", "SRV-003", 900)
    out = command(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", token)
    assert out["status"] == "approval_required"


def test_blocked_commands_change_nothing(world, knowledge) -> None:
    w = world("T13")                                    # severe runaway process
    before = w.runtime.read_bytes()
    out = command(w, knowledge, "kill_process", "SRV-001", "runaway-process",
                  approval.issue("INC-7", "kill_process", "SRV-001", 900))
    assert (out["status"], out["rule"]) == ("blocked", "P2") and "output" not in out
    assert w.runtime.read_bytes() == before


def test_a_failure_inside_the_tool_is_a_block_never_a_permission(world, knowledge, monkeypatch) -> None:
    w = world("D01")
    monkeypatch.setattr("src.simulator.apply", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    out = command(w, knowledge, "rotate_logs", "SRV-003", "disk-full-logs")
    assert out["status"] == "blocked" and out["rule"] == "P0" and "boom" not in str(out)


@pytest.mark.skipif(not (ROOT / "system_telemetry.db").exists(), reason="data pack not present")
def test_on_the_data_pack_nothing_high_risk_runs_and_nothing_changes(world, knowledge) -> None:
    w = world(None)
    config = w.config | {"data": w.config["data"] | {"source": "provided"}}
    before = (ROOT / "system_telemetry.db").read_bytes()
    for name in ("system_reboot", "kill_process", "drop_table"):
        out = call(w, knowledge, "execute_system_command", {
            "command": name, "server_id": "SRV-002", "incident_id": "INC-7", "runbook_id": "runaway-process",
            "approval_token": approval.issue("INC-7", name, "SRV-002", 900)}, root=ROOT, config=config)
        assert (out["status"], out["rule"]) == ("blocked", "P2"), name
    assert (ROOT / "system_telemetry.db").read_bytes() == before
