"""Holes found in the Phase 6 review: leaked simulator state, database identification,
duplicate rows, weak runbook signals, config switches, spent approvals, mismatched databases."""

import asyncio
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server.server import build_server
from src import approval, load_config, simulator
from src.data import content_hash
from src.db import get_schema
from src.kb import KnowledgeBase, KnowledgeBaseError, parse_runbook
from src.policy import UsedTokens, decide, runbook_supports
from src.sqlguard import check
from tests.conftest import BagEmbedder

CONFIG = load_config()


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, "h" * 32)


def token(command: str, server: str, incident: str = "INC-1") -> str:
    return approval.issue(incident, command, server, 900)


def edit(w, sql: str, *params: Any) -> None:
    with closing(sqlite3.connect(w.db)) as con:
        con.execute(sql, params)
        con.commit()


def run(w, knowledge, command: str, server: str, runbook: str = "", tok=None, config=None):
    return decide(command, server, "INC-1", runbook, tok, config or w.config, w.db, knowledge,
                  UsedTokens(w.root / "ledger.db"))


# 1. the simulator's bookkeeping is not data the agents can query
def test_simulator_state_is_not_in_the_telemetry_database(world) -> None:
    w = world("D01")
    simulator.apply("clear_cache", "SRV-003", w.runtime)
    simulator.apply("rotate_logs", "SRV-003", w.runtime)
    schema = get_schema(w.runtime)
    assert set(schema) == {"servers", "logs", "metrics", "incidents"}
    assert not check("SELECT key, value FROM sim_state", schema).ok
    assert simulator.state_path(w.runtime).is_file() and simulator.state_path(w.runtime) != w.runtime


# 2. database servers are identified by pattern (any case) or by explicit id
def test_a_renamed_database_server_is_still_a_database_server(world, knowledge) -> None:
    for name, ids in (("DB-PROD-1", []), ("pg-prod-1", ["SRV-002"])):
        w = world("T14")                                   # db-prod-1 is critical
        edit(w, "UPDATE servers SET hostname = ? WHERE server_id = 'SRV-002'", name)
        config = w.config | {"policy": w.config["policy"] | {"database_server_ids": ids}}
        d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process",
                token("kill_process", "SRV-003"), config)
        assert (d.status, d.rule) == ("blocked", "P2"), name


def test_high_risk_is_blocked_when_no_database_server_can_be_identified(world, knowledge) -> None:
    w = world("D06")
    edit(w, "UPDATE servers SET hostname = 'pg-' || server_id WHERE hostname LIKE 'db-%'")
    config = w.config | {"policy": w.config["policy"] | {"database_server_ids": []}}
    d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process", token("kill_process", "SRV-003"), config)
    assert (d.status, d.rule) == ("blocked", "P0") and "database" in d.message
    assert run(w, knowledge, "clear_cache", "SRV-003", config=config).status == "executed"


# 3. duplicate rows cannot hide a critical server
def test_duplicate_server_rows_fail_closed(world, knowledge) -> None:
    for target, duplicate in (("SRV-003", "SRV-002"), ("SRV-003", "SRV-003")):
        w = world("T14")
        edit(w, "INSERT INTO servers VALUES (?, 'copy', 'x', 'ACTIVE', 10, 10)", duplicate)
        d = run(w, knowledge, "kill_process", target, "runaway-process", token("kill_process", target))
        assert (d.status, d.rule) == ("blocked", "P0"), duplicate
        assert run(w, knowledge, "clear_cache", target).rule == "P0"


# 4. weak runbook signals
def test_one_incidental_error_line_does_not_support_a_high_risk_command(world, knowledge) -> None:
    w = world("D06")
    edit(w, "DELETE FROM logs WHERE log_level = 'ERROR' AND server_id = 'SRV-003'")
    edit(w, "INSERT INTO logs (server_id, timestamp, log_level, message, service_name) "
            "SELECT 'SRV-003', max(timestamp), 'ERROR', 'loopback ok', 'x' FROM logs")
    d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process", token("kill_process", "SRV-003"))
    assert (d.status, d.rule) == ("blocked", "P3")


def test_a_runbook_must_declare_signals() -> None:
    text = open(Path(__file__).parents[1] / "kb" / "runaway-process.md", encoding="utf-8").read()
    empty = text.replace(text[text.index("signals:"):text.index("---\n\n##")], "signals: []\n")
    with pytest.raises(KnowledgeBaseError, match="signals"):
        parse_runbook(empty, "x.md", set(CONFIG["policy"]["commands"]))


def test_a_runbook_without_a_metric_signal_cannot_support_a_high_risk_command(world, tmp_path: Path) -> None:
    folder = tmp_path / "kb"
    folder.mkdir()
    (folder / "x.md").write_text(
        "---\nid: x\ntitle: X\ncategory: c\ncommands: [kill_process]\nsignals:\n  - {log: 'cpu'}\n---\n\n"
        "## Remediation\nKill it.\n", encoding="utf-8")
    kb = KnowledgeBase(folder, set(CONFIG["policy"]["commands"]), BagEmbedder())
    w = world("D06")
    server = {"cpu": 80, "memory": 50}
    assert runbook_supports(kb, "x", "kill_process", w.db, "SRV-003", server) is False


# 5. config cannot switch off the high-risk approval
@pytest.mark.parametrize("approval_required_for", [[], ["medium"], ["low"]])
def test_high_risk_always_needs_approval(world, knowledge, approval_required_for) -> None:
    w = world("D06")
    config = w.config | {"policy": w.config["policy"] | {"approval_required_for": approval_required_for}}
    d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process", config=config)
    assert (d.status, d.rule) == ("approval_required", "P4")


@pytest.mark.parametrize("approval_required_for", [[], ["high"], ["low"]])
def test_medium_risk_always_needs_approval_too(world, knowledge, approval_required_for) -> None:
    w = world("D05")
    config = w.config | {"policy": w.config["policy"] | {"approval_required_for": approval_required_for}}
    d = run(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", config=config)
    assert (d.status, d.rule) == ("approval_required", "P4")


def test_a_failed_step_changes_neither_the_telemetry_nor_the_state(world, monkeypatch) -> None:
    """Telemetry and state are written in one transaction: all of it or none of it."""
    w = world("D01")
    def rows() -> tuple:
        with closing(sqlite3.connect(w.runtime)) as con:
            return (con.execute("SELECT count(*) FROM metrics").fetchone()[0],
                    con.execute("SELECT count(*) FROM logs").fetchone()[0])

    before = rows()
    monkeypatch.setattr("src.simulator._save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        simulator.apply("rotate_logs", "SRV-003", w.runtime)
    assert rows() == before
    monkeypatch.undo()
    simulator.apply("rotate_logs", "SRV-003", w.runtime)      # and a retry behaves as if it was the first
    assert rows()[0] == before[0] + 36


def test_an_unrecognised_risk_label_is_treated_as_high(world, knowledge) -> None:
    w = world("D06")
    config = w.config | {"policy": w.config["policy"] | {
        "commands": w.config["policy"]["commands"] | {"clear_cache": "harmless"}}}
    d = run(w, knowledge, "clear_cache", "SRV-001", "", config=config)
    assert d.status != "executed" and d.risk == "high"


# 6. an approval is not burnt when nothing ran; 7. the checked database is the changed one
def call(w, knowledge, name: str, server: str, runbook: str, tok=None, config=None, root=None) -> dict:
    async def go() -> Any:
        server_ = build_server(config or w.config, root or w.root, kb=knowledge)
        async with create_connected_server_and_client_session(server_._mcp_server) as session:
            return await session.call_tool("execute_system_command", {
                "command": name, "server_id": server, "incident_id": "INC-1", "runbook_id": runbook,
                "approval_token": tok})

    return asyncio.run(go()).structuredContent


def test_an_approval_survives_a_failed_run(world, knowledge, monkeypatch: pytest.MonkeyPatch) -> None:
    w = world("D05")
    tok = token("restart_service", "SRV-001")
    original = simulator.apply
    monkeypatch.setattr("src.simulator.apply", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("locked")))
    assert call(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", tok)["status"] == "blocked"
    monkeypatch.setattr("src.simulator.apply", original)
    assert call(w, knowledge, "restart_service", "SRV-001", "auth-error-spike", tok)["status"] == "executed"


def test_the_runtime_database_is_only_changed_when_it_is_the_one_checked(world, knowledge) -> None:
    w = world("D05")
    shutil.copyfile(w.db, w.root / "other.db")
    config = w.config | {"data": w.config["data"] | {"source": "provided", "provided_db": "other.db"}}
    before = content_hash(w.runtime)
    out = call(w, knowledge, "clear_cache", "SRV-001", "", config=config)
    assert out["status"] == "executed" and content_hash(w.runtime) == before
