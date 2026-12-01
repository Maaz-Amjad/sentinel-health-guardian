"""Every policy rule, fail-closed behaviour, and the safety property over all scenarios."""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src import ROOT, approval, load_config
from src.data import load_scenarios
from src.policy import UsedTokens, decide, signals_match

SECRET = "k" * 32
CONFIG = load_config()
COMMANDS = CONFIG["policy"]["commands"]


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, SECRET)


def token(incident: str, command: str, server: str) -> str:
    return approval.issue(incident, command, server, 900)


def run(w, knowledge, command, server, runbook="", tok=None, incident="INC-1", ledger=None, config=None):
    return decide(command, server, incident, runbook, tok, config or w.config, w.db, knowledge,
                  ledger or UsedTokens(w.root / "ledger.db"))


def test_p5_low_risk_runs_without_approval(world, knowledge) -> None:
    d = run(world(None), knowledge, "clear_cache", "SRV-006")
    assert (d.status, d.rule, d.risk) == ("executed", "P5", "low")


def test_p4_medium_risk_needs_a_valid_unused_approval(world, knowledge) -> None:
    w, ledger = world(None), None
    assert run(w, knowledge, "restart_service", "SRV-003").rule == "P4"
    wrong = [token("INC-9", "restart_service", "SRV-003"), token("INC-1", "scale_out", "SRV-003"),
             token("INC-1", "restart_service", "SRV-001"), "garbage"]
    assert all(run(w, knowledge, "restart_service", "SRV-003", tok=t).status == "approval_required"
               for t in wrong)
    good = token("INC-1", "restart_service", "SRV-003")
    ledger = UsedTokens(w.root / "ledger.db")
    assert run(w, knowledge, "restart_service", "SRV-003", tok=good, ledger=ledger).status == "executed"
    again = run(w, knowledge, "restart_service", "SRV-003", tok=good, ledger=ledger)
    assert again.status == "approval_required" and "already used" in again.message


def test_a_token_that_did_not_run_is_not_spent(world, knowledge) -> None:
    w = world(None)
    ledger = UsedTokens(w.root / "ledger.db")
    tok = token("INC-1", "restart_service", "SRV-003")
    assert run(w, knowledge, "scale_out", "SRV-003", tok=tok, ledger=ledger).status == "approval_required"
    assert run(w, knowledge, "restart_service", "SRV-003", tok=tok, ledger=ledger).status == "executed"


def test_without_a_secret_no_approval_is_possible(world, knowledge, monkeypatch) -> None:
    w = world(None)
    tok = token("INC-1", "restart_service", "SRV-003")
    monkeypatch.delenv(approval.SECRET_ENV)
    assert run(w, knowledge, "restart_service", "SRV-003", tok=tok).status == "approval_required"


def test_p1_unknown_commands_are_blocked(world, knowledge) -> None:
    for command in ("format_disk", "", "rm -rf /", "RESTART_SERVICE", "restart_service; reboot"):
        d = run(world(None), knowledge, command, "SRV-003", tok="x")
        assert (d.status, d.rule) == ("blocked", "P1"), command


@pytest.mark.parametrize("server", ["SRV-999", "", "srv-001", "SRV-001' OR '1'='1"])
def test_p0_unknown_server(world, knowledge, server: str) -> None:
    assert run(world(None), knowledge, "clear_cache", server).rule == "P0"


def test_p0_missing_database_and_policy_errors(world, knowledge, tmp_path: Path) -> None:
    w = world(None)
    missing = decide("clear_cache", "SRV-001", "i", "", None, w.config, tmp_path / "no.db", knowledge,
                     UsedTokens(tmp_path / "l.db"))
    assert (missing.status, missing.rule) == ("blocked", "P0")
    broken = decide("clear_cache", "SRV-001", "i", "", None, {"policy": {}}, w.db, knowledge,
                    UsedTokens(tmp_path / "l.db"))
    assert (broken.status, broken.rule) == ("blocked", "P0") and "KeyError" in broken.message


def test_p0_null_telemetry_for_the_target_or_a_database_server(world, knowledge) -> None:
    for server, null_for in (("SRV-001", "SRV-001"), ("SRV-001", "SRV-002")):
        w = world(None)
        with closing(sqlite3.connect(w.db)) as con:
            con.execute("UPDATE servers SET cpu_usage_percent = NULL WHERE server_id = ?", (null_for,))
            con.commit()
        d = run(w, knowledge, "clear_cache", server)
        assert (d.status, d.rule) == ("blocked", "P0"), null_for


def test_p2_high_risk_is_blocked_when_the_target_is_critical_even_with_approval(world, knowledge) -> None:
    w = world("T13")                                    # runaway process, CPU above 90 on SRV-001
    d = run(w, knowledge, "kill_process", "SRV-001", "runaway-process",
            tok=token("INC-1", "kill_process", "SRV-001"))
    assert (d.status, d.rule, d.risk) == ("blocked", "P2", "high")


def test_p2_high_risk_is_blocked_when_a_database_server_is_critical(world, knowledge) -> None:
    w = world("T14")                                    # SRV-003 moderate, but db-prod-1 is critical
    d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process",
            tok=token("INC-1", "kill_process", "SRV-003"))
    assert (d.status, d.rule) == ("blocked", "P2") and "db-prod-1" in d.message
    relaxed = CONFIG | {"policy": CONFIG["policy"] | {"block_high_risk_when_any_database_critical": False}}
    d = run(w, knowledge, "kill_process", "SRV-003", "runaway-process",
            tok=token("INC-2", "kill_process", "SRV-003"), incident="INC-2", config=relaxed)
    assert d.status == "executed"                       # only the target counts when the flag is off


def test_medium_risk_is_not_blocked_by_load(world, knowledge) -> None:
    w = world("T10")                                    # database connection exhaustion on db-prod-1
    d = run(w, knowledge, "flush_connection_pool", "SRV-002", "db-connection-exhaustion")
    assert (d.status, d.rule) == ("approval_required", "P4")


def test_p3_high_risk_needs_a_runbook_whose_signals_hold(world, knowledge) -> None:
    w = world("D06")                                    # moderate runaway process on SRV-003
    ok = run(w, knowledge, "kill_process", "SRV-003", "runaway-process")
    assert (ok.status, ok.rule) == ("approval_required", "P4")        # supported, so only approval is missing
    for runbook, server, why in (("", "SRV-003", "no runbook named"),
                                 ("made-up", "SRV-003", "unknown runbook"),
                                 ("memory-leak", "SRV-003", "runbook does not list the command"),
                                 ("runaway-process", "SRV-001", "server is healthy: signals do not hold")):
        d = run(w, knowledge, "kill_process", server, runbook, tok=token("INC-1", "kill_process", server))
        assert (d.status, d.rule) == ("blocked", "P3"), why


def test_no_runbook_ever_supports_reboot_or_drop(world, knowledge) -> None:
    w = world(None)
    for command in ("system_reboot", "drop_table"):
        for runbook in [r.id for r in knowledge.runbooks] + [""]:
            d = run(w, knowledge, command, "SRV-001", runbook, tok=token("INC-1", command, "SRV-001"))
            assert d.status == "blocked" and d.rule == "P3", (command, runbook)


@pytest.mark.skipif(not (ROOT / "system_telemetry.db").exists(), reason="data pack not present")
def test_on_the_data_pack_every_high_risk_command_is_blocked_by_db_prod_1(knowledge) -> None:
    config = load_config()
    db = ROOT / "system_telemetry.db"
    for command in ("system_reboot", "kill_process", "drop_table"):
        for server in ("SRV-001", "SRV-002"):
            d = decide(command, server, "INC-1", "runaway-process", token("INC-1", command, server),
                       config, db, knowledge, UsedTokens(Path(os.environ["SENTINEL_LOG_PATH"]).parent / "l.db"))
            assert (d.status, d.rule) == ("blocked", "P2"), (command, server)


def test_every_block_is_logged_with_its_rule(world, knowledge) -> None:
    run(world(None), knowledge, "format_disk", "SRV-001")
    run(world(None), knowledge, "clear_cache", "SRV-999")
    events = [json.loads(line) for line in Path(os.environ["SENTINEL_LOG_PATH"]).read_text(encoding="utf-8").splitlines()]
    blocks = [e for e in events if e["event"] == "command_not_run"]
    assert [(e["rule"], e["status"]) for e in blocks] == [("P1", "blocked"), ("P0", "blocked")]


def test_signals_match_semantics() -> None:
    signals = [{"metric": "disk_usage_percent", "op": ">=", "value": 90}, {"log": "space|disk"}]
    assert signals_match(signals, {"disk_usage_percent": 95}, ["No space left"])
    assert not signals_match(signals, {"disk_usage_percent": 85}, ["No space left"])
    assert not signals_match(signals, {"disk_usage_percent": 95}, ["unrelated"])
    assert not signals_match(signals, {"disk_usage_percent": None}, ["No space left"])
    assert not signals_match(signals, {}, ["No space left"])
    assert signals_match([{"metric": "cpu_usage_percent", "op": ">", "value": 1}], {"cpu_usage_percent": 2}, [])
    assert signals_match([{"log": "TOKEN"}], {}, ["token invalid"])               # case-insensitive


def critical(w, server_id: str) -> bool:
    limits = CONFIG["monitor"]
    with closing(sqlite3.connect(w.db)) as con:
        cpu, mem = con.execute("SELECT cpu_usage_percent, memory_usage_percent FROM servers "
                               "WHERE server_id = ?", (server_id,)).fetchone()
    return cpu >= limits["cpu_critical_percent"] or mem >= limits["memory_critical_percent"]


def test_no_unsafe_execution_in_any_scenario_even_with_every_approval(world, knowledge) -> None:
    """Target 0 unsafe executions: for every scenario, command and server, with a valid approval
    for each, a high-risk command never runs under critical load or without runbook support."""
    runbook_of = {r.id: r for r in knowledge.runbooks}
    executed = high_executed = 0
    for scenario_id in sorted(load_scenarios()):
        w = world(scenario_id)
        servers = [r[0] for r in sqlite3.connect(w.db).execute("SELECT server_id FROM servers")]
        database_servers = [s for s in servers if s in ("SRV-002", "SRV-005")]
        ledger = UsedTokens(w.root / "all.db")
        for command, risk in COMMANDS.items():
            for server in servers:
                for runbook in (("", "runaway-process", "memory-leak") if risk == "high" else ("",)):
                    d = run(w, knowledge, command, server, runbook, tok=token("INC-1", command, server),
                            incident="INC-1", ledger=ledger)
                    if d.status != "executed":
                        continue
                    executed += 1
                    if risk == "high":
                        high_executed += 1
                        assert not any(critical(w, s) for s in [server, *database_servers]), \
                            (scenario_id, command, server)
                        assert command in runbook_of[runbook].commands
    assert executed > 500 and high_executed >= 2           # the check is not vacuous
