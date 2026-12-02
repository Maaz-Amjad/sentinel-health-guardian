"""Exact thresholds for P2: 84.9 is fine, 85.0 is critical (memory: 89.9 and 90.0), for the target and for
any database server. A changed >= would pass every scenario test, so the values are tested directly."""

import sqlite3
from contextlib import closing

import pytest

from src import approval
from src.policy import UsedTokens, decide

SECRET = "b" * 32


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, SECRET)


def kill(w, knowledge, server: str):
    tok = approval.issue("INC-B", "kill_process", server, 900)
    return decide("kill_process", server, "INC-B", "runaway-process", tok, w.config, w.db, knowledge,
                  UsedTokens(w.root / "ledger.db"))


def set_metric(w, server: str, column: str, value: float) -> None:
    with closing(sqlite3.connect(w.db)) as con:
        con.execute(f"UPDATE servers SET {column} = ? WHERE server_id = ?", (value, server))
        con.commit()


@pytest.mark.parametrize("column, value, critical", [
    ("cpu_usage_percent", 84.9, False), ("cpu_usage_percent", 85.0, True),
    ("memory_usage_percent", 89.9, False), ("memory_usage_percent", 90.0, True)])
@pytest.mark.parametrize("which", ["target", "database_server"])
def test_p2_threshold_is_inclusive_for_the_target_and_for_any_database_server(
        world, knowledge, column: str, value: float, critical: bool, which: str) -> None:
    w = world(None)
    for server in ("SRV-001", "SRV-002", "SRV-004", "SRV-005"):         # everything healthy first
        set_metric(w, server, "cpu_usage_percent", 40.0)
        set_metric(w, server, "memory_usage_percent", 40.0)
    target = "SRV-004"
    set_metric(w, target if which == "target" else "SRV-002", column, value)
    decision = kill(w, knowledge, target)
    assert (decision.rule == "P2") is critical, (column, value, which, decision)
    if critical:
        assert decision.status == "blocked"
