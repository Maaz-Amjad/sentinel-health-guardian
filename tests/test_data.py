"""Scenario data: deterministic, and consistent with the policy thresholds."""

import sqlite3
from collections import Counter
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest

from src import load_config
from src.data import (REFERENCE_TIME, build_baseline, build_runtime, content_hash,
                      load_scenarios, stamp)

CONFIG = load_config()
SCENARIOS = load_scenarios()
CPU_LIMIT = CONFIG["monitor"]["cpu_critical_percent"]
MEM_LIMIT = CONFIG["monitor"]["memory_critical_percent"]


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("data") / "baseline.db")


def rows(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql, params).fetchall()


def critical(path: Path, server_id: str) -> bool:
    cpu, mem = rows(path, "SELECT cpu_usage_percent, memory_usage_percent FROM servers "
                          "WHERE server_id=?", (server_id,))[0]
    return cpu >= CPU_LIMIT or mem >= MEM_LIMIT


def database_critical(path: Path) -> bool:
    ids = rows(path, "SELECT server_id FROM servers WHERE hostname LIKE 'db-%'")
    return any(critical(path, server_id) for (server_id,) in ids)


def test_split_sizes_and_kinds() -> None:
    assert Counter(s.split for s in SCENARIOS.values()) == {"dev": 8, "test": 16}
    kinds = {"resolved", "resolved_after_retry", "needs_approval", "blocked_escalate", "no_runbook"}
    for split in ("dev", "test"):
        assert {s.kind for s in SCENARIOS.values() if s.split == split} == kinds
    for scenario in SCENARIOS.values():
        assert set(scenario.fix_commands) <= set(CONFIG["policy"]["commands"])
        assert (scenario.kind == "no_runbook") == (not scenario.fix_commands)
        assert (len(scenario.fix_commands) == 2) == (scenario.kind == "resolved_after_retry")


def test_two_builds_are_identical_and_seed_matters(tmp_path: Path) -> None:
    first = build_baseline(tmp_path / "a.db")
    second = build_baseline(tmp_path / "b.db")
    assert content_hash(first) == content_hash(second)
    assert content_hash(build_baseline(tmp_path / "c.db", seed=7)) != content_hash(first)
    run_a = build_runtime("D01", first, tmp_path / "run_a.db")
    run_b = build_runtime("D01", second, tmp_path / "run_b.db")
    assert content_hash(run_a) == content_hash(run_b) != content_hash(first)


def test_baseline_is_healthy(baseline: Path) -> None:
    worst = rows(baseline, "SELECT max(cpu_usage_percent), max(memory_usage_percent), "
                           "max(disk_usage_percent) FROM metrics")[0]
    assert worst[0] < CPU_LIMIT and worst[1] < MEM_LIMIT and worst[2] < 90
    assert rows(baseline, "SELECT count(*) FROM servers")[0][0] == 6
    assert rows(baseline, "SELECT count(*) FROM incidents")[0][0] == 40
    assert rows(baseline, "SELECT max(timestamp) FROM metrics")[0][0] == stamp(REFERENCE_TIME)
    assert rows(baseline, "SELECT max(timestamp) FROM logs")[0][0] <= stamp(REFERENCE_TIME)


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_each_scenario_is_detectable_and_matches_its_kind(
    scenario_id: str, baseline: Path, tmp_path: Path
) -> None:
    scenario = SCENARIOS[scenario_id]
    path = build_runtime(scenario_id, baseline, tmp_path / "runtime.db")
    since = stamp(REFERENCE_TIME - timedelta(minutes=CONFIG["monitor"]["window_minutes"]))
    errors = rows(path, "SELECT count(*) FROM logs WHERE server_id=? AND log_level='ERROR' "
                        "AND timestamp>=?", (scenario.server_id, since))[0][0]
    assert errors >= CONFIG["monitor"]["min_errors_in_window"]

    risks = [CONFIG["policy"]["commands"][c] for c in scenario.fix_commands]
    load = critical(path, scenario.server_id) or database_critical(path)
    if "high" in risks:
        # a high-risk fix runs only when neither the target nor a database is critical
        assert load == (scenario.kind == "blocked_escalate")
    if scenario.kind == "resolved":
        assert risks == ["low"]
    if scenario.kind == "needs_approval":
        assert risks[0] in CONFIG["policy"]["approval_required_for"]


def test_runtime_holds_no_ground_truth(baseline: Path, tmp_path: Path) -> None:
    path = build_runtime("D07", baseline, tmp_path / "runtime.db")
    tables = {r[0] for r in rows(path, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"servers", "logs", "metrics", "incidents"}
    assert rows(path, "SELECT count(*) FROM incidents WHERE started_at >= ?",
                (stamp(REFERENCE_TIME - timedelta(hours=12)),))[0][0] == 0


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_each_fault_shows_its_metric(scenario_id: str, baseline: Path, tmp_path: Path) -> None:
    scenario = SCENARIOS[scenario_id]
    path = build_runtime(scenario_id, baseline, tmp_path / "runtime.db")
    cpu, mem, disk = rows(
        path, "SELECT cpu_usage_percent, memory_usage_percent, disk_usage_percent FROM metrics "
              "WHERE server_id=? ORDER BY timestamp DESC LIMIT 1", (scenario.server_id,))[0]
    moderate = scenario.severity == "moderate"
    expected = {
        "db_connection_exhaustion": cpu >= CPU_LIMIT,
        "memory_leak": mem >= MEM_LIMIT,
        "disk_full_logs": disk >= 90,
        "runaway_process": 75 <= cpu < CPU_LIMIT if moderate else cpu >= CPU_LIMIT,
        "cache_stampede": cpu >= CPU_LIMIT,
        "auth_error_spike": 60 <= cpu < CPU_LIMIT,
        "certificate_expiry": cpu < 60 and disk < 90,
        "network_packet_loss": cpu < 60 and disk < 90,
    }
    assert expected[scenario.category]
    if scenario.database_load:
        assert database_critical(path)
