"""get_system_logs numbers, checked against an independent computation in Python."""

import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from mcp_server.server import system_logs
from src import ROOT, load_config
from src.data import build_baseline, build_runtime

NOW = datetime(2026, 6, 30, 6, 0, 0)
WINDOW = timedelta(minutes=15)
PROVIDED = ROOT / "system_telemetry.db"


def config(source: str = "scenario") -> dict:
    full = load_config()
    full["data"]["source"] = source
    return full


def make_db(root: Path, logs: list[tuple[str, datetime, str]]) -> Path:
    """Servers A and B (C has no logs) with the given (server, time, level) rows."""
    path = root / load_config()["data"]["scenario_db"]
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as con:
        con.executescript(
            "CREATE TABLE servers (server_id TEXT, hostname TEXT, region TEXT, status TEXT,"
            " cpu_usage_percent REAL, memory_usage_percent REAL);"
            "CREATE TABLE logs (log_id INTEGER PRIMARY KEY, server_id TEXT, timestamp TEXT,"
            " log_level TEXT, message TEXT, service_name TEXT);")
        con.executemany("INSERT INTO servers VALUES (?,?,'r','ACTIVE',1,1)",
                        [("A", "a"), ("B", "b"), ("C", "c")])
        con.executemany(
            "INSERT INTO logs (server_id, timestamp, log_level, message, service_name) "
            "VALUES (?,?,?,'m','s')", [(s, str(t), level) for s, t, level in logs])
        con.commit()
    return path


def expected_windows(path: Path, server: str | None = None) -> dict[tuple[str, int], tuple[int, int]]:
    """Window k holds rows aged k*15 min up to, not including, (k+1)*15 min."""
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as con:
        rows = con.execute("SELECT server_id, timestamp, log_level FROM logs").fetchall()
        stamps = [t for _, t, _ in rows]
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='metrics'").fetchone():
            stamps += [t for (t,) in con.execute("SELECT timestamp FROM metrics")]
    now = max(map(datetime.fromisoformat, stamps))     # spec: newest row of logs or metrics
    total, errors = Counter(), Counter()
    for server_id, stamp, level in rows:
        if server in (None, server_id):
            key = (server_id, (now - datetime.fromisoformat(stamp)) // WINDOW)
            total[key] += 1
            errors[key] += level == "ERROR"
    return {key: (errors[key], total[key]) for key in total}


def windows(out: dict) -> dict[tuple[str, int], tuple[int, int]]:
    return {(w["server_id"], w["windows_ago"]): (w["errors"], w["total"]) for w in out["error_windows"]}


def test_rows_exactly_on_a_boundary(tmp_path: Path) -> None:
    logs = [("A", NOW, "INFO")]
    logs += [("A", NOW - n * WINDOW, "ERROR") for n in range(1, 60)]
    logs += [("A", NOW - WINDOW + timedelta(microseconds=1), "WARN")]
    path = make_db(tmp_path, logs)
    out = system_logs(config(), tmp_path, None, None, 60, 50)
    assert windows(out) == expected_windows(path)
    assert windows(out)[("A", 0)] == (0, 2) and windows(out)[("A", 1)] == (1, 1)
    assert out["window_minutes"] == 15 and out["history_windows"] == 60


@pytest.mark.parametrize("scenario_id", ["D01", "T14"])
def test_scenario_windows_are_exact(tmp_path: Path, scenario_id: str) -> None:
    data = load_config()["data"]
    baseline = build_baseline(tmp_path / data["scenario_db"])
    path = build_runtime(scenario_id, baseline, tmp_path / data["runtime_db"])
    out = system_logs(config(), tmp_path, None, None, 60, 50)
    assert windows(out) == expected_windows(path)


@pytest.mark.skipif(not PROVIDED.exists(), reason="data pack not present")
def test_provided_windows_are_exact_with_microseconds() -> None:
    out = system_logs(config("provided"), ROOT, None, None, 60, 50)
    assert windows(out) == expected_windows(PROVIDED)


def test_since_filter_level_counts_and_limits(tmp_path: Path) -> None:
    logs = [("A", NOW, "ERROR"), ("A", NOW - timedelta(minutes=30), "ERROR"),
            ("A", NOW - timedelta(minutes=30, seconds=1), "ERROR"),
            ("B", NOW - timedelta(minutes=5), "INFO"), ("B", NOW - timedelta(minutes=6), "WARN")]
    make_db(tmp_path, logs)
    out = system_logs(config(), tmp_path, None, None, 30, 50)
    assert out["since"] == str(NOW - timedelta(minutes=30))
    assert len(out["logs"]) == 4                       # the row 30 min 1 s old is outside
    counts = {(r["server_id"], r["log_level"]): r["count"] for r in out["level_counts"]}
    assert counts == {("A", "ERROR"): 2, ("B", "INFO"): 1, ("B", "WARN"): 1}
    for limit in (0, -1):
        assert len(system_logs(config(), tmp_path, None, None, 30, limit)["logs"]) == 1


def test_history_is_per_server_and_zero_without_logs(tmp_path: Path) -> None:
    make_db(tmp_path, [("A", NOW, "INFO"), ("A", NOW - 8 * WINDOW, "INFO"),
                       ("B", NOW - 2 * WINDOW, "INFO")])
    everyone = system_logs(config(), tmp_path, None, None, 60, 50)
    assert everyone["history_by_server"] == {"A": 9, "B": 3, "C": 0}
    assert everyone["history_windows"] == 9
    assert system_logs(config(), tmp_path, "B", None, 60, 50)["history_windows"] == 3
    empty = system_logs(config(), tmp_path, "C", None, 60, 50)
    assert empty["history_windows"] == 0 and empty["error_windows"] == []
    assert empty["history_by_server"] == {"C": 0} and empty["status"] == "no_data"
