"""The connector can read and can never write."""

from pathlib import Path

import pytest

from src import ROOT, load_config
from src.data import build_baseline, content_hash
from src.db import (QueryError, active_db, get_schema, reference_time, run_select)

PROVIDED = ROOT / "system_telemetry.db"


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("db") / "baseline.db")


def test_select_and_row_limit(database: Path) -> None:
    result = run_select(database, "SELECT server_id, hostname FROM servers ORDER BY server_id")
    assert result.columns == ["server_id", "hostname"]
    assert result.rows[0] == ("SRV-001", "web-prod-1") and not result.truncated
    limited = run_select(database, "SELECT log_id FROM logs", max_rows=5)
    assert len(limited.rows) == 5 and limited.truncated
    assert run_select(database, "SELECT * FROM servers WHERE server_id = ?", ("nope",)).rows == []


@pytest.mark.parametrize("sql", [
    "DELETE FROM logs",
    "UPDATE servers SET status='DOWN'",
    "INSERT INTO servers VALUES ('x','x','x','x',1,1)",
    "DROP TABLE servers",
    "CREATE TABLE t (a)",
    "ALTER TABLE servers ADD COLUMN x",
    "ATTACH DATABASE ':memory:' AS other",
    "PRAGMA journal_mode=WAL",
    "BEGIN",
    "SELECT 1; DROP TABLE servers",
    "SELECT load_extension('x')",
    "",
])
def test_writes_and_extras_raise(database: Path, sql: str) -> None:
    before = content_hash(database)
    with pytest.raises(QueryError):
        run_select(database, sql)
    assert content_hash(database) == before


def test_long_query_is_stopped(database: Path) -> None:
    endless = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) "
               "SELECT count(*) FROM n")
    with pytest.raises(QueryError, match="exceeded"):
        run_select(database, endless, timeout_seconds=0.2)


def test_missing_database_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError):
        run_select(missing, "SELECT 1")
    assert not missing.exists()


def test_schema_is_read_live(database: Path) -> None:
    schema = get_schema(database)
    assert set(schema) == {"servers", "logs", "metrics", "incidents"}
    assert ("cpu_usage_percent", "REAL") in schema["servers"]


def test_active_db(tmp_path: Path) -> None:
    config = load_config()
    assert active_db(config, tmp_path) == tmp_path / "system_telemetry.db"
    config["data"]["source"] = "scenario"
    assert active_db(config, tmp_path) == tmp_path / config["data"]["scenario_db"]
    (tmp_path / "artifacts").mkdir()
    (tmp_path / config["data"]["runtime_db"]).touch()
    assert active_db(config, tmp_path) == tmp_path / config["data"]["runtime_db"]
    config["data"]["source"] = "other"
    with pytest.raises(ValueError):
        active_db(config, tmp_path)


@pytest.mark.skipif(not PROVIDED.exists(), reason="data pack not present")
def test_provided_data_pack_reads_without_change() -> None:
    before = PROVIDED.read_bytes()
    assert set(get_schema(PROVIDED)) == {"servers", "logs"}
    assert reference_time(PROVIDED).startswith("2026-06-30 05:38")
    with pytest.raises(QueryError):
        run_select(PROVIDED, "DELETE FROM logs")
    assert PROVIDED.read_bytes() == before
    assert not list(ROOT.glob("system_telemetry.db-*"))
