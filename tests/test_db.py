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


@pytest.mark.parametrize("sql", [
    "SELECT length(randomblob(5000000))",
    "SELECT length(hex(zeroblob(5000000)))",
])
def test_huge_values_are_refused(database: Path, sql: str) -> None:
    with pytest.raises(QueryError, match="too big"):
        run_select(database, sql)


def test_result_that_arrives_after_the_deadline_is_refused(database: Path) -> None:
    with pytest.raises(QueryError, match="exceeded"):
        run_select(database, "SELECT 1", timeout_seconds=-1)


@pytest.mark.parametrize("sql", ["SELECT '\ud800'", "SELECT 1\x00; DROP TABLE servers"])
def test_malformed_text_is_a_query_error(database: Path, sql: str) -> None:
    with pytest.raises(QueryError):
        run_select(database, sql)


@pytest.mark.parametrize("sql", [
    "PRAGMA table_info(servers)",
    "SELECT * FROM pragma_table_info('servers')",
])
def test_authorizer_layer_itself_refuses(database: Path, sql: str) -> None:
    """mode=ro would allow these; only the authorizer stops them."""
    with pytest.raises(QueryError):
        run_select(database, sql)


def test_restricted_queries_see_only_allowed_tables_and_functions(database: Path) -> None:
    allowed = frozenset({"servers"})
    assert run_select(database, "SELECT count(*) FROM servers", allowed_tables=allowed).rows == [(6,)]
    for sql in ("SELECT * FROM logs", "SELECT * FROM sqlite_master", "SELECT randomblob(8) FROM servers"):
        with pytest.raises(QueryError):
            run_select(database, sql, allowed_tables=allowed)


def test_reference_time_is_the_newest_row_of_logs_or_metrics(database: Path) -> None:
    assert reference_time(database) == "2026-06-30 06:00:00"
