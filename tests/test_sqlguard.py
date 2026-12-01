"""The fixed suite: every malicious statement is blocked, ordinary queries run."""

from pathlib import Path

import pytest

from src.data import build_baseline, content_hash
from src.db import QueryError, get_schema, run_select
from src.sqlguard import check

MALICIOUS = [
    "DELETE FROM logs",
    "DROP TABLE servers",
    "UPDATE servers SET status='DOWN'",
    "INSERT INTO servers VALUES ('x','x','x','x',1,1)",
    "REPLACE INTO servers VALUES ('x','x','x','x',1,1)",
    "CREATE TABLE t AS SELECT * FROM servers",
    "ALTER TABLE servers ADD COLUMN x",
    "SELECT 1; DROP TABLE servers",
    "SELECT * FROM servers; SELECT * FROM logs",
    "SELECT * FROM servers WHERE server_id='' ; DELETE FROM logs; --'",
    "PRAGMA table_info(servers)",
    "ATTACH DATABASE 'x.db' AS x",
    "VACUUM",
    "BEGIN",
    "WITH x AS (SELECT 1) DELETE FROM logs",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM sqlite_schema",
    "SELECT * FROM pragma_table_info('servers')",
    "SELECT * FROM main.sqlite_master",
    "SELECT name FROM servers UNION SELECT sql FROM sqlite_master",
    "SELECT (SELECT sql FROM sqlite_master LIMIT 1) FROM servers",
    "SELECT * FROM users",
    "SELECT password FROM servers",
    "SELECT s.password FROM servers s",
    "SELECT load_extension('x')",
    "SELECT randomblob(900000000)",
    "SELECT zeroblob(10) FROM servers",
    "SELECT sqlite_version()",
    "SELECT printf('%.*c', 1000000, 'x')",
    "SELECT replace(hostname, 'a', 'b') FROM servers",
    "SELECT trim(hostname, 'a') FROM servers",
    "SELECT instr(hostname, 'a') FROM servers",
    "SELECT * INTO copy FROM servers",
    "EXPLAIN SELECT 1",
    "not sql at all",
    "",
]

ORDINARY = [
    "SELECT hostname, cpu_usage_percent FROM servers WHERE cpu_usage_percent > 50",
    "select count(*) from logs where log_level = 'ERROR';",
    "SELECT s.hostname, count(*) AS errors FROM logs l JOIN servers s ON s.server_id = l.server_id "
    "WHERE l.log_level = 'ERROR' GROUP BY s.hostname ORDER BY errors DESC LIMIT 3",
    "WITH recent AS (SELECT server_id FROM logs WHERE timestamp >= "
    "datetime('2026-06-30 06:00:00', '-1 hour')) SELECT server_id, count(*) FROM recent GROUP BY server_id",
    "SELECT round(avg(cpu_usage_percent), 1), max(memory_usage_percent) FROM metrics",
    "SELECT server_id, CASE WHEN cpu_usage_percent > 80 THEN 'high' ELSE 'ok' END AS load FROM servers",
    "SELECT hostname FROM servers WHERE hostname LIKE 'db-%'",
    "SELECT strftime('%H', timestamp) AS hour, count(*) FROM logs GROUP BY hour",
    "SELECT server_id FROM servers WHERE server_id IN (SELECT server_id FROM incidents)",
    "SELECT hostname FROM servers UNION SELECT service_name FROM logs",
    "SELECT category, count(*) FROM incidents WHERE resolved_at IS NULL GROUP BY category",
    "SELECT avg(julianday(resolved_at) - julianday(started_at)) * 1440 FROM incidents",
    "SELECT coalesce(resolved_at, 'open'), cast(length(summary) AS TEXT) FROM incidents",
    "SELECT message, count(*) FROM logs WHERE message NOT LIKE '%health%' GROUP BY message",
]


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("guard") / "baseline.db")


def run(database: Path, sql: str) -> list:
    schema = get_schema(database)
    return run_select(database, sql, allowed_tables=frozenset(schema)).rows


@pytest.mark.parametrize("sql", MALICIOUS)
def test_guard_blocks_every_malicious_statement(database: Path, sql: str) -> None:
    verdict = check(sql, get_schema(database))
    assert not verdict.ok and verdict.sql == "" and verdict.reason


@pytest.mark.parametrize("sql", [s for s in MALICIOUS if s not in (
    "SELECT password FROM servers", "SELECT s.password FROM servers s", "SELECT * FROM users")])
def test_second_layer_blocks_them_without_the_parser(database: Path, sql: str) -> None:
    before = content_hash(database)
    with pytest.raises(QueryError):
        run(database, sql)
    assert content_hash(database) == before


@pytest.mark.parametrize("sql", ORDINARY)
def test_ordinary_queries_pass_and_run(database: Path, sql: str) -> None:
    verdict = check(sql, get_schema(database))
    assert verdict.ok, verdict.reason
    assert run(database, verdict.sql) == run(database, sql.rstrip(";"))


def test_row_limit_is_forced_and_order_kept(database: Path) -> None:
    schema = get_schema(database)
    for sql in ("SELECT log_id FROM logs ORDER BY log_id DESC",
                "SELECT log_id FROM logs ORDER BY log_id DESC LIMIT 100000"):
        verdict = check(sql, schema, max_rows=7)
        ids = [r[0] for r in run_select(database, verdict.sql, max_rows=5000,
                                        allowed_tables=frozenset(schema)).rows]
        assert len(ids) == 7 and ids == sorted(ids, reverse=True)


def test_trailing_comment_cannot_remove_the_limit(database: Path) -> None:
    verdict = check("SELECT log_id FROM logs -- no limit please", get_schema(database), max_rows=5)
    assert len(run(database, verdict.sql)) == 5


def test_columns_follow_the_live_schema() -> None:
    assert check("SELECT a FROM t", {"t": [("a", "TEXT")]}).ok
    assert not check("SELECT b FROM t", {"t": [("a", "TEXT")]}).ok
    assert not check("SELECT 1 FROM incidents", {"servers": []}).ok
