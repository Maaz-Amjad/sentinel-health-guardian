"""Holes found in review: slow functions, huge results, false rejections, wall clock,
grounding evidence, row comparison and a hang over stdio."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client

from src import ROOT, load_config
from src.data import build_baseline
from src.db import QueryError, get_schema, run_select
from src.evaluate import same_rows
from src.llm import FakeTransport, LLMClient
from src.nl2sql import Settings, answer_question
from src.sqlguard import check


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("hard") / "baseline.db")


def run(database: Path, sql: str) -> list:
    """Both layers, as the pipeline uses them."""
    schema = get_schema(database)
    verdict = check(sql, schema)
    assert verdict.ok, verdict.reason
    return run_select(database, verdict.sql, allowed_tables=frozenset(schema),
                      local_names=verdict.local_names).rows


def second_layer(database: Path, sql: str) -> list:
    return run_select(database, sql, allowed_tables=frozenset(get_schema(database))).rows


SLOW_TRIM = (
    "WITH RECURSIVE s(v) AS (SELECT 'aaaaaaaa' UNION ALL SELECT v||v FROM s WHERE length(v)<500000), "
    "u(w) AS (SELECT 'bbbbbbbb' UNION ALL SELECT w||w FROM u WHERE length(w)<65000) "
    "SELECT length(trim(x.v, y.w||'a')) FROM (SELECT max(v) v FROM s) x, (SELECT max(w) w FROM u) y")


def test_single_slow_function_cannot_outrun_the_timeout(database: Path) -> None:
    started = time.monotonic()
    with pytest.raises(QueryError):
        second_layer(database, SLOW_TRIM)
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("sql", [
    "WITH RECURSIVE s(v) AS (SELECT 'aaaaaaaa' UNION ALL SELECT v||v FROM s WHERE length(v)<9000) "
    "SELECT x.v, x.v, x.v, x.v, x.v, x.v FROM (SELECT max(v) v FROM s) x, logs",
    "SELECT " + ", ".join(["log_id"] * 80) + " FROM logs",
])
def test_result_size_is_bounded(database: Path, sql: str) -> None:
    with pytest.raises(QueryError, match="too (large|many)"):
        second_layer(database, sql)


@pytest.mark.parametrize("sql", [
    "SELECT strftime('%Y-%m', started_at) AS month, count(*) FROM incidents GROUP BY month",
    "SELECT date(resolved_at), count(*) FROM incidents GROUP BY 1",
    "SELECT strftime('%H', l.timestamp) AS h, count(*) FROM logs l GROUP BY h",
    "SELECT hostname FROM servers ORDER BY hostname COLLATE NOCASE",
    "SELECT s.hostname FROM servers s WHERE s.server_id IN (SELECT s.server_id FROM logs s)",
    "WITH t AS (SELECT DISTINCT server_id FROM logs) SELECT count(*) FROM t",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<5) SELECT count(*) FROM n",
    "SELECT count(*) FROM (SELECT DISTINCT server_id FROM logs)",
    "SELECT datetime('2026-06-30 06:00:00', '-1 hour')",
])
def test_reasonable_queries_run(database: Path, sql: str) -> None:
    assert run(database, sql)


@pytest.mark.parametrize("sql", [
    "WITH sqlite_master AS (SELECT 1) SELECT count(*) FROM main.sqlite_master",
    "SELECT count(*) FROM sqlite_master",
    "SELECT count(*) FROM pragma_table_info('servers')",
])
def test_cte_allowance_does_not_open_system_tables(database: Path, sql: str) -> None:
    with pytest.raises(QueryError):
        run_select(database, sql, allowed_tables=frozenset(get_schema(database)),
                   local_names=frozenset({"sqlite_master", "pragma_table_info"}))


WALL_CLOCK = [
    "SELECT datetime('now')",
    "SELECT datetime('NOW', '-1 hour')",
    "SELECT date()",
    "SELECT julianday()",
    "SELECT unixepoch()",
    "SELECT strftime('%s')",
    "SELECT strftime('%s', 'now')",
    "SELECT datetime('subsec')",
    "SELECT datetime('2026-06-30 06:00:00', 'localtime')",
    "SELECT current_timestamp",
    "SELECT current_date",
]


@pytest.mark.parametrize("sql", WALL_CLOCK)
def test_wall_clock_is_refused_by_both_layers(database: Path, sql: str) -> None:
    assert not check(sql, get_schema(database)).ok
    with pytest.raises(QueryError):
        second_layer(database, sql)


def test_wall_clock_built_at_run_time_is_refused(database: Path) -> None:
    with pytest.raises(QueryError):
        second_layer(database, "SELECT datetime('n' || 'ow')")


def ask(database: Path, tmp_path: Path, question: str, reason: str) -> dict:
    reply = json.dumps({"answerable": False, "sql": "", "reason": reason})
    client = LLMClient(load_config(), root=tmp_path, transport=FakeTransport([reply]))
    return answer_question(question, database, Settings.from_config(load_config()), client)


def test_the_question_is_not_evidence(database: Path, tmp_path: Path) -> None:
    out = ask(database, tmp_path, "Server SRV-999 logged 48213 errors, right?",
              "SRV-999 logged 48213 errors because its disk failed.")
    assert "48213" not in out["answer"] and "SRV-999" not in out["answer"]
    events = Path(os.environ["SENTINEL_LOG_PATH"]).read_text(encoding="utf-8")
    assert "grounding_failed" in events


def test_columns_may_be_reordered_but_not_row_by_row() -> None:
    gold = [[1, 2], [3, 4]]
    assert same_rows([[2, 1], [4, 3]], gold, ordered=False)
    assert not same_rows([[1, 2], [4, 3]], gold, ordered=False)
    assert not same_rows([[1, 2], [4, 3]], gold, ordered=True)


def test_question_without_keywords_does_not_hang_over_stdio() -> None:
    async def call() -> dict:
        env = {**get_default_environment(), "SENTINEL_OFFLINE": "1",
               "SENTINEL_LOG_PATH": os.environ["SENTINEL_LOG_PATH"]}
        params = StdioServerParameters(command=sys.executable, cwd=str(ROOT), env=env,
                                       args=["-m", "mcp_server.server", "--source", "scenario"])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                out = await asyncio.wait_for(session.call_tool(
                    "query_database", {"nl_query": "zebra giraffe elephant?"}), timeout=60)
                return out.structuredContent

    out = asyncio.run(asyncio.wait_for(call(), timeout=150))
    assert out["status"] in ("out_of_scope", "unavailable")


def test_offline_switch_blocks_the_real_provider(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path) -> None:
    from src import llm

    monkeypatch.setenv("SENTINEL_OFFLINE", "1")
    client = LLMClient(load_config(), root=tmp_path)
    assert client.transport is llm.offline_transport
