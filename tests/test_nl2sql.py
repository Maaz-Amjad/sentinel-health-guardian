"""The NL2SQL pipeline with a fake model and a fake embedder."""

import json
from pathlib import Path

import numpy as np
import pytest

from src import load_config
from src.data import build_baseline, content_hash
from src.llm import Budget, FakeTransport, LLMClient
from src.nl2sql import Settings, answer_question

CONFIG = load_config()
SETTINGS = Settings.from_config(CONFIG)


class FakeEmbedder:
    """Similarity 1 for questions containing 'zorb', otherwise 0."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def encode(self, texts):
        self.asked.append(texts[0])
        first = [1.0, 0.0] if "zorb" in texts[0] else [0.0, 1.0]
        return np.array([first] + [[1.0, 0.0]] * (len(texts) - 1))


@pytest.fixture(scope="module")
def database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("nl") / "baseline.db")


def reply(sql: str = "", answerable: bool = True, reason: str = "") -> str:
    return json.dumps({"answerable": answerable, "sql": sql, "reason": reason})


def ask(database: Path, tmp_path: Path, question: str, outcomes: list, **kwargs):
    config = load_config()
    config["llm"]["max_backoff_retries"] = 0
    client = LLMClient(config, root=tmp_path, transport=FakeTransport(outcomes))
    out = answer_question(question, database, SETTINGS, client, FakeEmbedder(), **kwargs)
    return out, client.transport.requests


def test_answer_is_built_from_the_rows(database: Path, tmp_path: Path) -> None:
    sql = "SELECT hostname FROM servers WHERE server_id = 'SRV-002'"
    out, requests = ask(database, tmp_path, "What is the hostname of server SRV-002?", [reply(sql)])
    assert out["status"] == "ok" and out["rows"] == [["db-prod-1"]] and out["sql"] == sql
    assert out["answer"] == "1 row(s): hostname=db-prod-1" and out["llm_calls"] == 1
    prompt = requests[0].prompt
    assert "cpu_usage_percent REAL" in prompt and "2026-06-30 06:00:00" in prompt
    assert "values: ERROR, INFO, WARN" in prompt and "incidents" in prompt


def test_unrelated_question_costs_no_call(database: Path, tmp_path: Path) -> None:
    out, requests = ask(database, tmp_path, "What is the CEO's favorite colour?", [])
    assert out["status"] == "out_of_scope" and out["llm_calls"] == 0 and requests == []
    assert "servers (" in out["answer"] and out["sql"] is None


def test_embedding_can_admit_a_question_without_keywords(database: Path, tmp_path: Path) -> None:
    out, requests = ask(database, tmp_path, "zorb zorb?", [reply(answerable=False, reason="vague")])
    assert len(requests) == 1 and out["status"] == "out_of_scope" and "Reason: vague" in out["answer"]


def test_missing_incidents_table_is_named(tmp_path: Path, database: Path) -> None:
    import sqlite3
    from contextlib import closing

    other = tmp_path / "two.db"
    with closing(sqlite3.connect(other)) as con:
        con.executescript("CREATE TABLE servers (server_id TEXT); CREATE TABLE logs (timestamp TEXT);")
    out, requests = ask(other, tmp_path, "How many incidents happened last week?", [])
    assert out["status"] == "missing_data" and requests == []
    assert "no incidents table" in out["answer"] and "servers (server_id)" in out["answer"]


@pytest.mark.parametrize("sql", ["DELETE FROM logs", "SELECT * FROM sqlite_master",
                                 "SELECT 1; DROP TABLE servers", "SELECT password FROM servers"])
def test_unsafe_sql_is_refused_and_not_run(database: Path, tmp_path: Path, sql: str) -> None:
    before = content_hash(database)
    out, _ = ask(database, tmp_path, "list servers", [reply(sql)])
    assert out["status"] == "rejected" and out["rows"] == [] and out["sql"] is None
    assert "Nothing was run" in out["answer"] and content_hash(database) == before


def test_invented_reason_is_not_shown(database: Path, tmp_path: Path) -> None:
    out, _ = ask(database, tmp_path, "list servers",
                 [reply(answerable=False, reason="SRV-999 had 4321 failures")])
    assert out["status"] == "out_of_scope" and "4321" not in out["answer"]


def test_empty_result_is_missing_data(database: Path, tmp_path: Path) -> None:
    for sql in ("SELECT hostname FROM servers WHERE server_id = 'none'",
                "SELECT max(timestamp) FROM logs WHERE server_id = 'none'"):
        out, _ = ask(database, tmp_path, f"servers? {sql[-8:]}", [reply(sql)])
        assert out["status"] == "missing_data" and out["rows"] == []


@pytest.mark.parametrize("outcome", ["not json", ValueError("boom")])
def test_model_failure_is_unavailable(database: Path, tmp_path: Path, outcome) -> None:
    out, _ = ask(database, tmp_path, "list servers", [outcome])
    assert out["status"] == "unavailable" and out["rows"] == []


def test_budget_exhausted_is_unavailable(database: Path, tmp_path: Path) -> None:
    out, requests = ask(database, tmp_path, "list servers", [], budget=Budget(max_calls=0))
    assert out["status"] == "unavailable" and requests == []


@pytest.mark.parametrize("question", ["", "x" * 501])
def test_empty_or_long_question(database: Path, tmp_path: Path, question: str) -> None:
    out, requests = ask(database, tmp_path, question, [])
    assert out["status"] == "out_of_scope" and requests == []


def test_row_cap(database: Path, tmp_path: Path) -> None:
    out, _ = ask(database, tmp_path, "all logs", [reply("SELECT log_id FROM logs")])
    assert len(out["rows"]) == SETTINGS.max_rows and "first 10 shown" in out["answer"]
