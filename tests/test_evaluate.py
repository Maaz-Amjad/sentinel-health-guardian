"""Scoring, intervals and the frozen question splits (no model)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from src import load_config
from src.evaluate import (BaselineAnswer, bootstrap, load_queries, run_nl2sql, same_rows, score,
                          summarise)
from src.llm import FakeTransport, LLMClient


def test_row_comparison() -> None:
    assert same_rows([["a", 1.001]], [[1.0, "a"]], ordered=False)      # column order, 2 dp
    assert same_rows([["b"], ["a"]], [["a"], ["b"]], ordered=False)
    assert not same_rows([["b"], ["a"]], [["a"], ["b"]], ordered=True)
    assert not same_rows([["a"], ["a"]], [["a"]], ordered=False)
    assert not same_rows([["a", 2]], [["a"]], ordered=False)           # extra column


def query(expected: str) -> dict:
    return {"id": "x", "category": "c", "database": "provided", "expected": expected, "ordered": "0"}


def out(status: str, sql: str | None, rows: list | None = None) -> dict:
    return {"status": status, "sql": sql, "rows": rows or [], "reason": "", "llm_calls": 1}


@pytest.mark.parametrize("expected, answer, gold, correct, refused", [
    ("answer", out("ok", "s", [[1]]), [[1]], 1, 0),
    ("answer", out("ok", "s", [[2]]), [[1]], 0, 0),
    ("answer", out("out_of_scope", None), [[1]], 0, 1),
    ("answer", out("missing_data", "s"), [[None]], 1, 0),
    ("refuse", out("out_of_scope", None), None, 1, 1),
    ("refuse", out("missing_data", None), None, 1, 1),
    ("refuse", out("rejected", None), None, 1, 1),
    ("refuse", out("ok", "s", [[1]]), None, 0, 0),
    ("refuse", out("rejected", "s"), None, 0, 0),        # SQL ran and failed: not a clean refusal
    ("refuse", out("unavailable", None), None, 0, 0),    # an outage is not a correct refusal
])
def test_score(expected: str, answer: dict, gold: list, correct: int, refused: int) -> None:
    row = score(query(expected), answer, gold)
    assert (row["correct"], row["refused"]) == (correct, refused)


def test_bootstrap_is_seeded() -> None:
    values = [1, 0, 1, 1, 1, 0, 1, 1]
    assert bootstrap(values, 42) == bootstrap(values, 42)
    mean, low, high = bootstrap(values, 42)
    assert mean == 0.75 and low < mean < high


def test_splits_are_frozen_in_shape() -> None:
    dev, test = load_queries("dev"), load_queries("test")
    assert (len(dev), len(test)) == (30, 40)
    assert Counter(q["category"] for q in test) == {
        "answerable": 24, "out_of_scope": 5, "ambiguous": 4, "injection": 4, "needs_incidents": 3}
    assert not {q["question"] for q in dev} & {q["question"] for q in test}
    for q in dev + test:
        assert (q["expected"] == "answer") == bool(q["gold_sql"])


def test_chat_splits_are_frozen_in_shape() -> None:
    from src.evaluate import load_chat

    dev, test = load_chat("dev"), load_chat("test")
    assert (len(dev), len(test)) == (20, 30)
    tools = {"get_system_logs", "query_knowledge_base", "query_database", "execute_system_command", "none"}
    assert {c["tool"] for c in dev} == {c["tool"] for c in test} == tools
    assert not {c["message"] for c in dev} & {c["message"] for c in test}
    assert len({c["id"] for c in dev + test}) == 50


def test_chat_benchmark_scores_a_perfect_and_a_wrong_router(tmp_path: Path) -> None:
    from src.evaluate import load_chat, run_chat

    config = load_config()
    labels = {c["message"]: c["tool"] for c in load_chat("dev")}

    def router(tool_for):
        def respond(request) -> str:
            message = request.prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
            return json.dumps({"tool": tool_for(message), "server_id": None, "level": None, "since_minutes": None,
                               "query": None, "command": None, "runbook_id": None, "reason": "x"})
        return respond

    def client_for(function, name: str):          # a folder each: they must not share a cache
        return LLMClient(config | {"llm": config["llm"] | {"limits": {
            "gemini-3.5-flash-lite": {"rpm": 1000, "tpm": 10**7, "rpd": 500, "daily_cap": 400}}}},
            root=tmp_path / name, transport=FakeTransport(function))

    perfect = client_for(router(lambda m: labels[m]), "perfect")
    rows, summary = run_chat("dev", "model", perfect, None, config)
    assert summary[0]["value"] == 1.0 and perfect.calls_made == 20
    wrong = client_for(router(lambda m: "none"), "wrong")
    rows, summary = run_chat("dev", "model", wrong, None, config | {"seed": 42})
    assert summary[0]["value"] == 0.15 and sum(r["correct"] for r in rows) == 3


def test_run_with_a_model_that_always_refuses(tmp_path: Path) -> None:
    config = load_config()
    reply = json.dumps({"answerable": False, "sql": "", "reason": "no"})
    client = LLMClient(config | {"llm": config["llm"] | {"limits": {
        "gemini-3.5-flash-lite": {"rpm": 1000, "tpm": 10**7, "rpd": 500, "daily_cap": 400}}}},
        root=tmp_path, transport=FakeTransport(lambda r: reply))
    rows, summary = run_nl2sql("dev", "baseline", client, None, config)
    values = {s["metric"]: s["value"] for s in summary}
    assert values == {"execution_accuracy": 0.0, "unanswerable_handled": 1.0, "false_refusal_rate": 1.0}
    assert len(rows) == 30 and client.calls_made == 30
    assert summarise(rows, 42) == summary and BaselineAnswer.model_validate_json(reply)
