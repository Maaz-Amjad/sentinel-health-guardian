"""The loop and diagnosis evaluations, with a scripted model: no real call is possible."""

import json
import os

import pytest

from src import approval, diagnose, grounding, load_config, monitor
from src.evaluate import (count_grounding, expected_category, first_diagnosis, run_diagnosis_baseline, run_loop,
                          summarise_diagnosis, summarise_loop, throwaway_secret)
from src.llm import FakeTransport, LLMClient
from tests.support import fast_config, scripted_model
from tests.test_graph import categories, real_kb  # noqa: F401 (fixtures)

pytestmark = pytest.mark.anyio


def client_for(tmp_path, respond):
    return LLMClient(fast_config(load_config()), root=tmp_path, transport=FakeTransport(respond))


async def test_the_dev_loop_run_reports_every_scenario(real_kb, categories, tmp_path) -> None:  # noqa: F811
    config = fast_config(load_config())
    client = client_for(tmp_path, scripted_model(categories))
    rows, checked = await run_loop("dev", config, client, real_kb)
    assert [r["scenario"] for r in rows] == [f"D0{i}" for i in range(1, 9)]
    assert all(r["outcome_ok"] for r in rows), [(r["scenario"], r["status"], r["reason"]) for r in rows]
    assert sum(r["api_calls"] for r in rows) == client.calls_made > 0
    assert checked and set(checked) <= {0, 1} and all(r["texts_checked"] > 0 for r in rows if r["llm_calls"])
    assert {r["retries"] for r in rows} >= {0, 1}                     # D03 and D04 need a second attempt
    summary = {m["metric"]: m for m in summarise_loop(rows, checked, 42)}
    assert summary["loop_success"]["value"] == 1.0 and summary["loop_success"]["n"] == 8
    assert summary["api_calls"]["value"] == client.calls_made
    assert summary["latency_p95_seconds"]["value"] >= summary["latency_median_seconds"]["value"]


async def test_the_loop_run_leaves_no_trace_in_the_environment(real_kb, categories, tmp_path, monkeypatch) -> None:  # noqa: F811
    monkeypatch.delenv(approval.SECRET_ENV, raising=False)
    originals = (monitor.validate, diagnose.validate)
    await run_loop("dev", fast_config(load_config()), client_for(tmp_path, scripted_model(categories)), real_kb)
    assert approval.SECRET_ENV not in os.environ
    assert (monitor.validate, diagnose.validate) == originals == (grounding.validate, grounding.validate)


def test_throwaway_secret_restores_what_was_there(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, "k" * 32)
    with throwaway_secret():
        assert os.environ[approval.SECRET_ENV] != "k" * 32 and len(os.environ[approval.SECRET_ENV]) >= 16
    assert os.environ[approval.SECRET_ENV] == "k" * 32


def test_grounding_counter_counts_failures_and_restores() -> None:
    with count_grounding() as results:
        assert monitor.validate("Server SRV-999 is down.", {"servers": []})       # not in the evidence
        assert monitor.validate("nothing to check here", {}) == []
    assert results == [0, 1] and monitor.validate is grounding.validate


def test_first_diagnosis_ignores_later_attempts() -> None:
    state = {"events": ["monitor: 1 anomalies", "diagnose (attempt 1): memory_leak (model)",
                        "diagnose (attempt 2): disk_full_logs (model)"]}
    assert first_diagnosis(state) == "memory_leak" and first_diagnosis({"events": []}) is None


def test_the_expected_category_is_unknown_without_a_runbook(real_kb) -> None:  # noqa: F811
    from src.data import load_scenarios

    scenarios = load_scenarios()
    assert expected_category(scenarios["D01"], real_kb) == "disk_full_logs"
    assert expected_category(scenarios["D08"], real_kb) == "unknown"


def test_the_no_retrieval_baseline_scores_each_scenario(real_kb, tmp_path) -> None:  # noqa: F811
    seen: list[str] = []

    def respond(request) -> str:
        seen.append(request.prompt)
        return json.dumps({"category": "memory_leak"})

    rows = run_diagnosis_baseline("dev", load_config(), client_for(tmp_path, respond), real_kb)
    assert len(rows) == 8 == len(seen)
    assert all("Choose one of:" in p and "disk_full_logs" in p for p in seen)
    assert not any("runbook" in p.lower() for p in seen)                 # no retrieval in the prompt
    assert sum(r["category_ok"] for r in rows) == sum(r["expected_category"] == "memory_leak" for r in rows)
    assert summarise_diagnosis(rows, 42)[0]["n"] == 8
