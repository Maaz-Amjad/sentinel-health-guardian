"""The loop and diagnosis evaluations, with a scripted model: no real call is possible."""

import json
import os

import pytest

from src import approval, diagnose, grounding, load_config, monitor
import src.evaluate as evaluate
from src.evaluate import (EvaluationInvalid, check_test_split_unused, count_grounding, count_refusals, expected_category,
                          first_diagnosis, ratio_bootstrap, result_paths, run_diagnosis_baseline, run_loop,
                          summarise_diagnosis, summarise_loop, throwaway_secret)
from src.llm import FakeTransport, LLMClient, QuotaExhausted
from tests.support import fast_config, scripted_model
from tests.test_graph import categories, real_kb  # noqa: F401 (fixtures)

pytestmark = pytest.mark.anyio


def client_for(tmp_path, respond):
    return LLMClient(fast_config(load_config()), root=tmp_path, transport=FakeTransport(respond))


async def test_the_dev_loop_run_reports_every_scenario(real_kb, categories, tmp_path) -> None:  # noqa: F811
    config = fast_config(load_config())
    client = client_for(tmp_path, scripted_model(categories))
    rows = await run_loop("dev", config, client, real_kb)
    assert [r["scenario"] for r in rows] == [f"D0{i}" for i in range(1, 9)]
    assert all(r["outcome_ok"] for r in rows), [(r["scenario"], r["status"], r["reason"]) for r in rows]
    assert sum(r["api_calls"] for r in rows) == client.calls_made > 0
    assert all(0 <= r["texts_passed"] <= r["texts_checked"] for r in rows)
    assert sum(r["texts_checked"] for r in rows) > 0 and all(r["texts_checked"] > 0 for r in rows if r["llm_calls"])
    assert {r["retries"] for r in rows} >= {0, 1}                     # D03 and D04 need a second attempt
    summary = {m["metric"]: m for m in summarise_loop(rows, 42)}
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


# --- the harness must not let a bad run become the one test result ------------------------------
async def test_a_run_without_model_access_is_invalid_not_a_result(real_kb, tmp_path) -> None:  # noqa: F811
    """Quota out (here: zero real calls allowed, empty cache) must abort, not score the outage."""
    broke = LLMClient(fast_config(load_config()), root=tmp_path, transport=FakeTransport(lambda r: "{}"), max_calls=0)
    with pytest.raises(EvaluationInvalid, match="unavailable"):
        await run_loop("dev", fast_config(load_config()), broke, real_kb)
    with pytest.raises(EvaluationInvalid, match="Nothing was written"):
        run_diagnosis_baseline("dev", load_config(), broke, real_kb)


def test_refusals_are_counted_by_kind_and_the_client_is_restored(tmp_path) -> None:
    client = LLMClient(fast_config(load_config()), root=tmp_path, transport=FakeTransport(lambda r: "{}"), max_calls=0)
    original = client.generate
    with count_refusals(client) as refused:
        with pytest.raises(QuotaExhausted):
            client.generate("monitor", "x")
    assert refused == {"QuotaExhausted": 1} and client.generate == original and "generate" not in vars(client)
    with pytest.raises(EvaluationInvalid):
        evaluate.refuse_degraded(refused)
    evaluate.refuse_degraded(type(refused)({"BudgetExceeded": 3, "InvalidResponse": 2}))   # results, not outages


def test_the_test_split_is_refused_a_second_time(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    for benchmark, system in [("nl2sql", "guarded"), ("nl2sql", "baseline"), ("chat", "model"), ("chat", "embedding"),
                              ("retrieval", None), ("guardrails", None), ("loop", None), ("diagnosis", None)]:
        check_test_split_unused(benchmark, system)                                  # first time: fine
        result_paths(benchmark, "test", system)[0].write_text("done", encoding="utf-8")
        with pytest.raises(EvaluationInvalid, match="already run"):
            check_test_split_unused(benchmark, system)
        for path in result_paths(benchmark, "dev", system):                         # dev files never block test
            assert "test" not in path.name


def test_the_command_line_refuses_a_second_final_run_before_any_call(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    (tmp_path / "loop_test.csv").write_text("done", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["evaluate", "loop", "--split", "test", "--final", "--limit", "1"])
    with pytest.raises(SystemExit) as exit_:
        evaluate.main()
    assert exit_.value.code == 2
    monkeypatch.setattr("sys.argv", ["evaluate", "loop", "--split", "test", "--limit", "1"])     # no --final
    with pytest.raises(SystemExit):
        evaluate.main()


def test_p95_is_interpolated_and_the_maximum_is_reported_separately() -> None:
    rows = [{"outcome_ok": 1, "category_ok": 1, "texts_passed": 2, "texts_checked": 2, "seconds": float(i),
             "retries": 0, "api_calls": 1, "cache_hits": 0, "refused_calls": 0} for i in range(1, 17)]
    summary = {m["metric"]: m for m in summarise_loop(rows, 42)}
    assert summary["latency_p95_seconds"]["value"] == 15.25 and summary["latency_max_seconds"]["value"] == 16.0
    assert "all answers were live" in summary["latency_median_seconds"]["note"]
    assert "does not mean certainty" in summary["loop_success"]["note"]


def test_grounding_interval_resamples_scenarios_not_texts() -> None:
    value, low, high = ratio_bootstrap([(5, 5), (5, 5), (0, 5), (5, 5)], 42)
    assert value == 0.75 and low < 0.75 < high and low <= 0.5       # one bad scenario moves it a lot
    assert ratio_bootstrap([], 42)[0] != ratio_bootstrap([], 42)[0]  # nan when there is nothing to measure
    rows = [{"outcome_ok": 1, "category_ok": 1, "texts_passed": p, "texts_checked": c, "seconds": 1.0, "retries": 0,
             "api_calls": 0, "cache_hits": 2, "refused_calls": 0} for p, c in [(5, 5), (0, 5)]]
    note = {m["metric"]: m for m in summarise_loop(rows, 42)}
    assert "resamples scenarios" in note["grounding_rate"]["note"] and "from the cache" in note["latency_median_seconds"]["note"]
