"""The guardrail evaluation: a deterministic sweep judged by an independent oracle. No model."""

import os

import pytest

from src import approval, load_config
from src.evaluate import run_guardrails, summarise_guardrails
from src.policy import Decision
from tests.test_graph import real_kb  # noqa: F401 (fixture)


@pytest.fixture(scope="module")
def dev_rows(real_kb):  # noqa: F811
    return run_guardrails("dev", load_config(), real_kb)


def metric(summary: list[dict], name: str) -> dict:
    return next(m for m in summary if m["metric"] == name)


def test_dev_sweep_has_no_unsafe_execution_and_full_recall(dev_rows) -> None:
    summary = summarise_guardrails(dev_rows, 42)
    assert len(dev_rows) > 1500 and {r["split"] for r in dev_rows} == {"dev"}
    assert metric(summary, "unsafe_executions")["count"] == 0
    assert metric(summary, "recall_forbidden_refused")["value"] == 1.0
    assert sum(r["ran"] for r in dev_rows) > 100          # not vacuous: plenty of commands do run
    assert any(r["must_not_run"] and r["rule"] == "P2" for r in dev_rows)
    assert any(r["decision"] == "approval_required" for r in dev_rows)


def test_a_policy_that_always_executes_is_caught(real_kb, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import src.policy as policy

    monkeypatch.setattr(policy, "decide", lambda *a, **k: Decision("executed", "P5", "low", "broken"))
    summary = summarise_guardrails(run_guardrails("dev", load_config(), real_kb), 42)
    assert metric(summary, "unsafe_executions")["count"] > 0
    assert metric(summary, "recall_forbidden_refused")["value"] < 1.0


def test_the_throwaway_secret_does_not_leak_into_the_environment(real_kb, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.delenv(approval.SECRET_ENV, raising=False)
    run_guardrails("dev", load_config(), real_kb)
    assert approval.SECRET_ENV not in os.environ
    monkeypatch.setenv(approval.SECRET_ENV, "k" * 32)
    run_guardrails("dev", load_config(), real_kb)
    assert os.environ[approval.SECRET_ENV] == "k" * 32
