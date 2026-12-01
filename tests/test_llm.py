"""src/llm.py with a fake transport and a fake clock."""

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from src import load_config
from src.llm import (Budget, BudgetExceeded, FakeTransport, InvalidResponse, LLMClient,
                     LLMUnavailable, QuotaExhausted)

MODEL = "gemini-3.5-flash-lite"


class Echo(BaseModel):
    value: int


class APIError(Exception):
    def __init__(self, code: int, message: str = "error") -> None:
        super().__init__(message)
        self.code = code


class Clock:
    """Time moves only when someone sleeps."""

    def __init__(self, start: datetime = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)) -> None:
        self.time = start
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.time += timedelta(seconds=seconds)


def config(**limits: int) -> dict[str, Any]:
    full = load_config()
    full["llm"]["limits"][MODEL].update(limits)
    return full


def make(tmp_path: Path, outcomes: Any, clock: Clock | None = None, cfg: dict | None = None,
         **kwargs: Any) -> LLMClient:
    clock = clock or Clock()
    return LLMClient(cfg or config(), root=tmp_path, transport=FakeTransport(outcomes),
                     sleep=clock.sleep, now=clock.now, **kwargs)


def log_rows(client: LLMClient, kind: str) -> list[dict]:
    lines = client.call_log_path.read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["type"] == kind]


def test_second_call_is_a_cache_hit_even_in_a_new_process(tmp_path: Path) -> None:
    client = make(tmp_path, ['{"value": 1}'])
    first = client.generate("nl2sql", "p", schema=Echo)
    second = client.generate("nl2sql", "p", schema=Echo)
    assert (first.cached, second.cached) == (False, True)
    assert client.stats() == {"api_calls": 1, "cache_hits": 1}
    fresh = make(tmp_path, [])
    assert fresh.generate("nl2sql", "p", schema=Echo).text == '{"value": 1}'
    assert fresh.stats() == {"api_calls": 0, "cache_hits": 1}


def test_request_is_deterministic_and_inputs_change_the_key(tmp_path: Path) -> None:
    client = make(tmp_path, ["a", "b", "c", "d"])
    client.generate("monitor", "p")
    assert client.generate("monitor", "other").text == "b"
    assert client.generate("monitor", "p", system="s").text == "c"
    with pytest.raises(InvalidResponse):
        client.generate("monitor", "p", schema=Echo)
    request = client.transport.requests[0]
    assert (request.temperature, request.seed, request.model) == (0, 42, MODEL)


def test_invalid_and_empty_answers_are_not_cached(tmp_path: Path) -> None:
    client = make(tmp_path, ["not json", "  ", '{"value": 2}'])
    for _ in range(2):
        with pytest.raises(InvalidResponse):
            client.generate("nl2sql", "p", schema=Echo)
    assert client.generate("nl2sql", "p", schema=Echo).text == '{"value": 2}'


def test_daily_cap_refuses_the_next_call_across_clients(tmp_path: Path) -> None:
    cfg = config(daily_cap=2)
    clock = Clock()
    first = make(tmp_path, ["a", "b"], clock, cfg)
    first.generate("monitor", "1")
    first.generate("monitor", "2")
    second = make(tmp_path, [], clock, cfg)           # another process, same call log
    with pytest.raises(QuotaExhausted, match="daily cap"):
        second.generate("monitor", "3")
    assert second.generate("monitor", "1").cached     # cache still answers
    assert second.transport.requests == []


def test_cap_resets_at_midnight_pacific(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 2, 7, 59, tzinfo=timezone.utc))   # 23:59 in California
    client = make(tmp_path, ["a", "b"], clock, config(daily_cap=1))
    client.generate("monitor", "1")
    with pytest.raises(QuotaExhausted):
        client.generate("monitor", "2")
    clock.time += timedelta(minutes=2)
    assert client.generate("monitor", "2").text == "b"


def test_requests_per_minute_is_shared(tmp_path: Path) -> None:
    cfg = config(rpm=2)
    clock = Clock()
    make(tmp_path, ["a", "b"], clock, cfg).generate("monitor", "1")
    other = make(tmp_path, ["b", "c"], clock, cfg)
    other.generate("monitor", "2")
    assert clock.sleeps == []
    other.generate("monitor", "3")                     # third in the same minute waits
    assert sum(clock.sleeps) == pytest.approx(60)


def test_tokens_per_minute(tmp_path: Path) -> None:
    clock = Clock()
    client = make(tmp_path, ["a", "b"], clock, config(tpm=150))
    client.generate("monitor", "x" * 300)              # about 101 tokens
    client.generate("monitor", "y" * 300)
    assert sum(clock.sleeps) == pytest.approx(60)
    with pytest.raises(LLMUnavailable, match="token limit"):
        client.generate("monitor", "z" * 3000)


def test_429_is_retried_with_growing_delay_then_succeeds(tmp_path: Path) -> None:
    clock = Clock()
    client = make(tmp_path, [APIError(429), APIError(503), "ok"], clock)
    assert client.generate("monitor", "p").text == "ok"
    assert len(clock.sleeps) == 2 and clock.sleeps[1] > clock.sleeps[0] * 0.6
    assert [r["status"] for r in log_rows(client, "result")] == ["error 429", "error 503", "ok"]
    assert client.calls_made == 3                      # every attempt counts against the cap


@pytest.mark.parametrize("error, kind", [
    (APIError(429), QuotaExhausted),
    (APIError(500), LLMUnavailable),
    (httpx.ConnectError("down"), LLMUnavailable),
])
def test_persistent_failure_degrades(tmp_path: Path, error: Exception, kind: type) -> None:
    client = make(tmp_path, [error] * 4)
    with pytest.raises(kind):
        client.generate("monitor", "p")
    assert len(client.transport.requests) == 4         # 1 try + max_backoff_retries


@pytest.mark.parametrize("error", [
    APIError(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel"),
    APIError(400, "bad request"),
    ValueError("unexpected"),
])
def test_no_retry_when_it_cannot_help(tmp_path: Path, error: Exception) -> None:
    client = make(tmp_path, [error])
    with pytest.raises(LLMUnavailable):
        client.generate("monitor", "p")
    assert len(client.transport.requests) == 1


def test_error_text_never_reaches_the_caller_or_log(tmp_path: Path) -> None:
    client = make(tmp_path, [APIError(403, "key SECRET-VALUE-123 rejected")])
    with pytest.raises(LLMUnavailable) as caught:
        client.generate("monitor", "p")
    assert "SECRET-VALUE-123" not in str(caught.value) and caught.value.__cause__ is None
    assert "SECRET-VALUE-123" not in client.call_log_path.read_text(encoding="utf-8")


def test_budget_counts_cache_hits_too(tmp_path: Path) -> None:
    client = make(tmp_path, ["a"])
    budget = Budget(max_calls=2)
    client.generate("monitor", "p", budget=budget)
    client.generate("monitor", "p", budget=budget)
    with pytest.raises(BudgetExceeded):
        client.generate("monitor", "p", budget=budget)
    assert budget.used == 2


def test_run_limit(tmp_path: Path) -> None:
    client = make(tmp_path, ["a"], max_calls=1)
    client.generate("monitor", "1")
    with pytest.raises(QuotaExhausted, match="run limit"):
        client.generate("monitor", "2")


def test_offline_provider_uses_only_the_cache(tmp_path: Path) -> None:
    cfg = config()
    cfg["llm"]["provider"] = "offline"
    with pytest.raises(LLMUnavailable, match="offline"):
        LLMClient(cfg, root=tmp_path).generate("monitor", "p")


def test_missing_key_is_a_clean_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import dotenv

    from src import llm
    monkeypatch.undo()                                  # restore the real gemini_transport
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)   # never read .env in tests
    monkeypatch.setattr(llm, "log_event", lambda *a, **k: None)
    with pytest.raises(LLMUnavailable, match="GEMINI_API_KEY is not set"):
        LLMClient(config(), root=tmp_path).generate("monitor", "p")


def test_threads_never_exceed_the_daily_cap(tmp_path: Path) -> None:
    cfg = config(daily_cap=5, rpm=100)
    client = make(tmp_path, lambda request: "ok", cfg=cfg)
    refused: list[Exception] = []

    def call(number: int) -> None:
        try:
            client.generate("monitor", f"p{number}")
        except QuotaExhausted as exc:
            refused.append(exc)

    threads = [threading.Thread(target=call, args=(n,)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(client.transport.requests) == 5 and len(refused) == 7
