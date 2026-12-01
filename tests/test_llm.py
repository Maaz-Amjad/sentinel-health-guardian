"""src/llm.py with a fake transport and a fake clock."""

import json
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from pydantic import BaseModel

from src import ROOT, load_config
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
    # no gap unless a test asks for one, so each limit is tested on its own
    full["llm"]["limits"][MODEL].update({"min_interval_seconds": 0, **limits})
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


def test_offline_attempts_are_not_logged_or_counted(tmp_path: Path) -> None:
    """Nothing is sent in offline mode, so nothing may count against the daily cap or rate limits."""
    cfg = config()
    cfg["llm"]["provider"] = "offline"
    client = LLMClient(cfg, root=tmp_path)
    for _ in range(3):
        with pytest.raises(LLMUnavailable, match="offline"):
            client.generate("monitor", "p")
    assert client.calls_made == 0 and not client.call_log_path.exists()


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
    monkeypatch.delenv("SENTINEL_OFFLINE", raising=False)    # whatever the caller exported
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


def test_two_real_processes_share_the_daily_cap(tmp_path: Path) -> None:
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from src import load_config\n"
        "from src.llm import FakeTransport, LLMClient, QuotaExhausted\n"
        "cfg = load_config()\n"
        f"cfg['llm']['limits']['{MODEL}'].update(daily_cap=20, rpm=1000, min_interval_seconds=0)\n"
        "client = LLMClient(cfg, root=Path(sys.argv[1]), transport=FakeTransport(lambda r: 'ok'))\n"
        "for n in range(30):\n"
        "    try:\n"
        "        client.generate('monitor', f'{sys.argv[2]}-{n}')\n"
        "    except QuotaExhausted:\n"
        "        pass\n"
        "print(client.calls_made)\n"
    )
    processes = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path), name], cwd=ROOT,
                                  stdout=subprocess.PIPE, text=True) for name in ("a", "b")]
    made = [int(p.communicate(timeout=120)[0].strip()) for p in processes]
    assert sum(made) == 20 and all(p.returncode == 0 for p in processes)
    assert make(tmp_path, []).calls_made == 0
    log = (tmp_path / "artifacts" / "llm_calls.jsonl").read_text(encoding="utf-8")
    assert log.count('"type": "request"') == 20


def test_calls_are_spaced_out_across_processes(tmp_path: Path) -> None:
    cfg = config(min_interval_seconds=6)
    clock = Clock()
    make(tmp_path, ["a"], clock, cfg).generate("monitor", "1")
    other = make(tmp_path, ["b", "c"], clock, cfg)     # same call log
    other.generate("monitor", "2")
    other.generate("monitor", "3")
    assert clock.sleeps == pytest.approx([6, 6])
    other.generate("monitor", "3")                     # cache hits never wait
    clock.time += timedelta(seconds=30)
    assert len(clock.sleeps) == 2


def test_retries_also_wait_between_calls(tmp_path: Path) -> None:
    clock = Clock()
    client = make(tmp_path, [APIError(429), "ok"], clock, config(min_interval_seconds=60))
    client.generate("monitor", "p")
    requests = [datetime.fromisoformat(r["ts"]) for r in log_rows(client, "request")]
    assert (requests[1] - requests[0]).total_seconds() >= 60


def test_configured_pace_stays_well_under_googles_limit() -> None:
    for model, limits in load_config()["llm"]["limits"].items():
        assert 60 / limits["min_interval_seconds"] <= 0.7 * limits["rpm"], model


def test_offline_mode_answers_from_the_gemini_cache(tmp_path: Path) -> None:
    make(tmp_path, ["answer"]).generate("monitor", "p")
    cfg = config()
    cfg["llm"]["provider"] = "offline"
    assert LLMClient(cfg, root=tmp_path).generate("monitor", "p").text == "answer"


@pytest.mark.parametrize("error", [httpx2.ConnectError("down"), httpx2.ReadTimeout("slow")])
def test_the_sdk_network_errors_are_retried(tmp_path: Path, error: Exception) -> None:
    client = make(tmp_path, [error, "ok"])
    assert client.generate("monitor", "p").text == "ok"


def test_backoff_delay_doubles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.llm.random.random", lambda: 0.5)
    clock = Clock()
    make(tmp_path, [APIError(503)] * 3 + ["ok"], clock).generate("monitor", "p")
    assert clock.sleeps == [2.0, 4.0, 8.0]


def test_error_text_never_reaches_the_event_log(tmp_path: Path) -> None:
    client = make(tmp_path, [APIError(403, "key SECRET-VALUE-123 rejected")])
    with pytest.raises(LLMUnavailable):
        client.generate("monitor", "p")
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert "llm_failed" in events and "SECRET-VALUE-123" not in events


def test_unwritable_call_log_refuses_the_call(tmp_path: Path) -> None:
    (tmp_path / "artifacts").write_text("a file where the folder should be", encoding="utf-8")
    client = make(tmp_path, ["ok"])
    with pytest.raises(LLMUnavailable):
        client.generate("monitor", "p")
    assert client.transport.requests == []             # cannot count it, so do not make it


def test_unwritable_cache_still_returns_the_answer(tmp_path: Path) -> None:
    client = make(tmp_path, ["ok"])
    client.cache_path.mkdir(parents=True)
    assert client.generate("monitor", "p").text == "ok"


def test_damaged_files_do_not_crash(tmp_path: Path) -> None:
    client = make(tmp_path, ["ok"])
    client.cache_path.parent.mkdir(parents=True)
    client.cache_path.write_bytes(b'{"key": "k", "response": "caf\xc3')
    client.call_log_path.write_bytes(b'5\n{"type": "request", "model": "' + MODEL.encode() + b'"}\n[1]\n')
    assert make(tmp_path, ["ok"]).generate("monitor", "p").text == "ok"


def test_lone_surrogates_do_not_crash(tmp_path: Path) -> None:
    client = make(tmp_path, ["answer \ud800"])
    assert client.generate("monitor", "p \ud800", system="s \udfff").text.startswith("answer")


def test_torn_line_does_not_hide_the_next_call(tmp_path: Path) -> None:
    cfg = config(daily_cap=1)
    client = make(tmp_path, ["a", "b"], cfg=cfg)
    for path in (client.call_log_path, client.cache_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"type": "requ', encoding="utf-8")
    client.generate("monitor", "1")
    assert client.calls_today(MODEL) == 1
    with pytest.raises(QuotaExhausted):
        client.generate("monitor", "2")
    assert make(tmp_path, [], cfg=cfg).generate("monitor", "1").cached


def test_run_limit_holds_across_threads(tmp_path: Path) -> None:
    client = make(tmp_path, lambda request: "ok", cfg=config(rpm=100), max_calls=1)

    def call(number: int) -> None:
        try:
            client.generate("monitor", f"p{number}")
        except QuotaExhausted:
            pass

    threads = [threading.Thread(target=call, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(client.transport.requests) == 1


def test_first_cached_answer_wins(tmp_path: Path) -> None:
    other = make(tmp_path, ["first"])

    def slow(request) -> str:
        other.generate("monitor", "p")                 # another process answers meanwhile
        return "second"

    client = make(tmp_path, slow)
    assert client.generate("monitor", "p").text == "first"
    assert make(tmp_path, []).generate("monitor", "p").text == "first"
