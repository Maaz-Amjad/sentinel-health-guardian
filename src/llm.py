"""The only way to call a language model in this project.

Cache (JSONL) -> per-incident budget -> daily cap and rate limit (shared by all processes
through the call log) -> provider, with exponential backoff.

Every failure raises a subclass of LLMUnavailable, so callers can fall back to a rule-based
answer. Tests and the offline demo use no network: pass `transport=FakeTransport(...)`, or set
llm.provider to "offline" (cache only).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import httpx2
from pydantic import BaseModel, ValidationError

from src import ROOT, load_config
from src.observability import log_event
from src.tracing import traced

QUOTA_DAY = ZoneInfo("America/Los_Angeles")   # free-tier daily quotas reset at midnight Pacific
RETRYABLE_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 60_000
# google-genai uses httpx2 by default; its errors are not httpx errors
NETWORK_ERRORS = (httpx.TransportError, httpx2.TransportError)


class LLMUnavailable(RuntimeError):
    """No model answer can be had. Callers degrade; they never crash or loop."""


class QuotaExhausted(LLMUnavailable):
    """Our daily cap or Google's quota is used up."""


class BudgetExceeded(LLMUnavailable):
    """This incident or chat message has used its calls."""


class InvalidResponse(LLMUnavailable):
    """The model answered, but not in the required form. Not cached."""


@dataclass
class Budget:
    """Calls allowed for one incident or chat message. Cache hits count too, so replaying
    cached answers spends the budget the same way as the first run."""

    max_calls: int
    used: int = 0

    def take(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"call budget of {self.max_calls} used")
        self.used += 1


@dataclass(frozen=True)
class Request:
    model: str
    system: str
    prompt: str
    schema: type[BaseModel] | None
    temperature: float
    max_output_tokens: int
    seed: int


Transport = Callable[[Request], str]


class FakeTransport:
    """For tests and demos. Each outcome is a response string or an exception to raise; a
    callable instead of a list answers from the request."""

    def __init__(self, outcomes: list[str | Exception] | Callable[[Request], str]) -> None:
        self.outcomes = outcomes
        self.requests: list[Request] = []

    def __call__(self, request: Request) -> str:
        self.requests.append(request)
        if callable(self.outcomes):
            return self.outcomes(request)
        if not self.outcomes:
            raise AssertionError("FakeTransport has no response left")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def gemini_transport(request: Request) -> str:
    """One Gemini API call. The key is read from the environment or .env and never returned."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMUnavailable("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    config = types.GenerateContentConfig(
        system_instruction=request.system or None,
        temperature=request.temperature,
        seed=request.seed,
        max_output_tokens=request.max_output_tokens,
        response_mime_type="application/json" if request.schema else "text/plain",
        response_schema=request.schema,
    )
    response = client.models.generate_content(model=request.model, contents=request.prompt, config=config)
    return response.text or ""


def offline_transport(request: Request) -> str:
    raise LLMUnavailable("offline mode: answer not in cache")


def estimate_tokens(request: Request) -> int:
    """Rough upper estimate for the tokens-per-minute limit: 3 characters per token."""
    return (len(request.system) + len(request.prompt)) // 3 + 1


@contextmanager
def file_lock(path: Path, timeout: float = 30.0) -> Iterator[None]:
    """Exclusive lock between processes and threads. The OS frees it if a process dies."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle_file = open(path, "a+b")
    except OSError:
        raise LLMUnavailable("could not open the call log lock") from None
    with handle_file as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise LLMUnavailable("could not lock the call log")
                time.sleep(0.02)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of a JSONL file. Lines damaged by a crash are skipped."""
    if not path.is_file():
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one row. A torn last line is closed first, so the new row stays readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8", errors="replace")
    with open(path, "a+b") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)


def _clean_text(text: str) -> str:
    """Replace characters that cannot be encoded (lone surrogates)."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _error_code(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


@dataclass(frozen=True)
class Reply:
    text: str
    cached: bool
    model: str


class LLMClient:
    """Model per role, limits per model, one cache and one call log."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        root: Path = ROOT,
        transport: Transport | None = None,
        max_calls: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        full = config or load_config()
        llm = full["llm"]
        self.seed: int = full["seed"]
        # SENTINEL_OFFLINE=1 forces cache only, whatever the config says (tests, demos)
        self.provider: str = "offline" if os.environ.get("SENTINEL_OFFLINE") == "1" else llm["provider"]
        self.models: dict[str, str] = llm["models"]
        self.limits: dict[str, dict[str, int]] = llm["limits"]
        self.temperature: float = llm["temperature"]
        self.max_output_tokens: int = llm["max_output_tokens"]
        self.max_backoff_retries: int = llm["max_backoff_retries"]
        self.cache_path = root / llm["cache_path"]
        self.call_log_path = root / llm["call_log_path"]
        self.lock_path = self.call_log_path.with_suffix(".lock")
        if transport is None:
            if self.provider == "gemini":
                transport = gemini_transport
            elif self.provider == "offline":
                transport = offline_transport
            else:
                raise ValueError(f"unknown llm.provider: {self.provider!r}")
        self.transport = transport
        self.max_calls = max_calls          # limit on real calls by this client (benchmarks: --limit)
        self.sleep = sleep
        self.now = now
        self.calls_made = 0                 # real API attempts, retries included
        self.cache_hits = 0
        self._cache: dict[str, str] = {}
        self._load_cache()

    # ---- cache ---------------------------------------------------------------
    def _load_cache(self) -> None:
        try:
            rows: dict[str, str] = {}
            for row in _read_jsonl(self.cache_path):
                if isinstance(row.get("key"), str) and isinstance(row.get("response"), str):
                    rows.setdefault(row["key"], row["response"])      # the first answer wins
            self._cache.update(rows)
        except OSError:
            log_event("llm_cache_unreadable", "warning")

    def cache_key(self, request: Request) -> str:
        # offline mode replays what the Gemini provider cached
        provider = "gemini" if self.provider == "offline" else self.provider
        parts = [provider, request.model, request.temperature, request.max_output_tokens,
                 request.seed, request.system, request.prompt,
                 request.schema.model_json_schema() if request.schema else None]
        payload = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ---- limits --------------------------------------------------------------
    def _requests_of(self, model: str) -> list[tuple[datetime, int]]:
        found = []
        for row in _read_jsonl(self.call_log_path):
            if row.get("type") == "request" and row.get("model") == model:
                try:
                    found.append((datetime.fromisoformat(row["ts"]), int(row["tokens"])))
                except (KeyError, TypeError, ValueError):
                    continue
        return found

    def calls_today(self, model: str) -> int:
        """Real calls to this model in the current quota day, from all processes."""
        today = self.now().astimezone(QUOTA_DAY).date()
        return sum(ts.astimezone(QUOTA_DAY).date() == today for ts, _ in self._requests_of(model))

    def _reserve(self, request: Request, role: str) -> str:
        """Wait for a rate-limit slot and write the call to the log before making it."""
        limits = self.limits[request.model]
        tokens = estimate_tokens(request)
        if tokens > limits["tpm"]:
            raise LLMUnavailable(f"prompt is larger than the per-minute token limit of {request.model}")
        while True:
            with file_lock(self.lock_path):
                if self.max_calls is not None and self.calls_made >= self.max_calls:
                    raise QuotaExhausted(f"run limit of {self.max_calls} real calls reached")
                if self.calls_today(request.model) >= limits["daily_cap"]:
                    raise QuotaExhausted(f"daily cap of {limits['daily_cap']} reached for {request.model}")
                now = self.now()
                made = self._requests_of(request.model)
                recent = sorted((ts, n) for ts, n in made if now - ts < timedelta(seconds=60))
                # a fixed gap between calls: bursts up to the limit get 429s
                gap = 0.0
                if made:
                    since_last = (now - max(ts for ts, _ in made)).total_seconds()
                    gap = limits.get("min_interval_seconds", 0) - since_last
                fits = len(recent) < limits["rpm"] and sum(n for _, n in recent) + tokens <= limits["tpm"]
                if fits and gap <= 0:
                    call_id = uuid.uuid4().hex
                    _append_jsonl(self.call_log_path, {
                        "type": "request", "id": call_id, "ts": now.isoformat(),
                        "model": request.model, "role": role, "tokens": tokens,
                    })
                    self.calls_made += 1
                    return call_id
                window = 0.0 if fits else 60 - (now - recent[0][0]).total_seconds()
                wait = max(0.1, window, gap)
            self.sleep(wait)

    def _record(self, call_id: str, status: str) -> None:
        """Note how a call ended. The call is already counted, so a failure here is ignored."""
        try:
            with file_lock(self.lock_path):
                _append_jsonl(self.call_log_path, {"type": "result", "id": call_id, "status": status})
        except (OSError, LLMUnavailable):
            log_event("llm_log_unwritable", "warning")

    # ---- calling -------------------------------------------------------------
    def _call(self, request: Request, role: str) -> str:
        if self.transport is offline_transport:       # nothing is sent, so nothing is logged or counted
            raise LLMUnavailable("offline mode: answer not in cache")
        attempts = self.max_backoff_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                call_id = self._reserve(request, role)
            except OSError:
                # a call that cannot be counted is not made
                raise LLMUnavailable("the call log cannot be used") from None
            try:
                text = self.transport(request)
            except LLMUnavailable:
                self._record(call_id, "unavailable")
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                code = _error_code(exc)
                label = f"error {code or type(exc).__name__}"
                self._record(call_id, label)
                message = str(exc).lower()
                if code == 429 and ("perday" in message or "per day" in message):
                    raise QuotaExhausted(f"Google daily quota used for {request.model}") from None
                transient = code in RETRYABLE_CODES or isinstance(exc, NETWORK_ERRORS)
                if not transient or attempt == attempts:
                    log_event("llm_failed", "error", role=role, model=request.model, error=label)
                    kind = QuotaExhausted if code == 429 else LLMUnavailable
                    raise kind(f"{request.model} failed after {attempt} attempt(s): {label}") from None
                self.sleep(2 ** attempt * (0.5 + random.random()))
            else:
                self._record(call_id, "ok")
                return text
        raise AssertionError("unreachable")

    @traced("llm.generate", "llm", inputs=lambda **kw: {
        "role": kw.get("role"), "system": kw.get("system"), "prompt": kw.get("prompt"),
        "schema": getattr(kw.get("schema"), "__name__", None)})
    def generate(self, role: str, prompt: str, system: str = "",
                 schema: type[BaseModel] | None = None, budget: Budget | None = None) -> Reply:
        """Answer from cache when possible. Empty or schema-invalid answers are never cached."""
        request = Request(self.models[role], _clean_text(system), _clean_text(prompt), schema,
                          self.temperature, self.max_output_tokens, self.seed)
        if budget is not None:
            budget.take()
        key = self.cache_key(request)
        if key not in self._cache:
            self._load_cache()            # another process may have answered it
        if key in self._cache:
            self.cache_hits += 1
            log_event("llm_cache_hit", role=role, model=request.model)
            return Reply(self._cache[key], True, request.model)

        text = _clean_text(self._call(request, role))
        if not text.strip():
            raise InvalidResponse("empty response")
        if schema is not None:
            try:
                schema.model_validate_json(text)
            except ValidationError as exc:
                log_event("llm_invalid_response", "warning", role=role, model=request.model)
                raise InvalidResponse(f"response does not match {schema.__name__}") from exc
        text = self._store(key, text, request.model, role)
        log_event("llm_call", role=role, model=request.model)
        return Reply(text, False, request.model)

    def _store(self, key: str, text: str, model: str, role: str) -> str:
        """Cache the answer. If another process cached this request first, return its answer,
        so one prompt never has two answers."""
        try:
            with file_lock(self.lock_path):
                self._load_cache()
                if key not in self._cache:
                    _append_jsonl(self.cache_path,
                                  {"key": key, "model": model, "role": role, "response": text})
        except (OSError, LLMUnavailable):
            log_event("llm_cache_unwritable", "warning")
        return self._cache.setdefault(key, text)

    def stats(self) -> dict[str, int]:
        """For benchmark reports: real API calls against cache hits."""
        return {"api_calls": self.calls_made, "cache_hits": self.cache_hits}
