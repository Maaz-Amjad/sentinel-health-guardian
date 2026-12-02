"""LangSmith tracing, off unless observability.langsmith is true in config.yaml.

Setup reads LANGSMITH_API_KEY and LANGSMITH_PROJECT from the environment (.env). With tracing off
nothing is sent anywhere. With it on, prompts, SQL and tool results go to LangSmith, but never
approval tokens or keys: inputs and outputs pass through redaction first.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from src import ROOT, load_config

DEFAULT_PROJECT = "sentinel-health-guardian"
SECRET = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|lsv2_(?:pt|sk)_[0-9A-Za-z_]{20,}|\b\d{9,}\.[0-9a-f]{16}\.[0-9a-f]{64}\b")
SECRET_KEYS = re.compile(r"token|api[-_]?key|secret|authorization|approver", re.IGNORECASE)
MAX_TEXT = 6000


def redact(value: Any, depth: int = 0) -> Any:
    """A copy of value that is safe to send: secrets removed, long text and big lists cut."""
    if isinstance(value, str):
        return SECRET.sub("[redacted]", value)[:MAX_TEXT]
    if isinstance(value, dict) and depth < 6:
        return {str(k): "[redacted]" if SECRET_KEYS.search(str(k)) and v else redact(v, depth + 1)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)) and depth < 6:
        return [redact(v, depth + 1) for v in list(value)[:40]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact(repr(value), depth + 1) if depth < 6 else "[object]"


def enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true"


def setup(config: dict[str, Any] | None = None, env_file: Path | None = None) -> bool:
    """Turn tracing on or off from the config. Returns True if it is on."""
    config = config or load_config()
    if not config["observability"]["langsmith"]:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False
    from dotenv import load_dotenv

    load_dotenv(env_file or ROOT / ".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"       # no key: stay off rather than fail
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)
    return True


def traced(name: str, run_type: str = "chain", inputs: Callable[..., dict[str, Any]] | None = None
           ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: record the call as a LangSmith run when tracing is on, otherwise do nothing."""
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        from langsmith import traceable

        return traceable(name=name, run_type=run_type,
                         process_inputs=(lambda raw: redact(inputs(**raw) if inputs else raw)),
                         process_outputs=lambda out: redact(out if isinstance(out, dict) else {"output": out}))(function)

    return decorate


@contextmanager
def span(name: str, run_type: str = "tool", inputs: dict[str, Any] | None = None) -> Iterator[Any]:
    """A run around a block. `with span(...) as run: ...; run.end(outputs=...)`; run is None when off."""
    if not enabled():
        with nullcontext():
            yield None
        return
    from langsmith import trace

    with trace(name=name, run_type=run_type, inputs=redact(inputs or {})) as run:
        yield run
