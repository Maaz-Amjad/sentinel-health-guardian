"""Structured JSON logs with a request ID and incident ID. Secrets are redacted."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import ROOT, load_config

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_incident_id: ContextVar[str | None] = ContextVar("incident_id", default=None)
SECRET = re.compile(
    r"AIza[0-9A-Za-z_\-]{30,}|\bAQ\.[0-9A-Za-z_\-]{30,}|lsv2_(?:pt|sk)_[0-9A-Za-z_]{20,}|\bhf_[0-9A-Za-z]{30,}"
)
SECRET_FIELD = re.compile(r"api[-_]?key|approver[-_]?key|secret|token$|authorization", re.IGNORECASE)


@contextmanager
def log_context(request_id: str | None = None, incident_id: str | None = None) -> Iterator[str]:
    """Attach IDs to every event logged inside the block. Yields the request ID."""
    request = request_id or _request_id.get() or uuid.uuid4().hex
    tokens = (_request_id.set(request), _incident_id.set(incident_id or _incident_id.get()))
    try:
        yield request
    finally:
        _request_id.reset(tokens[0])
        _incident_id.reset(tokens[1])


def _clean(name: str, value: Any) -> Any:
    if SECRET_FIELD.search(name) and value:
        return "[redacted]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _clean(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(name, v) for v in value]
    # strings, and anything else (exceptions, paths) as text so that it is redacted too
    text = str(value).encode("utf-8", errors="replace").decode("utf-8")
    return SECRET.sub("[redacted]", text)


def log_event(event: str, level: str = "info", path: Path | None = None, **fields: Any) -> dict[str, Any]:
    """Append one JSON line. A logging failure never breaks the caller."""
    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": level,
        "event": _clean("event", event),
        "request_id": _request_id.get(),
        "incident_id": _incident_id.get(),
        **{k: _clean(k, v) for k, v in fields.items()},
    }
    try:
        override = os.environ.get("SENTINEL_LOG_PATH")
        target = path or Path(override or ROOT / load_config()["observability"]["log_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, UnicodeError, ValueError, TypeError):
        pass
    return row
