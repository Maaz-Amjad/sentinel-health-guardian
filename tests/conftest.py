"""No test may reach a real model or write logs into the project."""

from pathlib import Path

import pytest

from src import llm, observability


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse(request: llm.Request) -> str:
        raise AssertionError("a test tried to call the real Gemini API")

    monkeypatch.setattr(llm, "gemini_transport", refuse)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    real_log_event = observability.log_event

    def log_to_tmp(event: str, level: str = "info", path: Path | None = None, **fields):
        return real_log_event(event, level, path or tmp_path / "events.jsonl", **fields)

    monkeypatch.setattr(llm, "log_event", log_to_tmp)
