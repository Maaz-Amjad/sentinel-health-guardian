"""No test may reach a real model or write logs into the project."""

from pathlib import Path

import pytest

from src import llm


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse(request: llm.Request) -> str:
        raise AssertionError("a test tried to call the real Gemini API")

    monkeypatch.setattr(llm, "gemini_transport", refuse)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # subprocesses started by tests (the MCP server) must not reach the API either
    monkeypatch.setenv("SENTINEL_OFFLINE", "1")
    # every default-path log line, here and in subprocesses, goes to the test's folder
    monkeypatch.setenv("SENTINEL_LOG_PATH", str(tmp_path / "events.jsonl"))
