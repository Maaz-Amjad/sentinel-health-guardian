"""No test may reach a real model or write logs into the project. Also shared builders."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from src import ROOT, llm, load_config
from src.data import build_baseline, build_runtime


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


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class BagEmbedder:
    """Words hashed into 64 buckets. Cheap and deterministic; real retrieval is tested elsewhere."""

    def encode(self, texts):
        out = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, sum(map(ord, word)) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@dataclass
class World:
    root: Path
    config: dict[str, Any]
    db: Path

    @property
    def runtime(self) -> Path:
        return self.root / self.config["data"]["runtime_db"]


@pytest.fixture(scope="session")
def baseline_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_baseline(tmp_path_factory.mktemp("baseline") / "baseline.db")


@pytest.fixture
def world(tmp_path: Path, baseline_db: Path) -> Callable[[str | None], World]:
    """world("D06") -> a project root whose active database is that scenario (None: healthy)."""
    def make(scenario_id: str | None = None) -> World:
        config = load_config()
        config["data"]["source"] = "scenario"
        data = config["data"]
        if scenario_id is None:
            (tmp_path / data["scenario_db"]).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / data["scenario_db"]).write_bytes(baseline_db.read_bytes())
        else:
            build_runtime(scenario_id, baseline_db, tmp_path / data["runtime_db"])
        return World(tmp_path, config, tmp_path / (data["runtime_db"] if scenario_id else data["scenario_db"]))

    return make


@pytest.fixture(scope="session")
def knowledge() -> Any:
    from src.kb import KnowledgeBase

    config = load_config()
    return KnowledgeBase(ROOT / "kb", set(config["policy"]["commands"]), BagEmbedder())
