"""A crew run is exactly one model call through src.llm, in every outcome."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from src import load_config
from src.agents import DATA_INTELLIGENCE, run_role
from src.llm import Budget, BudgetExceeded, FakeTransport, InvalidResponse, LLMClient, LLMUnavailable


class Answer(BaseModel):
    value: str


def make(tmp_path: Path, outcomes: list) -> LLMClient:
    cfg = load_config()
    cfg["llm"]["max_backoff_retries"] = 0
    return LLMClient(cfg, root=tmp_path, transport=FakeTransport(outcomes))


def run(client: LLMClient, **kwargs):
    return run_role(DATA_INTELLIGENCE, "How many servers? Schema: {servers}", "A JSON object",
                    client, schema=Answer, **kwargs)


def test_one_call_with_role_and_task(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    client = make(tmp_path, ['{"value": "x"}'])
    assert run(client).text == '{"value": "x"}'
    assert len(client.transport.requests) == 1
    request = client.transport.requests[0]
    assert "Data Intelligence Agent" in request.system
    assert "How many servers? Schema: {servers}" in request.prompt and request.schema is Answer
    assert capsys.readouterr().out == ""


def test_same_task_is_a_cache_hit(tmp_path: Path) -> None:
    client = make(tmp_path, ['{"value": "x"}'])
    run(client)
    assert run(client).cached and client.stats() == {"api_calls": 1, "cache_hits": 1}


@pytest.mark.parametrize("outcome, kind", [
    ("not json", InvalidResponse),
    ("", InvalidResponse),
    (ValueError("provider broke"), LLMUnavailable),
])
def test_failures_surface_after_one_call(tmp_path: Path, outcome, kind: type) -> None:
    client = make(tmp_path, [outcome])
    with pytest.raises(kind):
        run(client)
    assert len(client.transport.requests) == 1


def test_budget_is_applied(tmp_path: Path) -> None:
    client = make(tmp_path, [])
    with pytest.raises(BudgetExceeded):
        run(client, budget=Budget(max_calls=0))
    assert client.transport.requests == []
