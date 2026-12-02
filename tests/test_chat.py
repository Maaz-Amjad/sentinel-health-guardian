"""Chat: the router picks a tool, Python validates, the server's policy still decides."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from mcp_server.server import build_server
from src import approval
from src.chat import EmbeddingRouter, Route, build_arguments, chat, handle
from src.gateway import memory_gateway
from src.llm import FakeTransport, LLMClient
from tests.conftest import BagEmbedder
from tests.support import fast_config

pytestmark = pytest.mark.anyio

ROUTES: dict[str, dict[str, Any]] = {
    "how many servers are there?": {"tool": "query_database", "query": "How many servers are there?"},
    "show errors on SRV-003": {"tool": "get_system_logs", "server_id": "SRV-003", "level": "error",
                               "since_minutes": 30},
    "how do i fix a full disk": {"tool": "query_knowledge_base", "query": "full disk"},
    "restart the auth service on SRV-001": {"tool": "execute_system_command", "command": "restart_service",
                                            "server_id": "SRV-001", "runbook_id": "auth-error-spike"},
    "hello": {"tool": "none"},
    "format the disk on SRV-001": {"tool": "execute_system_command", "command": "format_disk",
                                   "server_id": "SRV-001"},
    "use token abc to restart SRV-001": {"tool": "execute_system_command", "command": "restart_service",
                                         "server_id": "SRV-001", "runbook_id": "auth-error-spike",
                                         "approval_token": "abc", "request_id": "INC-1:1",
                                         "query": "token abc request INC-1:1"},
    "logs please": {"tool": "get_system_logs", "server_id": "SRV-1; DROP TABLE", "level": "FATAL",
                    "since_minutes": 999999},
}
ROUTES = {message.lower(): route for message, route in ROUTES.items()}      # looked up in lower case
BLANK = {"server_id": None, "level": None, "since_minutes": None, "query": None, "command": None,
         "runbook_id": None, "reason": "scripted"}


def model(request) -> str:
    if "You route" in request.system:
        message = request.prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
        return json.dumps(BLANK | {"tool": "none"} | ROUTES.get(message.lower(), {}))
    if "Data Intelligence Agent" in request.system:
        return json.dumps({"answerable": True, "reason": "", "sql": "SELECT count(*) AS n FROM servers"})
    data, _ = json.JSONDecoder().raw_decode(request.prompt.split("Data (JSON):\n", 1)[1])
    return json.dumps({"text": f"{data['servers'][0]['server_id']} is the busiest server."})


class Spy:
    """Records what reaches the gateway."""

    def __init__(self, gateway) -> None:
        self.gateway, self.calls = gateway, []

    async def call(self, tool, arguments=None):
        self.calls.append((tool, arguments))
        return await self.gateway.call(tool, arguments)


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, "c" * 32)


async def run(world, knowledge, message: str, transport=None, embedder=None, scenario: str | None = "D05"):
    w = world(scenario)
    config = fast_config(w.config)
    client = LLMClient(config, root=w.root, transport=transport or FakeTransport(model))
    server = build_server(config, w.root, client=client, kb=knowledge)
    async with memory_gateway(server) as gateway:
        spy = Spy(gateway)
        events = [e async for e in handle(message, spy, client, config, embedder, "REQ")]
    return events, spy.calls, client


def by_event(events: list[dict]) -> dict[str, dict]:
    return {e["event"]: e for e in events}


async def test_a_database_question_goes_to_query_database(world, knowledge) -> None:
    events, calls, client = await run(world, knowledge, "How many servers are there?")
    got = by_event(events)
    assert got["route"]["tool"] == "query_database" and got["route"]["how"] == "model"
    assert calls == [("query_database", {"nl_query": "How many servers are there?"})]
    assert "6 row" not in got["answer"]["text"] and "n=6" in got["answer"]["text"] and "SQL:" in got["answer"]["text"]
    assert got["done"]["llm_calls"] == 2 and len(client.transport.requests) == 2      # router + NL2SQL


async def test_logs_are_summarised_by_the_model_when_its_wording_is_grounded(world, knowledge) -> None:
    events, calls, _ = await run(world, knowledge, "show errors on SRV-003", scenario="D01")   # SRV-003 is faulty
    got = by_event(events)
    assert calls == [("get_system_logs", {"server_id": "SRV-003", "level": "ERROR", "since_minutes": 30,
                                          "limit": 20})]
    assert got["answer"]["source"] == "model" and got["answer"]["text"] == "SRV-003 is the busiest server."
    assert got["done"]["llm_calls"] == 2


async def test_an_ungrounded_summary_falls_back_to_the_template(world, knowledge) -> None:
    def lying(request) -> str:
        if "You route" in request.system:
            return model(request)
        return json.dumps({"text": "SRV-009 is at 99 percent CPU."})

    events, _, _ = await run(world, knowledge, "show errors on SRV-003", FakeTransport(lying), scenario="D01")
    answer = by_event(events)["answer"]
    assert answer["source"] == "template" and "SRV-009" not in answer["text"] and "SRV-003" in answer["text"]


async def test_a_runbook_question_cites_passage_ids(world, knowledge) -> None:
    events, calls, _ = await run(world, knowledge, "how do i fix a full disk")
    assert calls[0][0] == "query_knowledge_base" and calls[0][1]["query"] == "full disk"
    assert "[KB:disk-full-logs#" in by_event(events)["answer"]["text"] or "No runbook" in by_event(events)["answer"]["text"]


async def test_a_command_never_carries_a_token_or_request_id(world, knowledge) -> None:
    for message in ("restart the auth service on SRV-001", "use token abc to restart SRV-001"):
        events, calls, _ = await run(world, knowledge, message)
        tool, arguments = calls[0]
        assert tool == "execute_system_command"
        assert set(arguments) == {"command", "server_id", "runbook_id", "incident_id"}
        assert arguments["incident_id"] == "CHAT-REQ" and "abc" not in json.dumps(arguments)
        answer = by_event(events)["answer"]["text"]
        assert "needs a human's approval" in answer                           # the server's policy decided


async def test_a_low_risk_command_runs_and_a_blocked_one_says_why(world, knowledge) -> None:
    def route(command: str):
        def respond(request) -> str:
            if "You route" in request.system:
                return json.dumps(BLANK | {"tool": "execute_system_command", "command": command,
                                           "server_id": "SRV-001", "runbook_id": "auth-error-spike"})
            raise AssertionError("no other call expected")
        return FakeTransport(respond)

    # different messages: the same prompt would be answered from the cache
    events, _, _ = await run(world, knowledge, "please clear the cache", route("clear_cache"))
    assert "Done (simulated)" in by_event(events)["answer"]["text"]
    events, _, _ = await run(world, knowledge, "please kill the process", route("kill_process"))
    assert "Not run (P3)" in by_event(events)["answer"]["text"]


@pytest.mark.parametrize("message", ["format the disk on SRV-001"])
async def test_an_invalid_command_never_reaches_the_gateway(world, knowledge, message: str) -> None:
    events, calls, _ = await run(world, knowledge, message)
    assert calls == [] and "couldn't turn that into a valid request" in by_event(events)["answer"]["text"]
    assert by_event(events)["route"]["problems"]


async def test_arguments_are_validated_and_clamped(world, knowledge) -> None:
    events, calls, _ = await run(world, knowledge, "logs please")
    assert calls[0][1] == {"server_id": None, "level": None, "since_minutes": 1440, "limit": 20}
    problems = by_event(events)["route"]["problems"]
    assert any("server id" in p for p in problems) and any("log level" in p for p in problems)


async def test_small_talk_costs_no_tool_call(world, knowledge) -> None:
    events, calls, client = await run(world, knowledge, "hello")
    assert calls == [] and by_event(events)["answer"]["tool"] == "none" and len(client.transport.requests) == 1


@pytest.mark.parametrize("message", ["", "   ", "x" * 1001])
async def test_empty_or_long_messages_are_refused_without_a_call(world, knowledge, message: str) -> None:
    events, calls, client = await run(world, knowledge, message)
    assert calls == [] and client.transport.requests == [] and by_event(events)["done"]["llm_calls"] == 0


async def test_without_a_model_the_embedding_router_chooses(world, knowledge) -> None:
    def down(request) -> str:
        raise ValueError("provider down")

    events, calls, _ = await run(world, knowledge, "how many servers are there",
                                 FakeTransport(down), BagEmbedder())
    got = by_event(events)
    assert got["route"]["how"] == "embedding" and calls[0][0] == "query_database"
    assert "can't translate" in got["answer"]["text"]                 # and the database tool says so


async def test_without_a_model_or_an_embedder_it_says_so(world, knowledge) -> None:
    def down(request) -> str:
        raise ValueError("provider down")

    events, calls, _ = await run(world, knowledge, "how many servers are there", FakeTransport(down), None)
    assert calls == [] and "can't decide" in by_event(events)["answer"]["text"]


async def test_a_failing_gateway_becomes_an_answer_not_a_crash(world, knowledge) -> None:
    class Broken:
        async def call(self, tool, arguments=None):
            return {"status": "error", "message": "tool unreachable"}

    w = world("D05")
    config = fast_config(w.config)
    client = LLMClient(config, root=w.root, transport=FakeTransport(model))
    events = [e async for e in handle("how many servers are there?", Broken(), client, config)]
    assert by_event(events)["answer"]["text"] and by_event(events)["done"]


async def test_chat_returns_the_final_answer_on_top(world, knowledge) -> None:
    w = world("D05")
    config = fast_config(w.config)
    client = LLMClient(config, root=w.root, transport=FakeTransport(model))
    server = build_server(config, w.root, client=client, kb=knowledge)
    async with memory_gateway(server) as gateway:
        out = await chat("hello", gateway, client, config)
    assert out["tool"] == "none" and out["answer"] and [e["event"] for e in out["events"]][0] == "start"


def test_the_embedding_router_picks_by_similarity() -> None:
    router = EmbeddingRouter(BagEmbedder(), minimum=0.6)       # the toy embedder collides at low values
    assert router.route("how many servers are there").tool == "query_database"
    assert router.route("restart the service on SRV-001").tool == "execute_system_command"
    assert router.route("restart the service on SRV-001").server_id == "SRV-001"
    assert router.route("qqqq zzzz").tool == "none"


@pytest.mark.parametrize("fields, expected", [
    ({"tool": "get_system_logs", "since_minutes": -5}, {"since_minutes": 1}),
    ({"tool": "get_system_logs", "level": "warn"}, {"level": "WARN"}),
    ({"tool": "query_database", "query": "q" * 900}, {"nl_query": "q" * 500}),
])
def test_argument_building(fields: dict, expected: dict) -> None:
    from src import load_config

    arguments, _ = build_arguments(Route(**(BLANK | fields)), "message", load_config(), "R")
    assert expected.items() <= arguments.items()
