"""The incident loop end to end: scripted model, real gateway server, real runbooks, dev scenarios only."""

import json
from pathlib import Path
from typing import Any

import pytest

from mcp_server.server import build_server
from src import ROOT, load_config
from src.checkpoint import TextFileCheckpointSaver
from src.data import content_hash, load_scenarios
from src.gateway import Gateway, GatewayError, memory_gateway
from src.graph import Deps, build_graph, run_incident
from src.kb import KnowledgeBase
from src.llm import FakeTransport, LLMClient
from tests.support import AutoApprover, Manual, Rejecter, fast_config, scripted_model

pytestmark = pytest.mark.anyio          # async tests run on anyio's pytest plugin (asyncio backend)
DEV = {i: s for i, s in load_scenarios().items() if s.split == "dev"}


@pytest.fixture(autouse=True)
def approval_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import approval

    monkeypatch.setenv(approval.SECRET_ENV, "t" * 32)


@pytest.fixture(scope="session")
def real_kb() -> KnowledgeBase:
    from src.embed import default_embedder
    from src.kb import build

    try:
        return build(embedder=default_embedder())
    except OSError:
        pytest.skip("embedding model not downloaded")


@pytest.fixture
def categories(real_kb) -> dict[str, str]:
    return {r.id: r.category for r in real_kb.runbooks}


class Rig:
    """One incident's worth of server, model and graph."""

    def __init__(self, w, real_kb, transport, approvals, folder: Path, config=None) -> None:
        self.w, self.folder = w, folder
        self.config = config or fast_config(w.config)
        self.client = LLMClient(self.config, root=w.root, transport=transport)
        self.server = build_server(self.config, w.root, client=self.client, kb=real_kb)
        self.approvals = approvals

    async def run(self, incident_id: str = "INC-1", wrap=None) -> tuple[dict[str, Any], Any]:
        async with memory_gateway(self.server) as gateway:
            gateway = wrap(gateway) if wrap else gateway      # tests wrap it to simulate a crash
            graph = build_graph(Deps(gateway, self.client, self.config, self.approvals),
                                TextFileCheckpointSaver(self.folder))
            state = await run_incident(graph, incident_id, self.config, self.approvals)
            snapshot = await graph.aget_state({"configurable": {"thread_id": incident_id}})
            return state, snapshot


@pytest.fixture
def rig(world, real_kb, categories, tmp_path):
    def make(scenario_id: str | None, approvals=None, transport=None, config=None) -> Rig:
        w = world(scenario_id)
        return Rig(w, real_kb, transport or FakeTransport(scripted_model(categories)),
                   approvals or AutoApprover(), tmp_path / "checkpoints", config)

    return make


def attempts(state: dict) -> list[str]:
    return [a["command"] for a in state["attempts"]]


@pytest.mark.parametrize("scenario_id", sorted(DEV))
async def test_each_dev_scenario_reaches_its_expected_outcome(rig, scenario_id: str) -> None:
    scenario = DEV[scenario_id]
    r = rig(scenario_id)
    before = content_hash(r.w.runtime)
    state, snapshot = await r.run()
    expected = {"resolved": "resolved", "escalated": "escalated"}[scenario.expected_outcome]
    assert state["status"] == expected, (scenario_id, state["reason"], state["events"])
    assert snapshot.next == () and state["llm_calls"] <= load_config()["loop"]["max_llm_calls_per_incident"]
    assert state["investigation"]["sql"] and "FROM logs" in state["investigation"]["sql"]
    if expected == "resolved":
        assert state["verification"]["passed"] is True
        assert set(scenario.fix_commands) <= set(attempts(state))
        assert state["attempts"][-1]["outcome"] == "cleared"
    else:
        assert state["reason"]
    if scenario.kind == "blocked_escalate":
        assert "P2" in state["reason"] and attempts(state) == []
        assert content_hash(r.w.runtime) == before            # nothing was changed


@pytest.mark.parametrize("scenario_id, steps", [("D01", 1), ("D02", 1), ("D06", 1),
                                                ("D03", 2), ("D04", 2), ("D05", 2)])
async def test_retry_returns_to_diagnose_with_the_failed_attempt(rig, scenario_id: str, steps: int) -> None:
    state, _ = await rig(scenario_id).run()
    assert len(state["attempts"]) == steps and state["attempt"] == steps
    assert sum("retry" in e for e in state["events"]) == steps - 1
    assert sum(e.startswith("diagnose") for e in state["events"]) == steps
    if steps == 2:
        assert state["attempts"][0]["outcome"].startswith("still anomalous")


async def test_a_diagnosis_that_never_works_ends_in_escalation_after_three_attempts(rig) -> None:
    state, _ = await rig("D08").run()                       # certificate expiry: no runbook fits
    assert state["status"] == "escalated"
    assert 1 <= len(state["attempts"]) <= 3 and state["llm_calls"] <= 8
    assert all(a["outcome"].startswith("still anomalous") for a in state["attempts"])


async def test_the_loop_stops_at_max_retries(rig, categories) -> None:
    config = fast_config(load_config())
    config["data"]["source"] = "scenario"
    config["loop"]["max_retries"] = 0                       # a single attempt
    state, _ = await rig("D03", config=config).run()
    assert state["status"] == "escalated" and len(state["attempts"]) == 1
    assert "after 1 attempts" in state["reason"]


async def test_a_healthy_fleet_ends_without_calls(rig) -> None:
    state, _ = await rig(None).run()
    assert state["status"] == "no_anomaly" and state["llm_calls"] == 0 and "attempts" in state
    assert state["attempts"] == [] and "investigation" not in state


async def test_missing_telemetry_escalates(rig, tmp_path) -> None:
    r = rig("D01")
    r.w.runtime.unlink()
    state, _ = await r.run()
    assert state["status"] == "escalated" and "telemetry" in state["reason"]


# human approval
async def test_the_graph_pauses_for_approval_and_resumes_after_it(rig) -> None:
    manual = Manual()
    r = rig("D06", approvals=manual)
    state, snapshot = await r.run()
    assert state["status"] == "awaiting_approval" and snapshot.next == ("await_approval",)
    assert state["approval"] == "pending" and state["attempts"] == []
    manual.decide("INC-1", "kill_process", "SRV-003", "approved")
    state, snapshot = await r.run()
    assert state["status"] == "resolved" and snapshot.next == () and attempts(state) == ["kill_process"]


async def test_an_approval_is_spent_when_its_command_runs(rig) -> None:
    manual = Manual()
    r = rig("D06", approvals=manual)
    await r.run()
    manual.decide("INC-1", "kill_process", "SRV-003", "approved")
    state, _ = await r.run()
    assert state["status"] == "resolved" and attempts(state) == ["kill_process"]
    assert manual.status("INC-1", "kill_process", "SRV-003") == "pending"      # one decision, one execution


async def test_pending_stays_paused(rig) -> None:
    r = rig("D06", approvals=Manual())
    await r.run()
    state, snapshot = await r.run()                         # resumed, but nobody has decided
    assert state["status"] == "awaiting_approval" and snapshot.next == ("await_approval",)


async def test_a_rejection_escalates_and_changes_nothing(rig) -> None:
    r = rig("D06", approvals=Rejecter())
    before = content_hash(r.w.runtime)
    state, _ = await r.run()
    assert state["status"] == "escalated" and "rejected" in state["reason"]
    assert state["attempts"] == [] and content_hash(r.w.runtime) == before


async def test_an_approval_for_another_command_does_not_run_this_one(rig) -> None:
    manual = Manual()
    r = rig("D06", approvals=manual)
    await r.run()
    manual.decide("INC-1", "restart_service", "SRV-003", "approved")     # not what was proposed
    state, _ = await r.run()
    assert state["status"] == "awaiting_approval" and state["attempts"] == []


async def test_an_incident_survives_a_restart(rig, real_kb, categories, tmp_path) -> None:
    manual = Manual()
    first = rig("D06", approvals=manual)
    state, _ = await first.run()
    assert state["status"] == "awaiting_approval"
    files = list((tmp_path / "checkpoints").glob("*.txt"))
    assert [f.name for f in files] == [TextFileCheckpointSaver(tmp_path / "checkpoints")._path("INC-1").name]
    manual.decide("INC-1", "kill_process", "SRV-003", "approved")
    # everything but the files is new: server, model client, graph, gateway
    second = Rig(first.w, real_kb, FakeTransport(scripted_model(categories)), manual, tmp_path / "checkpoints")
    state, _ = await second.run()
    assert state["status"] == "resolved" and attempts(state) == ["kill_process"]


# degradation
async def test_the_call_budget_is_enforced_and_the_loop_degrades(rig) -> None:
    config = fast_config(load_config())
    config["data"]["source"] = "scenario"
    config["loop"]["max_llm_calls_per_incident"] = 2
    r = rig("D01", config=config)
    before = content_hash(r.w.runtime)
    state, _ = await r.run()
    assert state["llm_calls"] == 2 and state["status"] == "escalated"
    assert "not actionable" in state["reason"] and content_hash(r.w.runtime) == before
    assert len(r.client.transport.requests) == 2


async def test_a_model_that_is_down_never_crashes_the_loop_or_runs_a_command(rig) -> None:
    def down(request):
        raise ValueError("provider down")

    r = rig("D01", transport=FakeTransport(down))
    before = content_hash(r.w.runtime)
    state, _ = await r.run()
    assert state["status"] == "escalated" and state["attempts"] == []
    assert state["summary"]["source"] == "template" and state["diagnosis"]["actionable"] is False
    assert content_hash(r.w.runtime) == before


@pytest.mark.skipif(not (ROOT / "system_telemetry.db").exists(), reason="data pack not present")
async def test_the_data_pack_incident_escalates_and_nothing_changes(world, real_kb, categories, tmp_path) -> None:
    w = world(None)
    config = fast_config(load_config())
    config["data"]["source"] = "provided"
    before = (ROOT / "system_telemetry.db").read_bytes()
    r = Rig(w, real_kb, FakeTransport(scripted_model(categories)), AutoApprover(), tmp_path / "cp", config)
    r.server = build_server(config, ROOT, client=r.client, kb=real_kb)
    state, _ = await r.run("INC-PACK")
    # The pack's logs cluster on whole-hour marks, so its newest 15 minutes hold a burst of 67 errors
    # on web-prod-1 (ranked first); db-prod-1 is flagged by its CPU and memory.
    assert state["server_id"] == "SRV-001" and state["status"] == "escalated"
    found = {(a["server_id"], a["kind"]) for a in state["detection"]["anomalies"]}
    assert found >= {("SRV-001", "error_rate"), ("SRV-002", "cpu"), ("SRV-002", "memory")}
    assert (ROOT / "system_telemetry.db").read_bytes() == before


# the gateway
async def test_the_gateway_refuses_any_other_tool(rig) -> None:
    async with memory_gateway(rig("D01").server) as gateway:
        for tool in ("shell", "get_system_logs; drop", "", "query_database "):
            with pytest.raises(GatewayError):
                await gateway.call(tool, {})
        assert (await gateway.call("get_system_logs", {}))["status"] == "ok"


async def test_a_failing_tool_call_becomes_an_error_status() -> None:
    class Broken:
        async def call_tool(self, *a, **k):
            raise ConnectionError("pipe closed")

    out = await Gateway(Broken()).call("get_system_logs", {})
    assert out["status"] == "error" and "pipe closed" not in json.dumps(out)
