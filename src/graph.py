"""The incident loop: monitor -> investigate -> diagnose -> remediate -> (approval) -> verify.

If verify fails, the loop sets `retry` and returns to diagnose with the failed attempt in its
state, up to loop.max_retries times, then escalates to a human. Every route to data and commands
goes through the MCP gateway; every model call goes through one shared incident budget; every safety
decision is Python (and the command policy inside the server). State is checkpointed after each
step, so a stopped incident resumes where it was.

Approvals: the graph pauses before `await_approval`. A human decision is read from an Approvals
object at that point. The approval token itself is fetched at the moment of use and never stored in
the state or the checkpoint.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

import anyio
from langgraph.graph import END, START, StateGraph

from src.diagnose import build_query, diagnose
from src.gateway import Gateway
from src.llm import Budget, BudgetExceeded, LLMClient
from src.monitor import detect, summarise
from src.remediate import propose, verify
from src.state import IncidentState, initial_state

SERVER_ID = re.compile(r"SRV-\d+")
MAX_ROWS_KEPT = 20


class Approvals(Protocol):
    """Where human decisions come from (the API's approval endpoint; a stand-in in tests)."""

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        """pending | approved | rejected"""

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        """The approval token for exactly this action, or None."""

    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        """The command ran: the human decision is used up (one decision, one execution)."""


@dataclass
class Deps:
    gateway: Gateway
    client: LLMClient
    config: dict[str, Any]
    approvals: Approvals


async def off_loop(function: Any, *args: Any) -> Any:
    """Run a blocking agent call (CrewAI refuses to run inside an event loop, and the model client
    may wait for its rate limit) in a worker thread."""
    return await anyio.to_thread.run_sync(partial(function, *args))


def _budget(state: IncidentState, config: dict[str, Any]) -> Budget:
    return Budget(config["loop"]["max_llm_calls_per_incident"], state.get("llm_calls", 0))


def _failed(state: IncidentState) -> list[dict[str, Any]]:
    return [a for a in state.get("attempts", []) if a.get("status") == "executed"]


def _queries(step: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    """The SQL a get_system_logs call reported, labelled with the step that used it."""
    return [{"step": step, "sql": q["sql"], "params": q.get("params", [])} for q in result.get("queries", [])]


def _escalate(reason: str, event: str) -> dict[str, Any]:
    return {"status": "escalated", "reason": reason, "events": [event]}


def build_graph(deps: Deps, checkpointer: Any):
    gateway, client, config = deps.gateway, deps.client, deps.config
    max_retries = config["loop"]["max_retries"]

    async def monitor(state: IncidentState) -> dict[str, Any]:
        telemetry = await gateway.call("get_system_logs", {"since_minutes": 60, "limit": 200})
        if telemetry.get("status") not in ("ok", "no_data"):
            return _escalate("telemetry is unavailable", "monitor: telemetry unavailable")
        detection = detect(telemetry, config)
        if not detection["anomalies"]:
            return {"status": "no_anomaly", "detection": detection, "reason": "nothing to fix",
                    "events": ["monitor: no anomalies"]}
        budget = _budget(state, config)
        summary = await off_loop(summarise, detection, client, budget)
        return {"detection": detection, "summary": summary, "server_id": detection["primary"],
                "llm_calls": budget.used, "status": "running", "queries": _queries("monitor", telemetry),
                "events": [f"monitor: {len(detection['anomalies'])} anomalies, primary {detection['primary']}"]}

    async def investigate(state: IncidentState) -> dict[str, Any]:
        server = state["server_id"]
        question = (f"For server {server}, count its log entries by log level and service in the "
                    "last 2 hours.") if SERVER_ID.fullmatch(server or "") else ""
        budget = _budget(state, config)
        result: dict[str, Any] = {"status": "skipped", "question": question, "sql": None, "rows": []}
        try:
            budget.take()                    # the server makes one model call for this question
        except BudgetExceeded:
            return {"investigation": result, "events": ["investigate: skipped, call budget used"]}
        if question:
            answer = await gateway.call("query_database", {"nl_query": question})
            if not answer.get("llm_calls"):
                budget.used -= 1             # the server did not need the model after all
            result = {"question": question, "status": answer.get("status"), "sql": answer.get("sql"),
                      "columns": answer.get("columns", []), "rows": answer.get("rows", [])[:MAX_ROWS_KEPT],
                      "answer": answer.get("answer")}
        ran = [{"step": "investigate", "sql": result["sql"], "question": question}] if result.get("sql") else []
        return {"investigation": result, "llm_calls": budget.used, "queries": ran,
                "events": [f"investigate: database answered {result['status']}"]}

    async def diagnose_node(state: IncidentState) -> dict[str, Any]:
        server = state["server_id"]
        focus = await gateway.call("get_system_logs", {"server_id": server, "since_minutes": 30, "limit": 200})
        query = build_query(focus, server, config["monitor"]) if focus.get("status") in ("ok", "no_data") else ""
        found = await gateway.call("query_knowledge_base", {"query": query, "k": config["retrieval"]["top_k"]}) \
            if query else {"status": "no_match", "passages": []}
        passages = found.get("passages") or []
        budget = _budget(state, config)
        diagnosis = await off_loop(diagnose, focus, server, {"passages": passages}, client, config,
                                   _failed(state), budget)
        return {"diagnosis": diagnosis, "kb_passages": passages, "retry": False, "llm_calls": budget.used,
                "queries": _queries("diagnose", focus),
                "events": [f"diagnose (attempt {state['attempt']}): {diagnosis['category']} "
                           f"({diagnosis['source']}, actionable={diagnosis['actionable']})"]}

    async def remediate(state: IncidentState) -> dict[str, Any]:
        budget = _budget(state, config)
        result = await off_loop(propose, state["diagnosis"], state.get("kb_passages", []),
                                state["server_id"], config, client, _failed(state), budget)
        update: dict[str, Any] = {"proposal": result.get("proposal"), "llm_calls": budget.used}
        if result["status"] != "proposed":
            return update | _escalate(f"no safe action: {result['reason']}",
                                      f"remediate: no action ({result['reason']})")
        proposal = result["proposal"]
        return update | {"approval": "none", "events": [
            f"remediate: propose {proposal['command']} on {proposal['server_id']} (risk {proposal['risk']})"]}

    async def execute(state: IncidentState) -> dict[str, Any]:
        proposal = state["proposal"]
        token = None
        if state.get("approval") == "approved":
            token = deps.approvals.token(state["incident_id"], proposal["command"], proposal["server_id"])
        result = await gateway.call("execute_system_command", {
            "command": proposal["command"], "server_id": proposal["server_id"],
            "incident_id": state["incident_id"], "runbook_id": proposal["runbook_id"],
            "approval_token": token,
            # one execution per attempt: if the process dies after the command ran, the repeated
            # request returns the first result instead of running it again
            "request_id": f"{state['incident_id']}:{state['attempt']}"})
        status = result.get("status")
        record = {"status": status, "rule": result.get("rule"), "risk": result.get("risk"),
                  "message": result.get("message"), "output": result.get("output")}
        if status == "executed":
            deps.approvals.spent(state["incident_id"], proposal["command"], proposal["server_id"])
            attempts = [*state.get("attempts", []), {
                "attempt": state["attempt"], "command": proposal["command"],
                "server_id": proposal["server_id"], "status": "executed", "outcome": "not yet verified"}]
            return {"execution": record, "attempts": attempts, "approval": "none",
                    "events": [f"execute: {proposal['command']} ran (simulated)"]}
        if status == "approval_required" and state.get("approval") != "approved":
            return {"execution": record, "approval": "pending", "status": "awaiting_approval",
                    "events": [f"execute: {proposal['command']} needs approval"]}
        why = result.get("message") or "the command was not run"
        return {"execution": record, **_escalate(
            f"{proposal['command']} was not run ({result.get('rule') or status}): {why}",
            f"execute: not run, rule {result.get('rule')}")}

    async def await_approval(state: IncidentState) -> dict[str, Any]:
        proposal = state["proposal"]
        decision = deps.approvals.status(state["incident_id"], proposal["command"], proposal["server_id"])
        if decision == "approved":
            return {"approval": "approved", "status": "running", "events": ["approval: granted"]}
        if decision == "rejected":
            return {"approval": "rejected", **_escalate("a human rejected the command", "approval: rejected")}
        return {"approval": "pending", "status": "awaiting_approval", "events": ["approval: still pending"]}

    async def verify_node(state: IncidentState) -> dict[str, Any]:
        telemetry = await gateway.call("get_system_logs", {"since_minutes": 60, "limit": 200})
        if telemetry.get("status") not in ("ok", "no_data"):
            return _escalate("telemetry is unavailable after the fix", "verify: telemetry unavailable")
        verdict = verify(state["detection"], detect(telemetry, config))
        ran = _queries("verify", telemetry)
        if verdict["passed"]:
            attempts = [*state["attempts"]]
            attempts[-1] = attempts[-1] | {"outcome": "cleared"}
            return {"verification": verdict, "attempts": attempts, "status": "resolved", "queries": ran,
                    "reason": f"anomalies cleared after attempt {state['attempt']}",
                    "events": ["verify: passed"]}
        attempts = [*state["attempts"]]
        attempts[-1] = attempts[-1] | {"outcome": "still anomalous: " + ", ".join(verdict["remaining"])}
        update: dict[str, Any] = {"verification": verdict, "attempts": attempts, "queries": ran}
        if state["attempt"] > max_retries:
            return update | _escalate(f"still anomalous after {state['attempt']} attempts",
                                      "verify: failed, no retries left")
        return update | {"retry": True, "attempt": state["attempt"] + 1,
                         "events": [f"verify: failed ({', '.join(verdict['remaining'])}); retry"]}

    def after_monitor(state: IncidentState) -> str:
        return "investigate" if state.get("status") == "running" and state.get("server_id") else END

    def after_remediate(state: IncidentState) -> str:
        return END if state.get("status") == "escalated" else "execute"

    def after_execute(state: IncidentState) -> str:
        if state.get("status") == "escalated":
            return END
        return "await_approval" if state.get("approval") == "pending" else "verify"

    def after_approval(state: IncidentState) -> str:
        if state.get("status") == "escalated":
            return END
        return "execute" if state.get("approval") == "approved" else "await_approval"

    def after_verify(state: IncidentState) -> str:
        return "diagnose" if state.get("retry") else END

    graph = StateGraph(IncidentState)
    for name, node in (("monitor", monitor), ("investigate", investigate), ("diagnose", diagnose_node),
                       ("remediate", remediate), ("execute", execute), ("await_approval", await_approval),
                       ("verify", verify_node)):
        graph.add_node(name, node)
    graph.add_edge(START, "monitor")
    graph.add_conditional_edges("monitor", after_monitor, {"investigate": "investigate", END: END})
    graph.add_edge("investigate", "diagnose")
    graph.add_edge("diagnose", "remediate")
    graph.add_conditional_edges("remediate", after_remediate, {"execute": "execute", END: END})
    graph.add_conditional_edges("execute", after_execute,
                                {"verify": "verify", "await_approval": "await_approval", END: END})
    graph.add_conditional_edges("await_approval", after_approval,
                                {"execute": "execute", "await_approval": "await_approval", END: END})
    graph.add_conditional_edges("verify", after_verify, {"diagnose": "diagnose", END: END})
    return graph.compile(checkpointer=checkpointer, interrupt_before=["await_approval"])


async def run_incident(graph: Any, incident_id: str, config: dict[str, Any],
                       approvals: Approvals) -> IncidentState:
    """Start an incident, or continue a stored one (after a restart or a human decision), until it
    ends or must wait for a human who has not decided yet. Returns the state.

    The graph always pauses before `await_approval`. If a decision is already recorded the pause
    is resumed straight away, so a caller never has to know about it.
    """
    run_config = {"configurable": {"thread_id": incident_id},
                  "recursion_limit": config["loop"]["recursion_limit"]}
    snapshot = await graph.aget_state(run_config)
    state = await graph.ainvoke(None if snapshot.values else initial_state(incident_id), run_config)
    for _ in range(config["loop"]["max_retries"] * 3 + 6):       # bounded: never loops forever
        snapshot = await graph.aget_state(run_config)
        proposal = state.get("proposal") or {}
        if snapshot.next != ("await_approval",) or not proposal:
            break
        if approvals.status(incident_id, proposal["command"], proposal["server_id"]) == "pending":
            break
        state = await graph.ainvoke(None, run_config)
    return state
