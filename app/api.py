"""REST routes: incidents, approvals, database questions and chat. Agent side.

An incident runs in the background; clients poll `GET /incidents/{id}`. The loop pauses for human
approval, and only the approver key can grant it. This module reaches data and commands only
through the gateway and the graph.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.security import Auth, RateLimiter
from src import approval
from src.chat import chat, handle
from src.gateway import Gateway
from src.graph import run_incident
from src.llm import LLMClient
from src.observability import log_context, log_event
from src.postmortem import is_finished, render

INCIDENT_ID = re.compile(r"INC-\d{14}-[0-9a-f]{4}")
MAX_ROWS_SHOWN = 10


class ApiApprovals:
    """Human decisions, per exact action. The graph reads them; only the approval endpoint writes."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl, self.decisions = ttl_seconds, {}

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        return self.decisions.get((incident_id, command, server_id), "pending")

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        if self.status(incident_id, command, server_id) != "approved":
            return None
        try:
            return approval.issue(incident_id, command, server_id, self.ttl)
        except approval.ApprovalError:
            return None

    def decide(self, incident_id: str, command: str, server_id: str, decision: str) -> None:
        self.decisions[(incident_id, command, server_id)] = decision

    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        """The command ran. The decision cannot authorise a second run."""
        self.decisions.pop((incident_id, command, server_id), None)


@dataclass
class AppState:
    config: dict[str, Any]
    gateway: Gateway
    client: LLMClient
    graph: Any
    approvals: ApiApprovals
    auth: Auth
    limiter: RateLimiter
    embedder: Any = None
    failure_limiter: RateLimiter | None = None                        # wrong keys, per client address
    tasks: dict[str, asyncio.Task] = field(default_factory=dict)      # incidents running right now
    awaiting: dict[str, float] = field(default_factory=dict)          # paused for approval: since when
    failures: dict[str, str] = field(default_factory=dict)
    ready_cache: tuple[float, dict] | None = None

    def busy(self) -> bool:
        return bool(self.tasks or self.awaiting)


def state_of(request: Request) -> AppState:
    return request.app.state.sentinel


def _throttle(state: AppState, identity: str) -> None:
    wait = state.limiter.hit(identity)
    if wait:
        raise HTTPException(429, "too many requests", headers={"Retry-After": str(math.ceil(wait))})


def _refuse(state: AppState, request: Request, message: str) -> HTTPException:
    """401 for a bad key, or 429 once one client address has sent too many bad keys."""
    if state.failure_limiter is not None:
        address = request.client.host if request.client else "unknown"
        wait = state.failure_limiter.hit(f"bad-key:{address}")
        if wait:
            return HTTPException(429, "too many failed attempts", headers={"Retry-After": str(math.ceil(wait))})
    return HTTPException(401, message)


async def client_key(request: Request) -> str:
    """Dependency: a valid client key, within its rate limit."""
    state = state_of(request)
    identity = state.auth.check_api(request.headers.get("x-api-key"))
    if identity is None:
        raise _refuse(state, request, "missing or invalid API key")
    _throttle(state, identity)
    return identity


async def approver_key(request: Request) -> str:
    """Dependency: a valid approver key. Approvals are off when no approver key is configured."""
    state = state_of(request)
    if state.auth.approver_key is None:
        raise HTTPException(503, "approvals are not configured")
    identity = state.auth.check_approver(request.headers.get("x-approver-key"))
    if identity is None:
        raise _refuse(state, request, "missing or invalid approver key")
    _throttle(state, identity)
    return identity


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"]


def new_incident_id() -> str:
    return f"INC-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{secrets.token_hex(2)}"


def public(values: dict[str, Any], running: bool, failure: str | None) -> dict[str, Any]:
    """What a client may see of an incident."""
    status = values.get("status")
    if running:
        status = "running"
    elif status == "running":
        status = "interrupted"             # the process stopped mid-way: it can be resumed
    proposal = values.get("proposal")
    investigation = values.get("investigation") or {}
    return {
        "incident_id": values.get("incident_id"), "status": status, "reason": values.get("reason"),
        "server_id": values.get("server_id"), "attempt": values.get("attempt"),
        "llm_calls": values.get("llm_calls"), "failure": failure,
        "summary": (values.get("summary") or {}).get("summary"),
        "anomalies": (values.get("detection") or {}).get("anomalies", []),
        "investigation": {**{k: investigation.get(k) for k in ("question", "status", "sql", "answer")},
                          "rows": (investigation.get("rows") or [])[:MAX_ROWS_SHOWN]} if investigation else None,
        "diagnosis": {k: (values.get("diagnosis") or {}).get(k) for k in
                      ("category", "root_cause", "source", "actionable", "cited_passages")}
        if values.get("diagnosis") else None,
        "proposal": proposal, "execution": values.get("execution"), "verification": values.get("verification"),
        "attempts": values.get("attempts", []), "events": values.get("events", []),
        "queries": values.get("queries", []),
        "pending_approval": ({k: proposal[k] for k in ("command", "server_id", "risk", "reason")}
                             if status == "awaiting_approval" and proposal else None),
    }


async def _run(state: AppState, incident_id: str) -> None:
    """Run or resume an incident in the background."""
    with log_context(incident_id=incident_id):           # every log line of the loop carries the id
        try:
            final = await run_incident(state.graph, incident_id, state.config, state.approvals)
            if final.get("status") == "awaiting_approval":
                state.awaiting[incident_id] = time.monotonic()
            else:
                state.awaiting.pop(incident_id, None)
            log_event("incident_finished", status=final.get("status"))
        except asyncio.CancelledError:
            log_event("incident_cancelled", "warning")
            raise
        except Exception as exc:  # noqa: BLE001 - the incident can be resumed from its checkpoint
            state.failures[incident_id] = type(exc).__name__
            log_event("incident_failed", "error", error=type(exc).__name__)
        finally:
            state.tasks.pop(incident_id, None)


def _launch(state: AppState, incident_id: str) -> None:
    state.tasks[incident_id] = asyncio.create_task(_run(state, incident_id))


async def expire_stale(state: AppState) -> None:
    """End incidents that have waited too long for a human, so a paused one cannot block the system
    for ever. The decision is then closed: a late approval is refused."""
    timeout = state.config["api"].get("approval_timeout_seconds", 1800)
    now = time.monotonic()
    for incident_id, since in list(state.awaiting.items()):
        if now - since > timeout and incident_id not in state.tasks:
            state.awaiting.pop(incident_id, None)
            await state.graph.aupdate_state(
                {"configurable": {"thread_id": incident_id}},
                {"status": "escalated", "reason": "approval timed out: nobody decided in time",
                 "events": ["approval: timed out"]},
                as_node="await_approval")
            log_event("approval_timed_out", "warning", incident=incident_id)


async def _load(state: AppState, incident_id: str) -> dict[str, Any]:
    await expire_stale(state)
    if not INCIDENT_ID.fullmatch(incident_id):
        raise HTTPException(404, "no such incident")
    snapshot = await state.graph.aget_state({"configurable": {"thread_id": incident_id}})
    if not snapshot.values:
        raise HTTPException(404, "no such incident")
    return snapshot.values


router = APIRouter()


@router.post("/incidents", status_code=202)
async def start_incident(request: Request, _: str = Depends(client_key)) -> dict[str, str]:
    state = state_of(request)
    await expire_stale(state)
    if state.busy():
        raise HTTPException(409, "an incident is already in progress")
    incident_id = new_incident_id()
    _launch(state, incident_id)
    log_event("incident_started", incident=incident_id)
    return {"incident_id": incident_id, "status": "running"}


@router.get("/incidents/{incident_id}")
async def get_incident(incident_id: str, request: Request, _: str = Depends(client_key)) -> dict[str, Any]:
    state = state_of(request)
    values = await _load(state, incident_id)
    return public(values, incident_id in state.tasks, state.failures.get(incident_id))


@router.get("/incidents/{incident_id}/postmortem")
async def get_postmortem(incident_id: str, request: Request, _: str = Depends(client_key)) -> Response:
    """The report, as markdown, once the incident has ended. Built from the recorded state only."""
    state = state_of(request)
    values = await _load(state, incident_id)
    if incident_id in state.tasks or not is_finished(values):
        raise HTTPException(409, "the incident has not finished")
    return Response(render(values), media_type="text/markdown; charset=utf-8")


@router.post("/incidents/{incident_id}/resume", status_code=202)
async def resume_incident(incident_id: str, request: Request, _: str = Depends(client_key)) -> dict[str, str]:
    """Continue an incident that stopped (for example when the server restarted). It cannot
    approve anything: a pending approval stays pending."""
    state = state_of(request)
    values = await _load(state, incident_id)
    if incident_id in state.tasks:
        raise HTTPException(409, "the incident is running")
    if values.get("status") not in ("running", "awaiting_approval"):
        raise HTTPException(409, "the incident has finished")
    if any(i != incident_id for i in (*state.tasks, *state.awaiting)):
        raise HTTPException(409, "another incident is in progress")
    state.failures.pop(incident_id, None)
    _launch(state, incident_id)
    return {"incident_id": incident_id, "status": "running"}


@router.post("/incidents/{incident_id}/approval", status_code=202)
async def decide_approval(incident_id: str, body: ApprovalRequest, request: Request,
                          approver: str = Depends(approver_key)) -> dict[str, str]:
    state = state_of(request)
    values = await _load(state, incident_id)
    proposal = values.get("proposal")
    if incident_id in state.tasks:
        raise HTTPException(409, "the incident is still running")
    if values.get("status") != "awaiting_approval" or not proposal:
        raise HTTPException(409, "the incident is not waiting for approval")
    if body.decision == "approve" and approval.configured_secret() is None:
        raise HTTPException(503, "approvals are not configured")
    state.approvals.decide(incident_id, proposal["command"], proposal["server_id"],
                           "approved" if body.decision == "approve" else "rejected")
    state.awaiting.pop(incident_id, None)
    _launch(state, incident_id)
    log_event("approval_decision", incident=incident_id, decision=body.decision, command=proposal["command"],
              server=proposal["server_id"], approver=approver)
    return {"incident_id": incident_id, "status": "running"}


@router.post("/query")
async def ask_database(body: QueryRequest, request: Request, _: str = Depends(client_key)) -> dict[str, Any]:
    result = await state_of(request).gateway.call("query_database", {"nl_query": body.question})
    return {k: result.get(k) for k in ("status", "answer", "sql", "columns", "rows", "reason", "llm_calls")}


@router.post("/chat")
async def chat_once(body: ChatRequest, request: Request, _: str = Depends(client_key)) -> dict[str, Any]:
    s = state_of(request)
    return await chat(body.message, s.gateway, s.client, s.config, s.embedder)


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, _: str = Depends(client_key)) -> StreamingResponse:
    s = state_of(request)

    async def lines():
        try:
            async for event in handle(body.message, s.gateway, s.client, s.config, s.embedder):
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:  # noqa: BLE001 - the stream must end cleanly
            log_event("chat_stream_failed", "error", error=type(exc).__name__)
            yield json.dumps({"event": "error", "message": "the request failed"}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
