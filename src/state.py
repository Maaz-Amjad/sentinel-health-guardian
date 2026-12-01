"""The state that travels through the incident loop. Plain data only, so it can be checkpointed."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class IncidentState(TypedDict, total=False):
    incident_id: str
    status: str            # running | awaiting_approval | resolved | escalated | no_anomaly
    reason: str            # why the loop ended (escalation reason, or how it was resolved)
    server_id: str | None  # the server being worked on
    detection: dict[str, Any]       # monitor.detect() at the start: the baseline to compare with
    summary: dict[str, Any]
    investigation: dict[str, Any]   # the question put to the database, the SQL used and the rows
    diagnosis: dict[str, Any]
    kb_passages: list[dict[str, Any]]
    proposal: dict[str, Any] | None
    execution: dict[str, Any] | None
    verification: dict[str, Any] | None
    attempt: int           # 1 for the first try
    retry: bool            # set when verify failed and the loop returns to diagnose
    attempts: list[dict[str, Any]]  # every command run: command, server, outcome
    approval: str          # none | pending | approved | rejected (never the token itself)
    llm_calls: int         # model calls used so far, against the incident budget
    events: Annotated[list[str], operator.add]
    queries: Annotated[list[dict[str, Any]], operator.add]   # every SQL statement used: step, sql


def initial_state(incident_id: str) -> IncidentState:
    return {"incident_id": incident_id, "status": "running", "reason": "", "server_id": None,
            "attempt": 1, "retry": False, "attempts": [], "approval": "none", "llm_calls": 0,
            "proposal": None, "execution": None, "verification": None, "events": [], "queries": []}
