"""The Remediation agent. Agent side.

propose() makes one model call and then checks the proposal in Python. This is a courtesy check:
the real safety control is the command policy inside the MCP server, which decides again whatever
is proposed here. verify() compares telemetry before and after a fix.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from src.agents import REMEDIATION, run_role
from src.grounding import validate
from src.llm import Budget, LLMClient, LLMUnavailable
from src.observability import log_event

MAX_PASSAGE_CHARS = 700


class Proposal(BaseModel):
    command: str
    server_id: str
    runbook_id: str
    reason: str


EXPECTED = 'A JSON object with keys "command", "server_id", "runbook_id" and "reason" (one sentence).'

TASK = """\
Propose the single command to run on server {server} to fix: {category} ({root_cause})

Rules:
- "command" must be one of the commands the runbook lists: {runbook_commands}.
- Risk levels: {risks}. Prefer the lowest risk that the runbook says can fix the problem.
- "server_id" must be {server}. "runbook_id" must be one of: {runbook_ids}.
{failed}- Give one sentence of reason that uses only the information below.

Runbook passages:
{passages}"""


def _no_action(why: str, problems: list[str] | None = None, calls: int = 0) -> dict[str, Any]:
    return {"status": "no_action", "reason": why, "problems": problems or [why], "proposal": None,
            "llm_calls": calls}


def propose(diagnosis: dict[str, Any], passages: list[dict[str, Any]], server_id: str,
            config: dict[str, Any], client: LLMClient, failed_attempts: list[dict[str, Any]] | None = None,
            budget: Budget | None = None) -> dict[str, Any]:
    """A checked proposal, or no_action with the reason (the loop then escalates)."""
    if not diagnosis.get("actionable"):
        return _no_action("the diagnosis is not actionable")
    relevant = [p for p in passages if p.get("category") == diagnosis["category"]]
    if not relevant:
        return _no_action("no runbook passages for the diagnosed category")
    runbooks = sorted({p["runbook"] for p in relevant})
    runbook_commands = sorted({c for p in relevant for c in p.get("commands", [])})
    tried = {a.get("command") for a in failed_attempts or []}
    risks = config["policy"]["commands"]
    failed = ""
    if tried:
        lines = "\n".join(f"- {a.get('command')}: {a.get('outcome')}" for a in failed_attempts or [])
        failed = f"- These commands were already run and did not clear the problem; do not repeat them:\n{lines}\n"
    task = TASK.format(
        server=server_id, category=diagnosis["category"], root_cause=diagnosis.get("root_cause", ""),
        runbook_commands=", ".join(runbook_commands), runbook_ids=", ".join(runbooks), failed=failed,
        risks=", ".join(f"{c}={risks[c]}" for c in runbook_commands if c in risks),
        passages="\n".join(f"[{p['id']}] {p['section']}: {p['text'][:MAX_PASSAGE_CHARS]}" for p in relevant))
    try:
        reply = run_role(REMEDIATION, task, EXPECTED, client, schema=Proposal, budget=budget)
        proposal = Proposal.model_validate_json(reply.text)
    except LLMUnavailable as exc:
        log_event("remediate_degraded", "warning", reason=type(exc).__name__)
        return _no_action("the model is unavailable, so nothing is proposed", [type(exc).__name__], 1)

    problems = []
    if proposal.command not in risks:
        problems.append(f"command not in the policy table: {proposal.command}")
    if proposal.command not in runbook_commands:
        problems.append(f"command not listed by the runbook: {proposal.command}")
    if proposal.server_id != server_id:
        problems.append(f"wrong server: {proposal.server_id}")
    if proposal.runbook_id not in runbooks:
        problems.append(f"runbook not among the retrieved ones: {proposal.runbook_id}")
    if proposal.command in tried:
        problems.append(f"command already tried: {proposal.command}")
    evidence = json.dumps({"diagnosis": diagnosis.get("root_cause", ""),
                           "passages": [p["text"] for p in relevant], "commands": runbook_commands,
                           "server": server_id})
    problems += validate(proposal.reason, evidence)
    if not proposal.reason.strip():
        problems.append("empty reason")
    if problems:
        log_event("proposal_rejected", "warning", problems=problems)
        return _no_action("the proposal failed a check", problems, 1)
    return {"status": "proposed", "reason": "ok", "problems": [], "llm_calls": 1,
            "proposal": proposal.model_dump() | {"risk": risks[proposal.command]}}


def verify(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Passed only if every anomaly seen before the fix is gone. `before` and `after` are
    monitor.detect() results. New anomalies elsewhere do not fail the check, but are reported."""
    def key(a: dict[str, Any]) -> tuple[str, str]:
        return a["server_id"], a["kind"]

    was = {key(a): a for a in before["anomalies"]}
    now = {key(a): a for a in after["anomalies"]}
    remaining = sorted(k for k in was if k in now)
    return {"passed": bool(was) and not remaining,
            "remaining": [f"{s} {k}" for s, k in remaining],
            "cleared": sorted(f"{s} {k}" for s, k in was if (s, k) not in now),
            "new": sorted(f"{s} {k}" for s, k in now if (s, k) not in was)}
