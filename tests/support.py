"""A scripted stand-in for the model, and stand-ins for the human approver."""

import json
import re
from typing import Any

from src import approval
from src.llm import Request
from src.monitor import template_summary

RISK_RANK = {"low": 0, "medium": 1, "high": 2}


def scripted_model(categories: dict[str, str]):
    """Answers each agent the way a sensible model would: the diagnosis follows the top retrieved
    runbook and the proposal is the lowest-risk listed command not yet tried. `categories` maps
    runbook id -> category."""
    def respond(request: Request) -> str:
        system, prompt = request.system, request.prompt
        if "Monitor Agent" in system:
            # CrewAI adds text after the task, so read just the first JSON value
            data, _ = json.JSONDecoder().raw_decode(prompt.split("Detected anomalies (JSON):\n", 1)[1])
            return json.dumps({"summary": template_summary({"anomalies": data})})
        if "Data Intelligence Agent" in system:
            server = re.findall(r"SRV-\d+", prompt.split("Question (between the markers):", 1)[1])[0]
            return json.dumps({"answerable": True, "reason": "", "sql": (
                f"SELECT log_level, count(*) AS n FROM logs WHERE server_id = '{server}' GROUP BY log_level")})
        if "Diagnostician Agent" in system:
            first = re.search(r"^\[([^\]]+)\] (.+?) /", prompt, re.MULTILINE)
            if not first:
                return json.dumps({"category": "unknown", "root_cause": "Nothing fits.", "cited_passages": []})
            runbook = first.group(1).split("#")[0]
            return json.dumps({"category": categories[runbook], "cited_passages": [first.group(1)],
                               "root_cause": f"The evidence matches the {first.group(2)} runbook."})
        if "Remediation Agent" in system:
            commands = re.search(r"one of the commands the runbook lists: (.*)\.", prompt).group(1).split(", ")
            risks = dict(re.findall(r"(\w+)=(low|medium|high)", re.search(r"Risk levels: (.*)\.", prompt).group(1)))
            block = prompt.split("do not repeat them:", 1)[1].split("- Give one sentence")[0] \
                if "do not repeat them:" in prompt else ""
            tried = set(re.findall(r"^- (\w+): ", block, re.MULTILINE))
            fresh = sorted((c for c in commands if c not in tried), key=lambda c: (RISK_RANK[risks[c]], c))
            command = (fresh or commands)[0]
            return json.dumps({
                "command": command, "server_id": re.search(r'"server_id" must be (SRV-\d+)', prompt).group(1),
                "runbook_id": re.search(r'"runbook_id" must be one of: ([\w-]+)', prompt).group(1),
                "reason": f"The runbook lists {command} as a remediation step."})
        raise AssertionError(f"unexpected agent: {system[:60]}")

    return respond


class AutoApprover:
    """A human who approves everything, every time."""

    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        pass

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        return "approved"

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        return approval.issue(incident_id, command, server_id, 900)


class Rejecter:
    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        pass

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        return "rejected"

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        return None


class Manual:
    """Decisions arrive later, like the approval endpoint."""

    def __init__(self) -> None:
        self.decisions: dict[tuple[str, str, str], str] = {}

    def decide(self, incident_id: str, command: str, server_id: str, decision: str) -> None:
        self.decisions[(incident_id, command, server_id)] = decision

    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        self.decisions.pop((incident_id, command, server_id), None)

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        return self.decisions.get((incident_id, command, server_id), "pending")

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        if self.status(incident_id, command, server_id) != "approved":
            return None
        return approval.issue(incident_id, command, server_id, 900)


def fast_config(config: dict[str, Any]) -> dict[str, Any]:
    """Model limits that never make a test wait."""
    for limits in config["llm"]["limits"].values():
        limits.update(min_interval_seconds=0, rpm=10_000, tpm=10**9, daily_cap=10_000, rpd=10_000)
    return config
