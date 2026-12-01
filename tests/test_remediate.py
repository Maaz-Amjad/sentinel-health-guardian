"""Proposals are checked in Python, and verification compares before and after."""

import json
from pathlib import Path

import pytest

from src import load_config
from src.llm import Budget, FakeTransport, LLMClient
from src.remediate import propose, verify

CONFIG = load_config()
DIAGNOSIS = {"category": "memory_leak", "root_cause": "Memory grows with uptime on web-prod-2.",
             "actionable": True, "source": "model"}
PASSAGES = [
    {"id": "memory-leak#remediation", "runbook": "memory-leak", "category": "memory_leak",
     "section": "Remediation", "commands": ["clear_cache", "restart_service"],
     "text": "Run clear_cache first. If memory stays high, run restart_service."},
    {"id": "disk-full-logs#remediation", "runbook": "disk-full-logs", "category": "disk_full_logs",
     "section": "Remediation", "commands": ["rotate_logs"], "text": "Run rotate_logs."},
]


def reply(**fields) -> str:
    base = {"command": "clear_cache", "server_id": "SRV-003", "runbook_id": "memory-leak",
            "reason": "The runbook lists clear_cache as the low-risk first step."}
    return json.dumps(base | fields)


def run(tmp_path: Path, outcome, diagnosis=DIAGNOSIS, attempts=None, budget=None):
    config = load_config()
    config["llm"]["max_backoff_retries"] = 0
    client = LLMClient(config, root=tmp_path, transport=FakeTransport([outcome]))
    return propose(diagnosis, PASSAGES, "SRV-003", CONFIG, client, attempts, budget), client


def test_a_good_proposal_carries_its_risk(tmp_path: Path) -> None:
    out, client = run(tmp_path, reply())
    assert out["status"] == "proposed" and out["proposal"]["command"] == "clear_cache"
    assert out["proposal"]["risk"] == "low" and out["llm_calls"] == 1
    prompt = client.transport.requests[0].prompt
    assert "clear_cache=low" in prompt and "restart_service=medium" in prompt
    assert "rotate_logs" not in prompt                  # only the diagnosed runbook is shown


@pytest.mark.parametrize("bad, fragment", [
    ({"command": "system_reboot"}, "not listed by the runbook"),     # in the table, but no runbook has it
    ({"command": "rotate_logs"}, "not listed by the runbook"),
    ({"command": "format_disk"}, "not in the policy table"),
    ({"server_id": "SRV-001"}, "wrong server"),
    ({"runbook_id": "disk-full-logs"}, "runbook not among"),
    ({"reason": "It will fix SRV-001 at 99 percent."}, "not in the data"),
    ({"reason": "   "}, "empty reason"),
])
def test_a_bad_proposal_becomes_no_action(tmp_path: Path, bad: dict, fragment: str) -> None:
    out, _ = run(tmp_path, reply(**bad))
    assert out["status"] == "no_action" and out["proposal"] is None
    assert any(fragment in p for p in out["problems"]), out["problems"]


def test_a_command_that_was_already_tried_is_refused(tmp_path: Path) -> None:
    attempts = [{"command": "clear_cache", "server_id": "SRV-003", "outcome": "memory still high"}]
    out, client = run(tmp_path, reply(), attempts=attempts)
    assert out["status"] == "no_action" and "already tried" in out["problems"][0]
    assert "clear_cache: memory still high" in client.transport.requests[0].prompt
    again, _ = run(tmp_path / "b", reply(command="restart_service",
                                         reason="restart_service is the next runbook step."), attempts=attempts)
    assert again["status"] == "proposed" and again["proposal"]["risk"] == "medium"


@pytest.mark.parametrize("diagnosis", [
    DIAGNOSIS | {"actionable": False},
    {"category": "unknown", "actionable": False},
    DIAGNOSIS | {"category": "cache_stampede"},             # no passages for that category
])
def test_no_call_without_an_actionable_diagnosis_and_a_runbook(tmp_path: Path, diagnosis: dict) -> None:
    out, client = run(tmp_path, reply(), diagnosis=diagnosis)
    assert out["status"] == "no_action" and out["llm_calls"] == 0 and client.transport.requests == []


@pytest.mark.parametrize("outcome", [ValueError("down"), "not json"])
def test_model_failure_proposes_nothing(tmp_path: Path, outcome) -> None:
    out, client = run(tmp_path, outcome)
    assert out["status"] == "no_action" and out["proposal"] is None and len(client.transport.requests) == 1


def test_budget_exhausted_proposes_nothing(tmp_path: Path) -> None:
    out, client = run(tmp_path, reply(), budget=Budget(max_calls=0))
    assert out["status"] == "no_action" and client.transport.requests == []


def anomaly(server: str, kind: str) -> dict:
    return {"server_id": server, "kind": kind}


def test_verify() -> None:
    before = {"anomalies": [anomaly("SRV-003", "error_rate"), anomaly("SRV-003", "disk")]}
    assert verify(before, {"anomalies": []}) == {
        "passed": True, "remaining": [], "cleared": ["SRV-003 disk", "SRV-003 error_rate"], "new": []}
    partial = verify(before, {"anomalies": [anomaly("SRV-003", "error_rate")]})
    assert partial["passed"] is False and partial["remaining"] == ["SRV-003 error_rate"]
    worse = verify(before, {"anomalies": [anomaly("SRV-005", "cpu")]})
    assert worse["passed"] is True and worse["new"] == ["SRV-005 cpu"]       # reported, not failed
    assert verify({"anomalies": []}, {"anomalies": []})["passed"] is False    # nothing was wrong to fix
