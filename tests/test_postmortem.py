"""The post-mortem: built from recorded state only, no model, nothing invented."""

import re

import pytest

from src.postmortem import NOT_RECORDED, cell, is_finished, render
from tests.test_graph import categories, real_kb, rig  # noqa: F401 (fixtures)

pytestmark = pytest.mark.anyio

RESOLVED = {
    "incident_id": "INC-20261201000000-ab12", "status": "resolved", "reason": "anomalies cleared after attempt 1",
    "server_id": "SRV-007", "llm_calls": 4, "attempt": 1,
    "detection": {"primary": "SRV-007", "anomalies": [
        {"server_id": "SRV-007", "hostname": "cache-prod-2", "kind": "memory", "value": 93.4, "limit": 90.0, "score": 1.04}]},
    "summary": {"summary": "SRV-007 memory is at 93.4 percent."},
    "investigation": {"question": "Count log entries for SRV-007.", "status": "ok",
                      "sql": "SELECT log_level, count(*) FROM logs WHERE server_id = 'SRV-007' GROUP BY log_level",
                      "columns": ["log_level", "n"], "rows": [["ERROR", 41], ["INFO", 12]]},
    "queries": [{"step": "monitor", "sql": "SELECT 1 FROM logs"}, {"step": "verify", "sql": "SELECT 2 FROM logs"}],
    "diagnosis": {"category": "memory_leak", "root_cause": "A leak grows until restart.", "source": "model",
                  "actionable": True, "cited_passages": ["rb-memory#fix"]},
    "attempts": [{"attempt": 1, "command": "restart_service", "server_id": "SRV-007", "outcome": "cleared"}],
    "verification": {"passed": True, "remaining": [], "cleared": ["SRV-007 memory"], "new": []},
    "events": ["monitor: 1 anomalies", "verify: passed"],
}


def test_a_resolved_incident_reports_what_was_recorded() -> None:
    text = render(RESOLVED)
    for fact in ("INC-20261201000000-ab12", "cache-prod-2", "93.4", "memory_leak", "rb-memory#fix",
                 "restart_service", "SELECT 2 FROM logs", "GROUP BY log_level", "cleared", "**resolved**"):
        assert fact in text, fact
    assert "Synthetic data and simulated commands" in text and "Assembled by code" in text


def test_every_number_in_the_report_comes_from_the_state() -> None:
    text = render(RESOLVED)
    source = repr(RESOLVED)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"INC-\d+-\w+|SRV-\d+|^\d+\. |^## \d\.|# ", "", text, flags=re.M)))
    allowed = set(re.findall(r"\d+(?:\.\d+)?", source)) | {"1", "2", "3", "4", "5", "6", "10"}
    assert numbers <= allowed, numbers - allowed


def test_a_part_the_loop_did_not_record_says_so() -> None:
    text = render({"incident_id": "INC-1", "status": "escalated", "reason": "telemetry is unavailable"})
    assert text.count(NOT_RECORDED) >= 5
    assert "No command ran." in text and "telemetry is unavailable" in text
    assert "memory_leak" not in text


def test_a_blocked_command_is_reported_with_its_rule() -> None:
    state = {"incident_id": "INC-2", "status": "escalated", "reason": "kill_process was not run (P2): too hot",
             "proposal": {"command": "kill_process", "server_id": "SRV-002", "risk": "high"},
             "execution": {"status": "blocked", "rule": "P2"}}
    text = render(state)
    assert "kill_process" in text and "by rule P2" in text and "it did not run" in text


def test_an_unfinished_incident_has_no_report() -> None:
    for status in ("running", "awaiting_approval", None):
        state = {"incident_id": "INC-3", **({"status": status} if status else {})}
        assert not is_finished(state)
        with pytest.raises(ValueError):
            render(state)


def test_log_derived_text_cannot_break_the_layout() -> None:
    nasty = {**RESOLVED, "investigation": {**RESOLVED["investigation"], "columns": ["m"],
             "rows": [["a | b\n## injected `x`" + "z" * 400]]}}
    text = render(nasty)
    line = next(ln for ln in text.splitlines() if ln.startswith("| a "))
    assert "\n" not in line and line.count("|") == 2 and len(line) < 200
    assert cell("x|y") == "x/y"


def test_sql_is_printed_whole_and_cannot_close_its_code_block() -> None:
    long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(80)) + " FROM logs -- ``` ## injected"
    text = render({**RESOLVED, "queries": [{"step": "monitor", "sql": long_sql, "params": [1700000000]}]})
    assert long_sql.replace("```", "'''") in text and "parameters [1700000000]" in text
    assert text.count("```") % 2 == 0


def test_repeated_statements_are_grouped_but_none_is_lost() -> None:
    same = "SELECT * FROM servers WHERE server_id = ?"
    queries = [{"step": "monitor", "sql": same, "params": ["SRV-001"]}, {"step": "monitor", "sql": same, "params": ["SRV-002"]},
               {"step": "verify", "sql": same, "params": ["SRV-001"]}, {"step": "verify", "sql": "SELECT 9 FROM logs"}]
    text = render({**RESOLVED, "queries": queries})
    assert text.count(same) == 1 and "SELECT 9 FROM logs" in text
    assert "4 statements, 2 distinct" in text and "monitor x2, verify" in text


async def test_real_incidents_produce_a_report(rig) -> None:  # noqa: F811
    for scenario in ("D01", "D02", "D06"):
        state, _ = await rig(scenario).run()
        text = render(state)
        assert state["incident_id"] in text and state["status"] in text
        for q in state["queries"]:
            assert str(q["sql"]).strip() in text
        for a in state["attempts"]:
            assert a["command"] in text


def test_every_printed_field_is_neutralised_not_only_table_cells() -> None:
    evil = "x\n## injected | `code`" + "y" * 300
    state = {**RESOLVED, "diagnosis": {**RESOLVED["diagnosis"], "category": evil, "source": evil, "cited_passages": [evil]},
             "investigation": {**RESOLVED["investigation"], "status": evil},
             "verification": {"passed": False, "remaining": [evil], "cleared": [evil], "new": [evil]},
             "status": "escalated", "proposal": {"command": evil, "server_id": evil, "risk": evil},
             "attempts": [], "execution": {"status": evil, "rule": evil}}
    text = render(state)
    assert "\n## injected" not in text and "`code`" not in text
    assert "y" * 161 not in text and "y" * 100 in text      # each field is cut to one capped line, not dropped
