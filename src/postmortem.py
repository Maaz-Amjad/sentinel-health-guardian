"""The post-mortem report. Agent side: built from the incident state only, with no model call.

Everything printed comes from what the loop recorded: the anomalies the Monitor found, the SQL that
ran, the commands tried and their results. A part the loop did not record is printed as "not
recorded". Nothing is filled in, so the report cannot say more than the evidence does.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

MAX_CELL = 160          # log-derived text is cut to one short line
MAX_ROWS = 10
FINISHED = ("resolved", "escalated", "no_anomaly")
NOT_RECORDED = "not recorded"


def cell(value: Any) -> str:
    """One safe table cell: a single capped line, with markdown table characters neutralised."""
    text = " ".join(str(value).split()).replace("|", "/").replace("`", "'")
    return text if len(text) <= MAX_CELL else text[: MAX_CELL - 1] + "…"


def fenced(sql: Any) -> str:
    """SQL for a code block, whole. A code fence inside it is broken so it cannot end the block."""
    return str(sql if sql is not None else NOT_RECORDED).strip().replace("```", "'''")


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    if not rows:
        return []
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return lines + [""]


def is_finished(state: dict[str, Any]) -> bool:
    return state.get("status") in FINISHED


def detection_section(state: dict[str, Any]) -> list[str]:
    detection = state.get("detection")
    out = ["## 1. Detection", ""]
    if not detection:
        return out + [f"Detection: {NOT_RECORDED}.", ""]
    anomalies = detection.get("anomalies", [])
    if not anomalies:
        return out + ["The Monitor found no anomaly.", ""]
    out += table(["Server", "Host", "Kind", "Value", "Limit or typical", "Score"],
                 [[a.get("server_id"), a.get("hostname"), a.get("kind"), a.get("value"), a.get("limit"),
                   a.get("score")] for a in anomalies])
    out.append(f"Primary server: {cell(state.get('server_id') or NOT_RECORDED)}.")
    summary = (state.get("summary") or {}).get("summary")
    if summary:
        out.append(f"Monitor summary: {cell(summary)}")
    return out + [""]


def sql_section(state: dict[str, Any]) -> list[str]:
    out = ["## 2. SQL used", ""]
    investigation = state.get("investigation")
    if investigation:
        out.append(f"Investigation question: {cell(investigation.get('question', NOT_RECORDED))}")
        out.append(f"Status: {cell(investigation.get('status', NOT_RECORDED))}.")
        if investigation.get("sql"):
            out += ["", "```sql", fenced(investigation["sql"]), "```"]
        columns, rows = investigation.get("columns") or [], (investigation.get("rows") or [])[:MAX_ROWS]
        if columns and rows:
            out += [""] + table([str(c) for c in columns], [list(r) for r in rows])
        elif investigation.get("status") != "ok":
            out.append(f"No rows: {cell(investigation.get('reason') or investigation.get('answer') or NOT_RECORDED)}")
        out.append("")
    else:
        out += [f"Investigation query: {NOT_RECORDED}.", ""]
    queries = state.get("queries") or []
    if queries:
        groups: dict[str, list[dict[str, Any]]] = {}
        for q in queries:
            groups.setdefault(fenced(q.get("sql")), []).append(q)
        out += [f"The loop ran {len(queries)} statements, {len(groups)} distinct. Each distinct statement is "
                "printed once, in full, with the steps that used it:", ""]
        for number, (sql, used) in enumerate(groups.items(), 1):
            steps = Counter(str(u.get("step")) for u in used)
            where = ", ".join(f"{cell(s)} x{n}" if n > 1 else cell(s) for s, n in steps.items())
            params = f"; parameters {cell(used[0]['params'])}" if len(used) == 1 and used[0].get("params") else ""
            out += [f"{number}. Used by: {where}{params}", "", "```sql", sql, "```", ""]
    else:
        out += [f"Telemetry queries: {NOT_RECORDED}.", ""]
    return out


def diagnosis_section(state: dict[str, Any]) -> list[str]:
    out = ["## 3. Diagnosis", ""]
    diagnosis = state.get("diagnosis")
    if not diagnosis:
        return out + [f"Diagnosis: {NOT_RECORDED}.", ""]
    out.append(f"- Category: {cell(diagnosis.get('category', NOT_RECORDED))}")
    out.append(f"- Root cause: {cell(diagnosis.get('root_cause') or NOT_RECORDED)}")
    out.append(f"- Source: {cell(diagnosis.get('source', NOT_RECORDED))}"
               f"{'' if diagnosis.get('actionable') else ' (not actionable: no command is run on this alone)'}")
    cited = diagnosis.get("cited_passages") or []
    out.append(f"- Cited runbook passages: {cell(', '.join(map(str, cited))) if cited else 'none'}")
    return out + [""]


def mitigation_section(state: dict[str, Any]) -> list[str]:
    out = ["## 4. Mitigation", ""]
    attempts = state.get("attempts") or []
    if not attempts:
        proposal = state.get("proposal")
        out.append("No command ran." if not proposal else
                   f"Proposed {cell(proposal.get('command'))} on {cell(proposal.get('server_id'))} "
                   f"({cell(proposal.get('risk', 'risk not recorded'))}); it did not run.")
        execution = state.get("execution")
        if execution:
            out.append(f"Server decision: {cell(execution.get('status'))}"
                       f"{' by rule ' + cell(execution['rule']) if execution.get('rule') else ''}.")
        return out + [""]
    out += table(["Attempt", "Command", "Server", "Result"],
                 [[a.get("attempt", i), a.get("command"), a.get("server_id"),
                   a.get("outcome", "executed, outcome not verified")] for i, a in enumerate(attempts, 1)])
    out.append("All commands are simulated: none reached an operating system.")
    return out + [""]


def verification_section(state: dict[str, Any]) -> list[str]:
    out = ["## 5. Verification and outcome", ""]
    verdict = state.get("verification")
    if verdict:
        out.append("Verification: " + (f"every detected anomaly cleared ({cell(', '.join(map(str, verdict.get('cleared') or [])))})."
                   if verdict.get("passed") else
                   f"failed, still anomalous: {cell(', '.join(map(str, verdict.get('remaining') or [])) or NOT_RECORDED)}."))
        if verdict.get("new"):
            out.append(f"New anomalies after the fix: {cell(', '.join(map(str, verdict['new'])))}.")
    else:
        out.append(f"Verification: {NOT_RECORDED} (no command ran, so there was nothing to verify).")
    out.append(f"Final status: **{cell(state.get('status', NOT_RECORDED))}**. Reason: {cell(state.get('reason') or NOT_RECORDED)}")
    return out + [""]


def timeline_section(state: dict[str, Any]) -> list[str]:
    events = state.get("events") or []
    if not events:
        return ["## 6. Timeline", "", f"Events: {NOT_RECORDED}.", ""]
    return ["## 6. Timeline", ""] + [f"{i}. {cell(e)}" for i, e in enumerate(events, 1)] + [""]


def render(state: dict[str, Any]) -> str:
    """The report as markdown. Raises ValueError for an incident that has not finished."""
    if not is_finished(state):
        raise ValueError(f"the incident is {state.get('status', 'unknown')}: no post-mortem until it ends")
    head = [f"# Post-mortem: {state.get('incident_id', NOT_RECORDED)}", "",
            "Synthetic data and simulated commands. Assembled by code from the recorded incident state. "
            "Quoted model text (the Monitor summary and the root cause) was checked against the tool output "
            "before it was recorded; the report itself is a template.", "",
            f"Model calls used by the loop: {state.get('llm_calls', NOT_RECORDED)}. "
            f"Attempts: {len(state.get('attempts') or [])}.", ""]
    parts = [head, detection_section(state), sql_section(state), diagnosis_section(state),
             mitigation_section(state), verification_section(state), timeline_section(state)]
    return "\n".join(line for part in parts for line in part).rstrip() + "\n"
