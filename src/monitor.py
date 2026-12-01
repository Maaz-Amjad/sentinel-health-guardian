"""The Monitor. Agent side: it works only on what get_system_logs returned.

Detection is plain Python: metric thresholds, and an error-rate check per server that compares the
newest 15-minute window with the server's own history using a robust z-score (median and median
absolute deviation, so earlier faulty windows do not hide a fault). The model only writes the summary.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import BaseModel

from src.agents import MONITOR, run_role
from src.grounding import validate
from src.llm import Budget, LLMClient, LLMUnavailable
from src.observability import log_event

MIN_BASELINE_WINDOWS = 8      # fewer earlier windows than this: no error-rate judgement
METRICS = (("cpu_usage_percent", "cpu_critical_percent", "cpu"),
           ("memory_usage_percent", "memory_critical_percent", "memory"),
           ("disk_usage_percent", "disk_critical_percent", "disk"))


@dataclass(frozen=True)
class Anomaly:
    server_id: str
    hostname: str
    kind: str            # cpu | memory | disk | error_rate
    value: float
    limit: float         # the threshold, or the typical error count for error_rate
    score: float         # how far past the limit (ratio), or the robust z-score


class Summary(BaseModel):
    summary: str


def error_series(telemetry: dict[str, Any], server_id: str) -> list[int]:
    """ERROR counts per window, newest first. Windows without logs count as zero, but only back
    to the server's first log: before that there is no data, not zero errors."""
    history = telemetry.get("history_by_server", {}).get(server_id, 0)
    counts = {w["windows_ago"]: w["errors"] for w in telemetry.get("error_windows", [])
              if w["server_id"] == server_id}
    return [int(counts.get(i, 0)) for i in range(history)]


def robust_z(current: float, baseline: list[int]) -> tuple[float, float]:
    """(z-score, typical value) of `current` against the baseline, scale floored at 1 error."""
    typical = statistics.median(baseline)
    mad = statistics.median(abs(x - typical) for x in baseline)
    return (current - typical) / max(1.4826 * mad, 1.0), typical


def detect(telemetry: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Anomalies across all servers in the telemetry, and which server to look at first."""
    limits = config["monitor"]
    anomalies: list[Anomaly] = []
    notes: list[str] = []
    for row in telemetry.get("all_servers", telemetry.get("servers", [])):
        sid, host = row["server_id"], row.get("hostname", row["server_id"])
        for column, limit_key, kind in METRICS:
            value = row.get(column)
            if value is not None and value >= limits[limit_key]:
                anomalies.append(Anomaly(sid, host, kind, float(value), float(limits[limit_key]),
                                         round(value / limits[limit_key], 3)))
        series = error_series(telemetry, sid)
        if len(series) < MIN_BASELINE_WINDOWS + 1:
            if series or sid in telemetry.get("history_by_server", {}):
                notes.append(f"{host}: not enough log history to judge its error rate")
            continue
        z, typical = robust_z(series[0], series[1:])
        if series[0] >= limits["min_errors_in_window"] and z >= limits["error_zscore"]:
            anomalies.append(Anomaly(sid, host, "error_rate", float(series[0]), float(typical), round(z, 2)))
    errors = sorted((a for a in anomalies if a.kind == "error_rate"), key=lambda a: (-a.score, a.server_id))
    others = sorted((a for a in anomalies if a.kind != "error_rate"), key=lambda a: (-a.score, a.server_id))
    ranked = errors + others
    return {"anomalies": [asdict(a) for a in anomalies], "primary": ranked[0].server_id if ranked else None,
            "notes": notes, "reference_time": telemetry.get("reference_time")}


def template_summary(detection: dict[str, Any]) -> str:
    if not detection["anomalies"]:
        return "No anomalies detected."
    parts = []
    for a in detection["anomalies"]:
        if a["kind"] == "error_rate":
            parts.append(f"{a['hostname']} ({a['server_id']}): {a['value']:g} errors in the latest window "
                         f"(typically {a['limit']:g})")
        else:
            parts.append(f"{a['hostname']} ({a['server_id']}): {a['kind']} at {a['value']:g} "
                         f"(threshold {a['limit']:g})")
    return "; ".join(parts) + "."


TASK = """\
Write a short summary (at most three sentences) of these detected anomalies for an on-call engineer.
Mention every affected server by its ID and hostname and the values as given. Do not guess causes.
Use only the data below.

Detected anomalies (JSON):
{anomalies}"""


def summarise(detection: dict[str, Any], client: LLMClient, budget: Budget | None = None) -> dict[str, Any]:
    """One model call for the wording; the template is used when there is nothing to say, when the
    model is unavailable, or when its text names something that is not in the detection."""
    if not detection["anomalies"]:
        return {"summary": template_summary(detection), "source": "template", "llm_calls": 0}
    data = json.dumps(detection["anomalies"], sort_keys=True)
    try:
        reply = run_role(MONITOR, TASK.format(anomalies=data), 'A JSON object with key "summary".',
                         client, schema=Summary, budget=budget)
        text = Summary.model_validate_json(reply.text).summary.strip()
    except LLMUnavailable as exc:
        log_event("monitor_degraded", "warning", reason=type(exc).__name__)
        return {"summary": template_summary(detection), "source": "template", "llm_calls": 1}
    problems = validate(text, data)
    named = {a["server_id"].lower() for a in detection["anomalies"]}
    if not text or problems or not named <= {w.lower() for w in text.replace("(", " ").replace(")", " ")
                                             .replace(",", " ").replace(".", " ").split()}:
        log_event("grounding_failed", "warning", where="monitor", problems=problems or ["server missing"])
        return {"summary": template_summary(detection), "source": "template", "llm_calls": 1}
    return {"summary": text, "source": "model", "llm_calls": 1}
