"""The command policy. Server side, enforced inside execute_system_command.

Rules, in order, the first that applies wins (tech_spec section 6). The policy fails closed: an
unknown server, missing telemetry or any error while deciding blocks the command. Neither an agent
nor the chat can skip it, and a model cannot argue with it.

  P0 unknown server, missing telemetry, or an error          -> blocked
  P1 command not in the policy table                         -> blocked
  P2 high risk while the target or a database server is critical -> blocked (even with approval)
  P3 high risk without a runbook that supports it            -> blocked
  P4 medium or high risk without a valid, unused approval     -> approval_required
  P5 otherwise                                               -> executed
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import approval
from src.db import QueryError, get_schema, reference_time, run_select
from src.observability import log_event

ERROR_WINDOW_MINUTES = 30


@dataclass(frozen=True)
class Decision:
    status: str                 # executed | blocked | approval_required
    rule: str                   # the rule that decided
    risk: str | None
    message: str
    nonce: str | None = None     # the approval spent by an executed command, so it can be returned


class UsedTokens:
    """Approval tokens that have been spent. A token works once."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def consume(self, nonce: str) -> bool:
        """True if the nonce was unused (and is now spent)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as con:
            con.execute("CREATE TABLE IF NOT EXISTS used (nonce TEXT PRIMARY KEY)")
            try:
                con.execute("INSERT INTO used VALUES (?)", (nonce,))
                con.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def release(self, nonce: str) -> None:
        """Give an approval back: the command it was spent on did not run."""
        with closing(sqlite3.connect(self.path, timeout=10)) as con:
            con.execute("DELETE FROM used WHERE nonce = ?", (nonce,))
            con.commit()


def _servers(db: Path) -> dict[str, dict[str, Any]] | None:
    """Servers by id, or None if the table lists a server twice (then nothing can be trusted)."""
    result = run_select(db, "SELECT server_id, hostname, cpu_usage_percent, memory_usage_percent "
                            "FROM servers")
    if len({r[0] for r in result.rows}) != len(result.rows):
        return None
    return {r[0]: {"hostname": r[1], "cpu": r[2], "memory": r[3]} for r in result.rows}


def _is_critical(server: dict[str, Any], limits: dict[str, float]) -> bool:
    return server["cpu"] >= limits["cpu_critical_percent"] or server["memory"] >= limits["memory_critical_percent"]


def _disk(db: Path, server_id: str) -> float | None:
    if "metrics" not in get_schema(db):
        return None
    rows = run_select(db, "SELECT disk_usage_percent FROM metrics WHERE server_id = ? "
                          "ORDER BY timestamp DESC LIMIT 1", (server_id,)).rows
    return rows[0][0] if rows else None


def _recent_errors(db: Path, server_id: str) -> list[str]:
    now = reference_time(db)
    if now is None:
        return []
    from datetime import datetime, timedelta

    since = str(datetime.fromisoformat(now) - timedelta(minutes=ERROR_WINDOW_MINUTES))
    return [r[0] for r in run_select(
        db, "SELECT message FROM logs WHERE server_id = ? AND log_level = 'ERROR' AND timestamp >= ?",
        (server_id, since), max_rows=500).rows]


_OPERATORS = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b,
              "<": lambda a, b: a < b}


def signals_match(signals: tuple[dict[str, Any], ...] | list[dict[str, Any]], metrics: dict[str, Any],
                  errors: list[str]) -> bool:
    """Every metric signal holds, and if the runbook lists log patterns, one of them appears in a
    recent error message. A missing metric does not match."""
    for signal in signals:
        if "metric" in signal:
            value = metrics.get(signal["metric"])
            if value is None or not _OPERATORS[signal["op"]](value, signal["value"]):
                return False
    patterns = [s["log"] for s in signals if "log" in s]
    return not patterns or any(re.search(p, m, re.IGNORECASE) for p in patterns for m in errors)


def runbook_supports(kb: Any, runbook_id: str, command: str, db: Path, server_id: str,
                     server: dict[str, Any]) -> bool:
    """The runbook exists, lists the command, and its signals hold for this server right now."""
    runbook = kb.by_id.get(runbook_id) if kb is not None else None
    if runbook is None or command not in runbook.commands:
        return False
    if not any("metric" in signal for signal in runbook.signals):
        return False        # words in a log line alone are too weak to support a risky command
    metrics = {"cpu_usage_percent": server["cpu"], "memory_usage_percent": server["memory"],
               "disk_usage_percent": _disk(db, server_id)}
    return signals_match(runbook.signals, metrics, _recent_errors(db, server_id))


def decide(command: str, server_id: str, incident_id: str, runbook_id: str, approval_token: str | None,
           config: dict[str, Any], db: Path, kb: Any, ledger: UsedTokens,
           now: float | None = None) -> Decision:
    """Decide whether a command may run. Never raises."""
    try:
        decision = _decide(command, server_id, incident_id, runbook_id, approval_token, config,
                           db, kb, ledger, now)
    except Exception as exc:  # noqa: BLE001 - fail closed
        decision = Decision("blocked", "P0", None, f"policy error ({type(exc).__name__}); nothing was run")
    if decision.status != "executed":
        log_event("command_not_run", "warning", command=command, server=server_id, incident=incident_id,
                  status=decision.status, rule=decision.rule, reason=decision.message)
    return decision


def _decide(command: str, server_id: str, incident_id: str, runbook_id: str, token: str | None,
            config: dict[str, Any], db: Path, kb: Any, ledger: UsedTokens, now: float | None) -> Decision:
    policy, limits = config["policy"], config["monitor"]
    try:
        servers = _servers(db)
    except (QueryError, FileNotFoundError, sqlite3.Error):
        return Decision("blocked", "P0", None, "telemetry is unavailable; nothing was run")
    if servers is None:
        return Decision("blocked", "P0", None, "the servers table lists a server twice; nothing was run")
    target = servers.get(server_id)
    if target is None:
        return Decision("blocked", "P0", None, f"unknown server {server_id!r}")
    ids = set(policy.get("database_server_ids", []))
    databases = {sid: s for sid, s in servers.items()
                 if sid in ids or re.match(policy["database_hostname_pattern"], str(s["hostname"] or ""),
                                           re.IGNORECASE)}
    check_databases = policy["block_high_risk_when_any_database_critical"]
    watched = {server_id: target} | (databases if check_databases else {})
    if any(s["cpu"] is None or s["memory"] is None for s in watched.values()):
        return Decision("blocked", "P0", None, "missing telemetry for the target or a database server")

    risk = policy["commands"].get(command)
    if risk is None:
        return Decision("blocked", "P1", None, f"{command!r} is not an allowed command")
    if risk not in ("low", "medium", "high"):
        risk = "high"                        # an unrecognised label is treated as the riskiest

    if risk == "high":
        if check_databases and not databases:
            return Decision("blocked", "P0", risk, "no database server could be identified, so the "
                            "load on the databases is unknown")
        critical = [s["hostname"] for s in watched.values() if _is_critical(s, limits)]
        if critical:
            return Decision("blocked", "P2", risk, f"high-risk command during critical load on "
                            f"{', '.join(sorted(critical))}; approval cannot override this")
        if not runbook_supports(kb, runbook_id, command, db, server_id, target):
            return Decision("blocked", "P3", risk, "no runbook supports this high-risk command here")

    nonce = None
    # medium and high always need approval; the config can only add more (low)
    if risk in ("medium", "high") or risk in policy["approval_required_for"]:
        nonce = approval.verify(token, incident_id, command, server_id)
        if nonce is None:
            return Decision("approval_required", "P4", risk, "a human must approve this command")
        if not ledger.consume(nonce):
            return Decision("approval_required", "P4", risk, "this approval was already used")
    return Decision("executed", "P5", risk, "allowed", nonce)
