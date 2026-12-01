"""Simulated command execution. Server side. Nothing here runs a real command.

A deterministic state machine over the runtime database: each scenario has a known set of fixing
commands. Applying one that is not in the set changes nothing; once every fixing command has been
applied the target server returns to healthy. Either way time moves on by half an hour, so an
unfixed fault keeps producing errors and a fixed one stops. The agents are never told which it was:
they have to verify through telemetry. For that reason the bookkeeping lives in its own file next
to the runtime database, never inside it, where a database question could read it.

Data pack (no scenario): commands are accepted and nothing changes.
"""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from src.data import (FAULT_MESSAGES, FAULT_STEPS, SERVERS, STEP_MINUTES, Scenario, add_log,
                      current_scenario, fault_metrics, stamp, state_path, sync_servers)

HEALTHY = {"cpu_usage_percent": 40.0, "memory_usage_percent": 55.0, "disk_usage_percent": 50.0}
LOCK_TIMEOUT_SECONDS = 10


def _load(con: sqlite3.Connection) -> dict:
    """The state, from the attached state file (schema `sim`)."""
    con.execute("CREATE TABLE IF NOT EXISTS sim.sim_state (key TEXT PRIMARY KEY, value TEXT)")
    row = dict(con.execute("SELECT key, value FROM sim.sim_state").fetchall())
    return {"applied": json.loads(row.get("applied", "[]")), "tick": int(row.get("tick", 0)),
            "requests": json.loads(row.get("requests", "{}"))}


def _save(con: sqlite3.Connection, state: dict) -> None:
    con.executemany("INSERT OR REPLACE INTO sim.sim_state VALUES (?, ?)",
                    [("applied", json.dumps(state["applied"])), ("tick", str(state["tick"])),
                     ("requests", json.dumps(state["requests"]))])


def lookup(request_id: str, runtime_db: Path) -> dict | None:
    """What was done for this request id (command, server, output), or None if nothing was."""
    path = state_path(runtime_db)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        try:
            row = con.execute("SELECT value FROM sim_state WHERE key = 'requests'").fetchone()
        except sqlite3.Error:
            return None
    return json.loads(row[0]).get(request_id) if row else None


def is_healed(scenario: Scenario, applied: list[str]) -> bool:
    return bool(scenario.fix_commands) and set(scenario.fix_commands) <= set(applied)


def _advance(con: sqlite3.Connection, scenario: Scenario, healed: bool, tick: int, seed: int) -> None:
    """Add the next half hour of metrics and logs for every server."""
    rng = random.Random(f"{seed}:{scenario.scenario_id}:tick{tick}")
    latest = datetime.fromisoformat(con.execute("SELECT max(timestamp) FROM metrics").fetchone()[0])
    columns = tuple(HEALTHY)
    for server_id, _, _, services in SERVERS:
        last = dict(zip(columns, con.execute(
            "SELECT cpu_usage_percent, memory_usage_percent, disk_usage_percent FROM metrics "
            "WHERE server_id = ? ORDER BY timestamp DESC LIMIT 1", (server_id,)).fetchone()))
        faulty = server_id == scenario.server_id and not healed
        service = "Auth-Service" if scenario.category == "auth_error_spike" else services[0]
        for step in range(1, FAULT_STEPS + 1):
            moment = latest + timedelta(minutes=STEP_MINUTES * step)
            values = dict(last)
            if server_id == scenario.server_id:
                if healed:
                    values = {c: round(HEALTHY[c] + rng.uniform(-3, 3), 1) for c in columns}
                else:
                    values.update(fault_metrics(scenario, rng))
            con.execute("INSERT INTO metrics VALUES (?,?,?,?,?)", (
                server_id, stamp(moment), values["cpu_usage_percent"],
                values["memory_usage_percent"], values["disk_usage_percent"]))
            if faulty:
                for _ in range(4):
                    offset = timedelta(seconds=rng.randint(0, STEP_MINUTES * 60 - 1))
                    add_log(con, server_id, moment - offset, "ERROR",
                            rng.choice(FAULT_MESSAGES[scenario.category][scenario.split]), service)
            else:
                add_log(con, server_id, moment - timedelta(seconds=rng.randint(0, 200)), "INFO",
                        "Health check passed", service)
    sync_servers(con)


def apply(command: str, server_id: str, runtime_db: Path | None, seed: int = 42,
          request_id: str | None = None, incident_id: str | None = None) -> str:
    """Pretend to run `command` on `server_id` and return what a terminal would show.

    runtime_db is None when the database that was checked is not the runtime database:
    then nothing changes. With a request_id the step happens at most once: asking again with the
    same id (after a crash, say) returns the first output and changes nothing.
    """
    hostname = next((s[1] for s in SERVERS if s[0] == server_id), server_id)
    output = f"[simulated] {command} on {hostname}: completed"
    if runtime_db is None or not runtime_db.is_file():
        return output
    scenario = current_scenario(runtime_db)
    if scenario is None:
        return output
    # One transaction across both files: the telemetry and the state are written together or not at
    # all, and BEGIN IMMEDIATE lets one apply at a time through, so ticks cannot interleave.
    with closing(sqlite3.connect(runtime_db, timeout=LOCK_TIMEOUT_SECONDS, isolation_level=None)) as con:
        con.execute("ATTACH DATABASE ? AS sim", (str(state_path(runtime_db)),))
        con.execute("BEGIN IMMEDIATE")
        try:
            state = _load(con)
            seen = state["requests"].get(request_id) if request_id else None
            if seen is not None:                       # decided inside the lock, so it cannot race
                con.execute("ROLLBACK")
                if (seen["command"], seen["server"], seen.get("incident")) != (command, server_id, incident_id):
                    raise ValueError("this request id was used for another action")
                return seen["output"]
            if server_id == scenario.server_id and command in scenario.fix_commands \
                    and command not in state["applied"]:
                state["applied"].append(command)
            state["tick"] += 1
            if request_id:
                state["requests"][request_id] = {"command": command, "server": server_id,
                                                 "incident": incident_id, "output": output}
            _advance(con, scenario, is_healed(scenario, state["applied"]), state["tick"], seed)
            _save(con, state)
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    return output
