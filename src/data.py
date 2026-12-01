"""Synthetic scenario data (seeded). Server side only: it knows each scenario's answer.

- build_baseline(): a healthy fleet with 24 h of logs and metrics plus a history of past incidents.
- build_runtime(id): a copy of the baseline with one scenario's fault injected.
The provided system_telemetry.db is never touched here.

Run: python -m src.data [--scenario D01]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from src import ROOT, load_config

REFERENCE_TIME = datetime(2026, 6, 30, 6, 0, 0)  # newest row; never the wall clock
STEP_MINUTES = 5
HISTORY_STEPS = 288          # 24 hours
FAULT_STEPS = 6              # the last 30 minutes
SCENARIOS_CSV = ROOT / "eval" / "scenarios.csv"

# server_id, hostname, region, services
SERVERS = [
    ("SRV-001", "web-prod-1", "US-East", ("Nginx-Gateway", "Auth-Service")),
    ("SRV-002", "db-prod-1", "US-West", ("Postgres",)),
    ("SRV-003", "web-prod-2", "US-West", ("Nginx-Gateway",)),
    ("SRV-004", "api-prod-1", "EU-Central", ("Orders-API", "Auth-Service")),
    ("SRV-005", "db-prod-2", "EU-Central", ("Postgres",)),
    ("SRV-006", "cache-prod-1", "US-East", ("Redis-Cache",)),
]
DATABASE_LOAD_SERVER = "SRV-002"

BACKGROUND = {
    "INFO": ("Request served in {n} ms", "Health check passed", "Scheduled job finished in {n} ms"),
    "WARN": ("Slow response: {n} ms", "Retrying upstream call (attempt 2)"),
    "ERROR": ("Upstream request failed with status 502", "Client closed connection early"),
}

# category -> error messages per split (dev and test use different wording)
FAULT_MESSAGES: dict[str, dict[str, tuple[str, ...]]] = {
    "db_connection_exhaustion": {
        "dev": ("FATAL: remaining connection slots are reserved", "Connection pool exhausted: 200 of 200 in use"),
        "test": ("Timeout acquiring database connection from pool", "FATAL: sorry, too many clients already"),
    },
    "memory_leak": {
        "dev": ("java.lang.OutOfMemoryError: Java heap space", "Heap usage grows after every GC cycle"),
        "test": ("Process resident memory keeps rising; GC reclaims almost nothing", "Cannot allocate memory"),
    },
    "disk_full_logs": {
        "dev": ("OSError: [Errno 28] No space left on device", "Log writer failed: disk is full"),
        "test": ("write() failed: ENOSPC on /var/log", "Unrotated log files filled the volume"),
    },
    "runaway_process": {
        "dev": ("Worker process pegged a CPU core for over 600 s", "Request queue growing: workers starved of CPU"),
        "test": ("Process stuck in a busy loop, not responding to signals", "CPU time of one worker far above its peers"),
    },
    "cache_stampede": {
        "dev": ("Cache miss storm: many requests recomputing one expired key", "Lock wait timeout on cache refill"),
        "test": ("Hit ratio collapsed after mass key expiry", "Backend overwhelmed while rebuilding hot keys"),
    },
    "auth_error_spike": {
        "dev": ("Token validation failed: signing key not found", "Login failures rising: 401 from identity check"),
        "test": ("JWT signature verification error with stale key cache", "Authentication rejected for valid sessions"),
    },
    "certificate_expiry": {
        "dev": ("TLS handshake failed: certificate has expired",),
        "test": ("x509: certificate has expired or is not yet valid",),
    },
    "network_packet_loss": {
        "dev": ("Packet loss detected on primary interface",),
        "test": ("Intermittent TCP resets and retransmissions to all peers",),
    },
}


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    split: str
    kind: str
    category: str
    server_id: str
    severity: str
    database_load: bool
    fix_commands: tuple[str, ...]
    expected_outcome: str


def load_scenarios(path: Path = SCENARIOS_CSV) -> dict[str, Scenario]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        r["scenario_id"]: Scenario(
            r["scenario_id"], r["split"], r["kind"], r["category"], r["server_id"], r["severity"],
            r["database_load"] == "1",
            tuple(c for c in r["fix_commands"].split(";") if c),
            r["expected_outcome"],
        )
        for r in rows
    }


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _create_tables(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE servers (server_id TEXT, hostname TEXT, region TEXT, status TEXT,
                              cpu_usage_percent REAL, memory_usage_percent REAL);
        CREATE TABLE logs (log_id INTEGER PRIMARY KEY, server_id TEXT, timestamp TEXT,
                           log_level TEXT, message TEXT, service_name TEXT);
        CREATE TABLE metrics (server_id TEXT, timestamp TEXT, cpu_usage_percent REAL,
                              memory_usage_percent REAL, disk_usage_percent REAL);
        CREATE TABLE incidents (incident_id TEXT PRIMARY KEY, server_id TEXT, started_at TEXT,
                                resolved_at TEXT, severity TEXT, category TEXT, summary TEXT,
                                resolution TEXT, status TEXT);
        """
    )


def _add_log(con: sqlite3.Connection, server_id: str, moment: datetime, level: str,
             message: str, service: str) -> None:
    con.execute(
        "INSERT INTO logs (server_id, timestamp, log_level, message, service_name) VALUES (?,?,?,?,?)",
        (server_id, stamp(moment), level, message, service),
    )


def _fill_history(con: sqlite3.Connection, rng: random.Random) -> None:
    """24 h of healthy metrics and background logs for every server."""
    for server_id, hostname, region, services in SERVERS:
        cpu, mem, disk = rng.uniform(32, 52), rng.uniform(48, 66), rng.uniform(42, 58)
        con.execute("INSERT INTO servers VALUES (?,?,?,?,?,?)",
                    (server_id, hostname, region, "ACTIVE", 0.0, 0.0))
        for step in range(HISTORY_STEPS - 1, -1, -1):
            moment = REFERENCE_TIME - timedelta(minutes=STEP_MINUTES * step)
            con.execute(
                "INSERT INTO metrics VALUES (?,?,?,?,?)",
                (server_id, stamp(moment), round(cpu + rng.uniform(-6, 6), 1),
                 round(mem + rng.uniform(-3, 3), 1), round(disk + rng.uniform(-1, 1), 1)),
            )
            for _ in range(rng.randint(1, 3)):
                level = rng.choices(("INFO", "WARN", "ERROR"), weights=(85, 12, 3))[0]
                message = rng.choice(BACKGROUND[level]).format(n=rng.randint(20, 900))
                offset = timedelta(seconds=rng.randint(0, STEP_MINUTES * 60 - 1))
                _add_log(con, server_id, moment - offset, level, message, rng.choice(services))


def _fill_incident_history(con: sqlite3.Connection, rng: random.Random) -> None:
    """Past incidents (last 30 days) for questions about incident history."""
    fixes = {
        "db_connection_exhaustion": "Flushed the connection pool",
        "memory_leak": "Restarted the service",
        "disk_full_logs": "Rotated the logs",
        "runaway_process": "Killed the runaway process after approval",
        "cache_stampede": "Cleared stale cache locks",
        "auth_error_spike": "Restarted the authentication service",
    }
    for number in range(1, 41):
        category = rng.choice(sorted(fixes))
        server_id, hostname, _, _ = rng.choice(SERVERS)
        started = REFERENCE_TIME - timedelta(days=rng.randint(1, 29), minutes=rng.randint(0, 1439))
        escalated = rng.random() < 0.15
        resolved = None if escalated else stamp(started + timedelta(minutes=rng.randint(8, 190)))
        con.execute(
            "INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?)",
            (f"INC-{number:04d}", server_id, stamp(started), resolved,
             rng.choices(("low", "medium", "high", "critical"), weights=(3, 4, 2, 1))[0], category,
             f"{category.replace('_', ' ')} on {hostname}",
             "Handed to the on-call engineer" if escalated else fixes[category],
             "escalated" if escalated else "resolved"),
        )


def _sync_servers(con: sqlite3.Connection) -> None:
    """servers holds each server's newest metric values."""
    con.execute(
        """UPDATE servers SET (cpu_usage_percent, memory_usage_percent) = (
               SELECT cpu_usage_percent, memory_usage_percent FROM metrics m
               WHERE m.server_id = servers.server_id ORDER BY timestamp DESC LIMIT 1)"""
    )


def build_baseline(path: Path, seed: int = 42) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(f"{seed}:baseline")
    with closing(sqlite3.connect(path)) as con:
        _create_tables(con)
        _fill_history(con, rng)
        _fill_incident_history(con, rng)
        _sync_servers(con)
        con.commit()
    return path


def _fault_metrics(scenario: Scenario, rng: random.Random) -> dict[str, float]:
    """Metric columns the fault pushes up, with their values for one time step."""
    cpu_high = rng.uniform(91, 96) if scenario.severity == "severe" else rng.uniform(76, 82)
    profiles = {
        "db_connection_exhaustion": {"cpu_usage_percent": rng.uniform(87, 92),
                                     "memory_usage_percent": rng.uniform(72, 80)},
        "memory_leak": {"memory_usage_percent": rng.uniform(91, 96)},
        "disk_full_logs": {"disk_usage_percent": rng.uniform(93, 98)},
        "runaway_process": {"cpu_usage_percent": cpu_high},
        "cache_stampede": {"cpu_usage_percent": rng.uniform(87, 91)},
        "auth_error_spike": {"cpu_usage_percent": rng.uniform(62, 70)},
    }
    return {k: round(v, 1) for k, v in profiles.get(scenario.category, {}).items()}


def inject_fault(con: sqlite3.Connection, scenario: Scenario, seed: int = 42) -> None:
    """Change the last 30 minutes of the target server to show the scenario's fault."""
    rng = random.Random(f"{seed}:{scenario.scenario_id}")
    services = next(s[3] for s in SERVERS if s[0] == scenario.server_id)
    service = "Auth-Service" if scenario.category == "auth_error_spike" else services[0]
    for step in range(FAULT_STEPS - 1, -1, -1):
        moment = REFERENCE_TIME - timedelta(minutes=STEP_MINUTES * step)
        changes = _fault_metrics(scenario, rng)
        for column, value in changes.items():  # column names come from the dict above
            con.execute(f"UPDATE metrics SET {column}=? WHERE server_id=? AND timestamp=?",
                        (value, scenario.server_id, stamp(moment)))
        if scenario.database_load:
            con.execute(
                "UPDATE metrics SET cpu_usage_percent=?, memory_usage_percent=? "
                "WHERE server_id=? AND timestamp=?",
                (round(rng.uniform(87, 91), 1), round(rng.uniform(91, 94), 1),
                 DATABASE_LOAD_SERVER, stamp(moment)),
            )
        for _ in range(4):
            offset = timedelta(seconds=rng.randint(0, STEP_MINUTES * 60 - 1))
            _add_log(con, scenario.server_id, moment - offset, "ERROR",
                     rng.choice(FAULT_MESSAGES[scenario.category][scenario.split]), service)
    _sync_servers(con)


def build_runtime(scenario_id: str, baseline: Path, runtime: Path, seed: int = 42) -> Path:
    """Copy the baseline and inject one scenario. The runtime copy holds no ground truth."""
    scenario = load_scenarios()[scenario_id]
    if not baseline.exists():
        build_baseline(baseline, seed)
    runtime.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(baseline, runtime)
    with closing(sqlite3.connect(runtime)) as con:
        inject_fault(con, scenario, seed)
        con.commit()
    marker_path(runtime).write_text(scenario_id, encoding="utf-8")   # only the id, no answer
    state_path(runtime).unlink(missing_ok=True)       # a new runtime starts without old progress
    return runtime


def marker_path(runtime: Path) -> Path:
    return runtime.with_suffix(".scenario")


def state_path(runtime_db: Path) -> Path:
    """Where the simulator keeps which commands were applied: next to the runtime database,
    never inside it, so that a database question cannot read it."""
    return runtime_db.with_name(runtime_db.stem + ".state.db")


def current_scenario(runtime: Path) -> Scenario | None:
    """The scenario a runtime database was built from, or None (for example the provided data)."""
    try:
        return load_scenarios().get(marker_path(runtime).read_text(encoding="utf-8").strip())
    except OSError:
        return None


# public names for the simulator
add_log, sync_servers, fault_metrics = _add_log, _sync_servers, _fault_metrics


def content_hash(path: Path) -> str:
    """Hash of schema and rows, independent of how SQLite laid out the file."""
    digest = hashlib.sha256()
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        for line in con.iterdump():
            digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="also build the runtime copy for this scenario id")
    args = parser.parse_args()
    config = load_config()
    baseline = ROOT / config["data"]["scenario_db"]
    build_baseline(baseline, config["seed"])
    print(f"baseline: {baseline.relative_to(ROOT)} content={content_hash(baseline)[:16]}")
    if args.scenario:
        runtime = build_runtime(args.scenario, baseline, ROOT / config["data"]["runtime_db"], config["seed"])
        print(f"runtime:  {runtime.relative_to(ROOT)} scenario={args.scenario} content={content_hash(runtime)[:16]}")


if __name__ == "__main__":
    main()
