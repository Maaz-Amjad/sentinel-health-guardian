"""Read-only SQLite access. Server side only.

Three layers keep a query from changing anything: the file is opened with mode=ro, an authorizer
allows only reads, and a progress handler stops long queries.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import ROOT, load_config

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   sqlite3.SQLITE_RECURSIVE}


class QueryError(Exception):
    """A query was refused, failed or took too long."""


@dataclass(frozen=True)
class Result:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool


def connect_ro(path: Path) -> sqlite3.Connection:
    """Open an existing database read-only. A missing file is an error, never created."""
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _authorize(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
    if action not in ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def run_select(path: Path, sql: str, params: Sequence[Any] = (), max_rows: int = 200,
               timeout_seconds: float = 2.0) -> Result:
    """Run one read statement and return at most max_rows rows."""
    with closing(connect_ro(path)) as con:
        deadline = time.monotonic() + timeout_seconds
        con.set_authorizer(_authorize)
        con.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            cursor = con.execute(sql, params)
            if cursor.description is None:
                raise QueryError("statement returns no rows; only SELECT is allowed")
            rows = cursor.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            if time.monotonic() > deadline:
                raise QueryError(f"query exceeded {timeout_seconds} s") from exc
            raise QueryError(str(exc)) from exc
        columns = [d[0] for d in cursor.description]
        return Result(columns, rows[:max_rows], len(rows) > max_rows)


def get_schema(path: Path) -> dict[str, list[tuple[str, str]]]:
    """Live schema: table -> [(column, type)]."""
    with closing(connect_ro(path)) as con:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name")]
        return {
            table: [(r[1], r[2]) for r in con.execute("SELECT * FROM pragma_table_info(?)", (table,))]
            for table in tables
        }


def reference_time(path: Path) -> str | None:
    """Newest log timestamp: "now" for relative questions. None if there are no logs."""
    return run_select(path, "SELECT max(timestamp) FROM logs").rows[0][0]


def active_db(config: dict[str, Any] | None = None, root: Path = ROOT) -> Path:
    """The database the tools read, from config data.source."""
    data = (config or load_config())["data"]
    if data["source"] == "provided":
        return root / data["provided_db"]
    if data["source"] == "scenario":
        runtime = root / data["runtime_db"]
        return runtime if runtime.exists() else root / data["scenario_db"]
    raise ValueError(f"unknown data.source: {data['source']!r}")
