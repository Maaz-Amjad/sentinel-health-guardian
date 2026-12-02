"""Read-only SQLite access. Server side only.

Three layers keep a query from changing anything: the file is opened with mode=ro, an authorizer
allows only reads, and a progress handler stops long queries.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import ROOT, load_config
from src.tracing import traced

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   sqlite3.SQLITE_RECURSIVE}
# Largest string or blob a query may build. The progress handler cannot interrupt a single
# function call, so this bounds how long and how big one call can get.
MAX_VALUE_BYTES = 20_000


# Functions allowed in a query written by a model. SQLite reports like/glob as functions too.
ALLOWED_FUNCTIONS = frozenset("""
    count sum total avg min max round abs length lower upper substr substring
    coalesce ifnull nullif iif like glob date time datetime julianday strftime unixepoch
    group_concat concat row_number rank dense_rank lag lead first_value last_value ntile
""".split())
# Not listed: trim, ltrim, rtrim, instr, replace. One call on long strings can run for seconds,
# and the progress handler cannot interrupt it.

TIME_FUNCTIONS = ("date", "time", "datetime", "julianday", "unixepoch", "strftime")
CLOCK_WORDS = {"now", "subsec", "subsecond"}      # time values that mean "now"
MACHINE_MODIFIERS = {"localtime", "utc"}          # depend on the machine's time zone

# Limits for SQL that did not come from this code
MAX_COLUMNS = 50
MAX_LIKE_PATTERN = 100
MAX_UNTRUSTED_RESULT_CHARS = 200_000
MAX_RESULT_CHARS = 5_000_000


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


def _guard_clock(con: sqlite3.Connection, helper: sqlite3.Connection) -> None:
    """Replace SQLite's time functions with ones that refuse the wall clock, however the
    argument was built. Results otherwise come from the real functions (on `helper`)."""
    def make(name: str) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            values = args[1:] if name == "strftime" else args
            words = [v.strip().lower() if isinstance(v, str) else v for v in values]
            if not words or words[0] in CLOCK_WORDS or MACHINE_MODIFIERS & set(words[1:]):
                raise ValueError("the wall clock is not available")
            marks = ",".join("?" * len(args))
            return helper.execute(f"SELECT {name}({marks})", args).fetchone()[0]

        return call

    for name in TIME_FUNCTIONS:
        con.create_function(name, -1, make(name), deterministic=True)


def _authorizer(allowed_tables: frozenset[str] | None, local_names: frozenset[str] = frozenset(),
                real_names: frozenset[str] = frozenset()) -> Callable[..., int]:
    """Reads only. With allowed_tables, also only those tables and ALLOWED_FUNCTIONS."""
    def authorize(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
        if action not in ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            name = (arg2 or "").lower()
            if name == "load_extension" or (allowed_tables is not None and name not in ALLOWED_FUNCTIONS):
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and allowed_tables is not None:
            # an empty table name is a column of a subquery's result
            if arg1 and arg1.lower() not in allowed_tables:
                # count(*) over a CTE reads no column of a name the query itself defined
                name = arg1.lower()
                own = (not arg2 and name in local_names and name not in real_names
                       and not name.startswith(("sqlite_", "pragma_")))
                if not own:
                    return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return authorize


@traced("sql_execute", "tool", inputs=lambda **kw: {"sql": kw.get("sql"), "max_rows": kw.get("max_rows")})
def run_select(path: Path, sql: str, params: Sequence[Any] = (), max_rows: int = 200,
               timeout_seconds: float = 2.0, allowed_tables: frozenset[str] | None = None,
               local_names: frozenset[str] = frozenset()) -> Result:
    """Run one read statement and return at most max_rows rows. Pass allowed_tables for any
    SQL that did not come from this code, and local_names for the CTEs it defines."""
    untrusted = allowed_tables is not None
    if untrusted and sql.lstrip().lower().startswith("explain"):
        raise QueryError("only SELECT is allowed")
    budget = MAX_UNTRUSTED_RESULT_CHARS if untrusted else MAX_RESULT_CHARS
    with closing(connect_ro(path)) as con, closing(sqlite3.connect(":memory:")) as helper:
        deadline = time.monotonic() + timeout_seconds
        too_slow = f"query exceeded {timeout_seconds} s"
        try:
            con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
            real_names: frozenset[str] = frozenset()
            if untrusted:
                real_names = frozenset(r[0].lower() for r in con.execute("SELECT name FROM sqlite_master"))
                con.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, MAX_COLUMNS)
                con.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, MAX_LIKE_PATTERN)
                _guard_clock(con, helper)
            con.set_authorizer(_authorizer(allowed_tables, local_names, real_names))
            con.set_progress_handler(lambda: int(time.monotonic() > deadline), 100)
            cursor = con.execute(sql, params)
            if cursor.description is None:
                raise QueryError("statement returns no rows; only SELECT is allowed")
            rows, size = [], 0
            for row in cursor:
                size += sum(len(v) if isinstance(v, (str, bytes)) else 8 for v in row)
                if size > budget:
                    raise QueryError("result is too large")
                if time.monotonic() > deadline:
                    raise QueryError(too_slow)
                rows.append(row)
                if len(rows) > max_rows:
                    break
        except (sqlite3.Error, sqlite3.Warning, ValueError, MemoryError, OverflowError) as exc:
            if time.monotonic() > deadline:
                raise QueryError(too_slow) from exc
            raise QueryError(str(exc)) from exc
        if time.monotonic() > deadline:
            raise QueryError(too_slow)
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
    """Newest log or metric timestamp: "now" for relative questions. None if both are empty."""
    tables = [t for t in ("logs", "metrics") if t in get_schema(path)]
    newest = [run_select(path, f"SELECT max(timestamp) FROM {t}").rows[0][0] for t in tables]
    return max((value for value in newest if value), default=None)


def active_db(config: dict[str, Any] | None = None, root: Path = ROOT) -> Path:
    """The database the tools read, from config data.source."""
    data = (config or load_config())["data"]
    if data["source"] == "provided":
        return root / data["provided_db"]
    if data["source"] == "scenario":
        runtime = root / data["runtime_db"]
        return runtime if runtime.exists() else root / data["scenario_db"]
    raise ValueError(f"unknown data.source: {data['source']!r}")
