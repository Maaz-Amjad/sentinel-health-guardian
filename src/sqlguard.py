"""Checks SQL written by a model before it runs. Rejected SQL is never repaired.

Layer 1 (here): parse with sqlglot; one SELECT; only tables and columns of the live schema;
only listed functions. Layer 2 (db.run_select): read-only file, authorizer, row cap, timeout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from src.db import ALLOWED_FUNCTIONS
from src.tracing import traced

Schema = dict[str, list[tuple[str, str]]]
MAX_SQL_LENGTH = 2000
FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                   exp.Merge, exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Transaction,
                   exp.Commit, exp.Rollback, exp.Set, exp.Into, exp.Lock)
# sqlglot's names for allowed functions that it parses into its own classes
SQLGLOT_NAMES = frozenset({
    "if", "ts_or_ds_to_timestamp", "time_to_str", "unix_to_time", "date_trunc", "timestamp",
    "group_concat", "left", "case", "cast", "and", "or", "xor", "exists", "char_length",
})
# "Now" is the database's reference time, never the wall clock (db.py enforces this too)
CLOCK_LITERALS = {"now", "subsec", "subsecond", "localtime"}
CLOCK_CALLS = re.compile(
    r"\b(?:date|time|datetime|julianday|unixepoch)\s*\(\s*\)|\bstrftime\s*\(\s*'[^']*'\s*\)"
    r"|\bcurrent_(?:date|time|timestamp)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    sql: str = ""        # what to execute: the original text inside a row limit
    local_names: frozenset[str] = frozenset()      # CTEs the query defines


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return node.name.lower()
    return node.sql(dialect="sqlite").split("(")[0].strip().lower()


def _reject(reason: str) -> Verdict:
    return Verdict(False, reason)


@traced("sql_guard", "tool", inputs=lambda **kw: {"sql": kw.get("sql")})
def check(sql: str, schema: Schema, max_rows: int = 200) -> Verdict:
    """Is this one harmless SELECT over the given schema?"""
    text = sql.strip().rstrip(";").strip()
    if not text:
        return _reject("empty statement")
    if len(text) > MAX_SQL_LENGTH:
        return _reject("statement too long")
    try:
        statements = [s for s in sqlglot.parse(text, read="sqlite") if s is not None]
    except (SqlglotError, RecursionError, ValueError):
        return _reject("statement could not be parsed")
    if len(statements) != 1:
        return _reject("exactly one statement is allowed")
    root = statements[0]
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        return _reject("only SELECT is allowed")
    if any(isinstance(node, FORBIDDEN_NODES) for node in root.walk()):
        return _reject("only reading is allowed")
    if CLOCK_CALLS.search(text) or any(
            lit.is_string and lit.this.strip().lower() in CLOCK_LITERALS
            for lit in root.find_all(exp.Literal)):
        return _reject("the wall clock is not available; use the reference time")

    tables = {name.lower(): {c.lower() for c, _ in columns} for name, columns in schema.items()}
    ctes = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
    sources: dict[str, set[str]] = {}             # alias or name -> real tables, over all scopes
    for table in root.find_all(exp.Table):
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            return _reject("qualified database names are not allowed")
        if not isinstance(table.this, exp.Identifier):
            return _reject("table functions are not allowed")
        if name in ctes:
            continue
        if name not in tables:
            return _reject(f"unknown table: {name}")
        sources.setdefault(table.alias_or_name.lower(), set()).add(name)

    # names a query may define for itself: output aliases and CTE column lists
    defined = {a.alias.lower() for a in root.find_all(exp.Alias) if a.alias}
    for alias in root.find_all(exp.TableAlias):
        defined.update(c.name.lower() for c in alias.columns)
    all_columns = set().union(*tables.values()) if tables else set()
    for column in root.find_all(exp.Column):
        if isinstance(column.this, exp.Star):
            continue
        name, qualifier = column.name.lower(), column.table.lower()
        if qualifier in sources:
            if not any(name in tables[table] for table in sources[qualifier]):
                return _reject(f"unknown column: {qualifier}.{name}")
        elif name not in all_columns | defined:
            return _reject(f"unknown column: {name}")

    for node in root.find_all(exp.Func):
        # operators, COLLATE, and wrappers sqlglot adds around a date function's argument
        if (isinstance(node, (exp.Connector, exp.Predicate, exp.Collate))
                or type(node).__name__.startswith("TsOrDs")):
            continue
        name = _function_name(node)
        class_name = type(node).__name__.lower()
        if name.startswith("case") or isinstance(node, (exp.Case, exp.Cast, exp.TryCast)):
            continue
        if name not in ALLOWED_FUNCTIONS | SQLGLOT_NAMES and class_name not in ALLOWED_FUNCTIONS:
            return _reject(f"function not allowed: {name}")

    return Verdict(True, "ok", f"SELECT * FROM (\n{text}\n) LIMIT {int(max_rows)}", frozenset(ctes))
