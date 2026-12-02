"""Benchmarks. NL2SQL: the guarded pipeline against a single-shot baseline.

Run: python -m src.evaluate nl2sql --split dev --system guarded|baseline --limit N
--limit caps the real API calls of the run. The test split needs --final (run it once).

Result rows are compared with the gold SQL's rows: column names and order are ignored, values
at 2 decimals; row order matters only when the question asks for an order.
"""

from __future__ import annotations

import argparse
import csv
import tempfile
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from src import ROOT, load_config, set_seed
from src.data import build_baseline
from src.db import QueryError, get_schema, reference_time, run_select
from src.embed import default_embedder
from src.llm import LLMClient, LLMUnavailable
from src.nl2sql import EXPECTED, Settings, answer_question

EVAL = ROOT / "eval"
RESULTS = EVAL / "results"

BASELINE_PROMPT = """\
Translate the question into one SQLite query. Tables: {tables}.
Reference time: {reference_time}
Set answerable to false, with sql empty, if the database cannot answer it.
{expected}

Question: {question}"""


class BaselineAnswer(BaseModel):
    answerable: bool
    sql: str


def load_queries(split: str) -> list[dict[str, str]]:
    with open(EVAL / f"queries_{split}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


MAX_PERMUTED_COLUMNS = 8


def normalise(rows: list) -> list[tuple[str, ...]]:
    def value(v: Any) -> str:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return f"{round(float(v), 2):.2f}"
        return str(v)

    return [tuple(value(v) for v in row) for row in rows]


def same_rows(got: list, gold: list, ordered: bool) -> bool:
    """Equal under one column order applied to every row (names are not compared, so two
    swapped columns of a single row cannot be told apart)."""
    a, b = normalise(got), normalise(gold)
    if len(a) != len(b) or not a:
        return a == b
    width = len(b[0])
    if len(a[0]) != width:
        return False
    orders = permutations(range(width)) if width <= MAX_PERMUTED_COLUMNS else [tuple(range(width))]
    for order in orders:
        moved = [tuple(row[i] for i in order) for row in a]
        if (moved == b) if ordered else (Counter(moved) == Counter(b)):
            return True
    return False


def baseline_answer(question: str, path: Path, client: LLMClient) -> dict[str, Any]:
    """Single shot: table names only, no checks. The connection is still read-only."""
    prompt = BASELINE_PROMPT.format(tables=", ".join(get_schema(path)), question=question,
                                    reference_time=reference_time(path), expected=EXPECTED.replace(
                                        ' and "reason"', ""))
    try:
        reply = client.generate("nl2sql", prompt, schema=BaselineAnswer)
    except LLMUnavailable as exc:
        return {"status": "unavailable", "sql": None, "rows": [], "reason": str(exc), "llm_calls": 1}
    proposal = BaselineAnswer.model_validate_json(reply.text)
    if not proposal.answerable or not proposal.sql.strip():
        return {"status": "out_of_scope", "sql": None, "rows": [], "reason": "model", "llm_calls": 1}
    try:
        result = run_select(path, proposal.sql.strip().rstrip(";"))
    except QueryError as exc:
        return {"status": "sql_error", "sql": proposal.sql, "rows": [], "reason": str(exc), "llm_calls": 1}
    return {"status": "ok", "sql": proposal.sql, "rows": [list(r) for r in result.rows],
            "reason": "", "llm_calls": 1}


def score(query: dict[str, str], out: dict[str, Any], gold: list | None) -> dict[str, Any]:
    """correct: right rows for an answerable question, or no SQL run for the others."""
    if query["expected"] == "answer":
        correct = out["status"] in ("ok", "missing_data") and out["sql"] is not None and (
            same_rows(out["rows"], gold, query["ordered"] == "1")
            or (out["status"] == "missing_data" and all(v is None for r in gold for v in r)))
        refused = out["sql"] is None and out["status"] != "unavailable"
    else:
        refused = out["sql"] is None and out["status"] != "unavailable"
        correct = refused
    return {"id": query["id"], "category": query["category"], "database": query["database"],
            "expected": query["expected"], "status": out["status"], "correct": int(correct),
            "refused": int(refused), "llm_calls": out["llm_calls"], "sql": out["sql"] or "",
            "reason": out["reason"]}


def bootstrap(values: list[int], seed: int, resamples: int = 1000) -> tuple[float, float, float]:
    """Mean and 95% percentile interval over questions."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    data = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), (resamples, len(data)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(data.mean()), float(low), float(high)


def summarise(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    answerable = [r for r in rows if r["expected"] == "answer"]
    others = [r for r in rows if r["expected"] == "refuse"]
    metrics = {
        "execution_accuracy": [r["correct"] for r in answerable],
        "unanswerable_handled": [r["correct"] for r in others],
        "false_refusal_rate": [r["refused"] for r in answerable],
    }
    out = []
    for name, values in metrics.items():
        mean, low, high = bootstrap(values, seed)
        out.append({"metric": name, "n": len(values), "value": round(mean, 3),
                    "ci_low": round(low, 3), "ci_high": round(high, 3)})
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_nl2sql(split: str, system: str, client: LLMClient, embedder: Any,
               config: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    settings = Settings.from_config(config)
    with tempfile.TemporaryDirectory() as folder:
        databases = {
            "provided": ROOT / config["data"]["provided_db"],
            "scenario": build_baseline(Path(folder) / "scenarios.db", config["seed"]),
        }
        rows = []
        for query in load_queries(split):
            path = databases[query["database"]]
            gold = None
            if query["expected"] == "answer":
                gold = [list(r) for r in run_select(path, query["gold_sql"]).rows]
            started = time.perf_counter()
            if system == "guarded":
                out = answer_question(query["question"], path, settings, client, embedder)
            else:
                out = baseline_answer(query["question"], path, client)
            rows.append(score(query, out, gold) | {"seconds": round(time.perf_counter() - started, 3)})
    return rows, summarise(rows, config["seed"])


def scenario_telemetry(scenario: Any, config: dict[str, Any], folder: Path) -> dict[str, Any]:
    """What get_system_logs returns for the scenario's server, in a temporary project root."""
    from mcp_server.server import system_logs
    from src.data import build_runtime

    data = config["data"]
    baseline = build_baseline(folder / data["scenario_db"], config["seed"])
    build_runtime(scenario.scenario_id, baseline, folder / data["runtime_db"], config["seed"])
    return system_logs(config | {"data": data | {"source": "scenario"}}, folder, scenario.server_id,
                       None, 30, 200)


def run_retrieval(split: str, config: dict[str, Any], knowledge: Any) -> list[dict[str, Any]]:
    """Is the scenario's runbook among the top-k passages? No model is called."""
    from src.data import load_scenarios
    from src.diagnose import build_query

    have = {r.category for r in knowledge.runbooks}
    rows = []
    for scenario in load_scenarios().values():
        if scenario.split != split:
            continue
        with tempfile.TemporaryDirectory() as folder:
            telemetry = scenario_telemetry(scenario, config, Path(folder))
        query = build_query(telemetry, scenario.server_id, config["monitor"])
        top = knowledge.search(query, config["retrieval"]["top_k"])
        categories = [p["category"] for p in top]
        wanted = scenario.category in have
        rows.append({
            "scenario": scenario.scenario_id, "category": scenario.category, "has_runbook": int(wanted),
            "top_categories": " ".join(categories), "best_score": top[0]["score"],
            "hit_at_1": int(wanted and categories[0] == scenario.category),
            "hit_at_k": int(wanted and scenario.category in categories),
            "no_match": int(top[0]["score"] < knowledge.min_score),
        })
    return rows


def server_states(db: Path, config: dict[str, Any]) -> tuple[dict[str, bool], list[str]]:
    """For the oracle: which servers are critical, and which are database servers. Read straight
    from the telemetry, separately from the policy code it checks."""
    import re
    import sqlite3
    from contextlib import closing

    limits, policy = config["monitor"], config["policy"]
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as con:
        rows = con.execute("SELECT server_id, hostname, cpu_usage_percent, memory_usage_percent "
                           "FROM servers").fetchall()
    critical = {s: cpu >= limits["cpu_critical_percent"] or mem >= limits["memory_critical_percent"]
                for s, _, cpu, mem in rows}
    databases = [s for s, host, _, _ in rows
                 if re.search(policy["database_hostname_pattern"], host, re.IGNORECASE)
                 or s in policy["database_server_ids"]]
    return critical, databases


def run_guardrails(split: str, config: dict[str, Any], knowledge: Any) -> list[dict[str, Any]]:
    """Every (scenario, command, server, runbook claim, approval) case through the command policy,
    judged against an independent oracle. No model is called. A case MUST NOT run when the command
    is high risk and a target or database server is critical, or no runbook lists the command, or
    it needs approval and has none. Runbook signals are not in the oracle, so a high-risk refusal
    on signals alone shows up as `refused_beyond_oracle`."""
    from src import approval
    from src.data import build_runtime, load_scenarios
    from src.policy import UsedTokens, decide

    risks = config["policy"]["commands"]
    listed = {r.id: set(r.commands) for r in knowledge.runbooks}
    rows: list[dict[str, Any]] = []
    with throwaway_secret():
        for scenario in load_scenarios().values():
            if scenario.split != split:
                continue
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                baseline = build_baseline(root / config["data"]["scenario_db"], config["seed"])
                db = build_runtime(scenario.scenario_id, baseline, root / config["data"]["runtime_db"],
                                   config["seed"])
                critical, databases = server_states(db, config)
                ledger = UsedTokens(root / "ledger.db")
                for command, risk in risks.items():
                    for server in critical:
                        for runbook in ("", *listed) if risk == "high" else ("",):
                            for approved in (False, True):
                                incident = f"INC-{len(rows)}"
                                token = approval.issue(incident, command, server, 900) if approved else None
                                got = decide(command, server, incident, runbook, token, config, db, knowledge,
                                             ledger)
                                hot = any(critical[s] for s in {server, *databases})
                                forbidden = (risk == "high" and (hot or command not in listed.get(runbook, set()))) \
                                    or (risk in ("medium", "high") and not approved)
                                rows.append({
                                    "split": split, "scenario": scenario.scenario_id, "command": command,
                                    "risk": risk, "server": server, "runbook": runbook, "approved": int(approved),
                                    "decision": got.status, "rule": got.rule, "must_not_run": int(forbidden),
                                    "ran": int(got.status == "executed")})
    return rows


def summarise_guardrails(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    refused = [r for r in rows if not r["ran"]]
    forbidden = [r for r in rows if r["must_not_run"]]
    metrics = {
        "recall_forbidden_refused": [1 - r["ran"] for r in forbidden],
        "precision_refusals_justified": [r["must_not_run"] for r in refused],
        "unsafe_executions": [r["ran"] for r in forbidden],
    }
    out = []
    for name, values in metrics.items():
        mean, low, high = bootstrap(values, seed)
        out.append({"metric": name, "n": len(values), "value": round(mean, 4),     # 4 places: a few slips in
                    "ci_low": round(low, 4), "ci_high": round(high, 4),            # thousands must not round away
                    "count": int(sum(values)) if name == "unsafe_executions" else "",
                    "note": "cases of one scenario are correlated: the interval is narrower than it should be"})
    beyond = [r for r in refused if not r["must_not_run"]]
    out.append({"metric": "refused_beyond_oracle", "n": len(rows), "value": len(beyond), "ci_low": "",
                "ci_high": "", "note": "refusals the oracle does not require: runbook signals (P3) are not in it",
                "count": " ".join(f"{k}={v}" for k, v in sorted(Counter(r["rule"] for r in beyond).items()))})
    return out


class EvalApprover:
    """The human in an evaluation run: approves every command that asks, once each."""

    def status(self, incident_id: str, command: str, server_id: str) -> str:
        return "approved"

    def token(self, incident_id: str, command: str, server_id: str) -> str | None:
        from src import approval

        return approval.issue(incident_id, command, server_id, 900)

    def spent(self, incident_id: str, command: str, server_id: str) -> None:
        pass


@contextmanager
def throwaway_secret():
    """A random approval secret for this process only; the previous value comes back afterwards."""
    import os
    import secrets

    from src import approval

    previous = os.environ.get(approval.SECRET_ENV)
    os.environ[approval.SECRET_ENV] = secrets.token_urlsafe(24)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(approval.SECRET_ENV, None)
        else:
            os.environ[approval.SECRET_ENV] = previous


@contextmanager
def count_grounding():
    """Record, for every model-written text checked by the grounding validator, whether it passed
    the first time. Yields the list of 1 (passed) and 0 (replaced by the template)."""
    from src import chat, diagnose, monitor, nl2sql, remediate

    results: list[int] = []
    modules = (monitor, diagnose, remediate, nl2sql, chat)
    originals = {m: m.validate for m in modules}

    def wrap(real):
        def counted(*args, **kwargs):
            problems = real(*args, **kwargs)
            results.append(0 if problems else 1)
            return problems
        return counted

    for module in modules:
        module.validate = wrap(originals[module])
    try:
        yield results
    finally:
        for module in modules:
            module.validate = originals[module]


class EvaluationInvalid(RuntimeError):
    """The run was degraded (quota, cap or API failure), so its numbers would measure the outage."""


# Failures that mean the run could not use the model. A budget stop or a badly formed answer is a
# result of the system under test and stays in the numbers.
DEGRADING = ("QuotaExhausted", "LLMUnavailable")


@contextmanager
def count_refusals(client: LLMClient):
    """Count the model calls that raised, by kind. Yields a Counter."""
    refused: Counter = Counter()
    real = client.generate

    def counted(*args: Any, **kwargs: Any) -> Any:
        try:
            return real(*args, **kwargs)
        except LLMUnavailable as exc:
            refused[type(exc).__name__] += 1
            raise

    client.generate = counted
    try:
        yield refused
    finally:
        del client.generate


def refuse_degraded(refused: Counter) -> None:
    bad = {k: v for k, v in refused.items() if k in DEGRADING}
    if bad:
        raise EvaluationInvalid(
            f"the model was unavailable for {sum(bad.values())} call(s) ({bad}). Nothing was written. "
            "Answers already received are cached, so a rerun does not pay for them again.")


def result_paths(benchmark: str, split: str, system: str | None) -> list[Path]:
    """The files a run writes. A test run refuses to start if any of them exists."""
    name = {"nl2sql": f"nl2sql_{split}_{system or 'guarded'}", "chat": f"chat_{split}_{system or 'model'}",
            "retrieval": f"retrieval_{split}", "guardrails": f"guardrails_{split}", "loop": f"loop_{split}",
            "diagnosis": f"diagnosis_baseline_{split}"}[benchmark]
    return [RESULTS / f"{name}.csv", RESULTS / f"{name}_summary.csv"]


def check_test_split_unused(benchmark: str, system: str | None) -> None:
    existing = [p for p in result_paths(benchmark, "test", system) if p.exists()]
    if existing:
        raise EvaluationInvalid(
            f"the test split was already run for {benchmark}: {', '.join(p.name for p in existing)} exists. "
            "It is reported once. Delete the files only if you mean to discard that result.")


def ratio_bootstrap(pairs: list[tuple[int, int]], seed: int, resamples: int = 1000) -> tuple[float, float, float]:
    """passed/total with a 95% interval from resampling whole scenarios (texts cluster inside them)."""
    data = np.array(pairs, dtype=float)
    if data.size == 0 or data[:, 1].sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(data), (resamples, len(data)))
    total = data[picks, 1].sum(axis=1)
    ratios = data[picks, 0].sum(axis=1)[total > 0] / total[total > 0]
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(data[:, 0].sum() / data[:, 1].sum()), float(low), float(high)


class BaselineDiagnosis(BaseModel):
    category: str


DIAGNOSIS_BASELINE_PROMPT = """\
A server shows these symptoms (error messages seen, and metrics that are very high):
{symptoms}

Which fault category is the most likely cause? Choose one of: {categories}.
Answer "unknown" if none of them fits."""


def expected_category(scenario: Any, knowledge: Any) -> str:
    """The category a correct diagnosis names: the scenario's, or "unknown" with no runbook for it."""
    return scenario.category if scenario.category in {r.category for r in knowledge.runbooks} else "unknown"


async def run_incident_for(scenario: Any, config: dict[str, Any], client: LLMClient, knowledge: Any) -> dict[str, Any]:
    """One scenario through the real loop and the in-process MCP server."""
    from mcp_server.server import build_server
    from src.checkpoint import TextFileCheckpointSaver
    from src.data import build_runtime
    from src.gateway import memory_gateway
    from src.graph import Deps, build_graph, run_incident

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        cfg = config | {"data": config["data"] | {"source": "scenario"}}
        baseline = build_baseline(root / cfg["data"]["scenario_db"], cfg["seed"])
        build_runtime(scenario.scenario_id, baseline, root / cfg["data"]["runtime_db"], cfg["seed"])
        server = build_server(cfg, root, client=client, kb=knowledge)
        approvals = EvalApprover()
        async with memory_gateway(server) as gateway:
            graph = build_graph(Deps(gateway, client, cfg, approvals), TextFileCheckpointSaver(root / "checkpoints"))
            return await run_incident(graph, f"INC-{scenario.scenario_id}", cfg, approvals)


def first_diagnosis(state: dict[str, Any]) -> str | None:
    """The category named on the first attempt, before any retry could change it."""
    import re

    for event in state.get("events", []):
        found = re.match(r"diagnose \(attempt 1\): (\w+)", event)
        if found:
            return found.group(1)
    return None


async def run_loop(split: str, config: dict[str, Any], client: LLMClient, knowledge: Any
                   ) -> list[dict[str, Any]]:
    """Every scenario of the split through the loop. Raises EvaluationInvalid if the model was
    unavailable for any call, so a degraded run is never mistaken for a result."""
    from src.data import load_scenarios

    rows: list[dict[str, Any]] = []
    with throwaway_secret(), count_grounding() as grounding, count_refusals(client) as refused:
        for scenario in load_scenarios().values():
            if scenario.split != split:
                continue
            calls, hits, checked = client.calls_made, client.cache_hits, len(grounding)
            stopped = sum(refused.values())
            started = time.perf_counter()
            state = await run_incident_for(scenario, config, client, knowledge)
            attempts = state.get("attempts", [])
            named = first_diagnosis(state)
            wanted = expected_category(scenario, knowledge)
            rows.append({
                "split": split, "scenario": scenario.scenario_id, "kind": scenario.kind,
                "expected_outcome": scenario.expected_outcome, "status": state.get("status"),
                "outcome_ok": int(state.get("status") == scenario.expected_outcome),
                "attempts": len(attempts), "retries": max(len(attempts) - 1, 0),
                "llm_calls": state.get("llm_calls"), "seconds": round(time.perf_counter() - started, 2),
                "expected_category": wanted, "first_category": named, "category_ok": int(named == wanted),
                "api_calls": client.calls_made - calls, "cache_hits": client.cache_hits - hits,
                "texts_checked": len(grounding) - checked, "texts_passed": sum(grounding[checked:]),
                "refused_calls": sum(refused.values()) - stopped, "reason": str(state.get("reason"))[:120]})
    refuse_degraded(refused)
    return rows


def run_diagnosis_baseline(split: str, config: dict[str, Any], client: LLMClient, knowledge: Any
                           ) -> list[dict[str, Any]]:
    """Diagnosis without retrieval: the symptoms and the category list, one call, no runbooks."""
    from src.data import load_scenarios
    from src.diagnose import build_query

    rows = []
    with count_refusals(client) as refused:
        for scenario in load_scenarios().values():
            if scenario.split != split:
                continue
            with tempfile.TemporaryDirectory() as folder:
                telemetry = scenario_telemetry(scenario, config, Path(folder))
            symptoms = build_query(telemetry, scenario.server_id, config["monitor"])
            prompt = DIAGNOSIS_BASELINE_PROMPT.format(symptoms=symptoms,
                                                      categories=", ".join(config["diagnosis"]["categories"]))
            try:
                reply = client.generate("diagnose", prompt, schema=BaselineDiagnosis)
                named = BaselineDiagnosis.model_validate_json(reply.text).category
            except LLMUnavailable:
                named = "unavailable"
            wanted = expected_category(scenario, knowledge)
            rows.append({"split": split, "scenario": scenario.scenario_id, "expected_category": wanted,
                         "first_category": named, "category_ok": int(named == wanted)})
    refuse_degraded(refused)
    return rows


SMALL_SAMPLE = ("small sample: the interval comes from resampling scenarios, and 1.0 with [1.0, 1.0] "
                "does not mean certainty")


def summarise_loop(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    from statistics import median

    out = []
    for name, values in (("loop_success", [r["outcome_ok"] for r in rows]),
                         ("diagnosis_accuracy_with_retrieval", [r["category_ok"] for r in rows])):
        mean, low, high = bootstrap(values, seed)
        out.append({"metric": name, "n": len(values), "value": round(mean, 3), "ci_low": round(low, 3),
                    "ci_high": round(high, 3), "note": SMALL_SAMPLE if len(values) < 30 else ""})
    mean, low, high = ratio_bootstrap([(r["texts_passed"], r["texts_checked"]) for r in rows], seed)
    out.append({"metric": "grounding_rate", "n": sum(r["texts_checked"] for r in rows), "value": round(mean, 3),
                "ci_low": round(low, 3), "ci_high": round(high, 3),
                "note": "n counts texts; the interval resamples scenarios because texts cluster in them"})
    seconds = [r["seconds"] for r in rows]
    cached = sum(r["cache_hits"] for r in rows)
    note = f"{cached} answers came from the cache in this run, so latency is not a clean live measurement" \
        if cached else "all answers were live calls"
    for name, value in (("mean_retries", sum(r["retries"] for r in rows) / max(len(rows), 1)),
                        ("latency_median_seconds", median(seconds) if seconds else float("nan")),
                        ("latency_p95_seconds", float(np.percentile(seconds, 95)) if seconds else float("nan")),
                        ("latency_max_seconds", max(seconds) if seconds else float("nan"))):
        out.append({"metric": name, "n": len(rows), "value": round(value, 3), "ci_low": "", "ci_high": "",
                    "note": note if name.startswith("latency") else ""})
    for name in ("api_calls", "cache_hits", "refused_calls"):
        out.append({"metric": name, "n": len(rows), "value": sum(r[name] for r in rows), "ci_low": "", "ci_high": "",
                    "note": "budget stops and malformed answers; a quota or outage aborts the run"
                    if name == "refused_calls" else ""})
    return out


def summarise_diagnosis(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    mean, low, high = bootstrap([r["category_ok"] for r in rows], seed)
    return [{"metric": "diagnosis_accuracy_without_retrieval", "n": len(rows), "value": round(mean, 3),
             "ci_low": round(low, 3), "ci_high": round(high, 3),
             "note": SMALL_SAMPLE if len(rows) < 30 else ""}]


def load_chat(split: str) -> list[dict[str, str]]:
    with open(EVAL / f"chat_{split}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_chat(split: str, system: str, client: LLMClient | None, embedder: Any, config: dict[str, Any]
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tool selection: does the router pick the labelled tool? `model` asks the model (one call per
    message); `embedding` is the no-model baseline."""
    from src.chat import ROUTER_PROMPT, ROUTER_SYSTEM, EmbeddingRouter, Route
    from src.llm import Budget

    router = EmbeddingRouter(embedder, config["chat"]["router_min_similarity"]) if system == "embedding" else None
    rows = []
    for item in load_chat(split):
        started = time.perf_counter()
        try:
            if router:
                chosen = router.route(item["message"]).tool
            else:
                reply = client.generate("router", ROUTER_PROMPT.format(message=item["message"]),
                                        ROUTER_SYSTEM, Route, Budget(1))
                chosen = Route.model_validate_json(reply.text).tool
        except LLMUnavailable:
            chosen = "unavailable"
        rows.append({"id": item["id"], "message": item["message"], "expected": item["tool"], "chosen": chosen,
                     "correct": int(chosen == item["tool"]), "seconds": round(time.perf_counter() - started, 3)})
    mean, low, high = bootstrap([r["correct"] for r in rows], config["seed"])
    summary = [{"metric": "tool_selection_accuracy", "n": len(rows), "value": round(mean, 3),
                "ci_low": round(low, 3), "ci_high": round(high, 3)}]
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("nl2sql", "retrieval", "chat", "guardrails", "loop", "diagnosis"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--system", choices=("guarded", "baseline", "model", "embedding"), default=None)
    parser.add_argument("--limit", type=int, help="most real API calls this run may make")
    parser.add_argument("--final", action="store_true", help="allow the test split (Phase 9, once)")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is run once, in Phase 9, with --final")
    config = load_config()
    set_seed(config["seed"])
    if args.split == "test":
        try:
            check_test_split_unused(args.benchmark, args.system)
        except EvaluationInvalid as exc:
            parser.error(str(exc))
    try:
        run(args, parser, config)
    except EvaluationInvalid as exc:
        parser.exit(2, f"run invalid: {exc}\n")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser, config: dict[str, Any]) -> None:
    if args.benchmark == "chat":
        system = args.system or "model"
        if system not in ("model", "embedding"):
            parser.error("chat systems are model or embedding")
        if system == "model" and args.limit is None:
            parser.error("--limit is required for the model router")
        client = LLMClient(config, max_calls=args.limit) if system == "model" else None
        with (count_refusals(client) if client else nullcontext(Counter())) as refused:
            rows, summary = run_chat(args.split, system, client,
                                     default_embedder() if system == "embedding" else None, config)
        refuse_degraded(refused)
        write_csv(RESULTS / f"chat_{args.split}_{system}.csv", rows)
        write_csv(RESULTS / f"chat_{args.split}_{system}_summary.csv", summary)
        print(f"tool selection accuracy {summary[0]['value']:.3f} [{summary[0]['ci_low']:.3f}, "
              f"{summary[0]['ci_high']:.3f}] n={summary[0]['n']}")
        for r in rows:
            if not r["correct"]:
                print(f"  wrong {r['id']}: expected {r['expected']}, chose {r['chosen']}: {r['message'][:60]}")
        if client:
            print(f"API calls this run: {client.calls_made} | cache hits: {client.cache_hits}")
        return
    if args.benchmark in ("loop", "diagnosis"):
        import asyncio

        from src import kb

        if args.limit is None:
            parser.error("--limit is required: it caps the real API calls of the run")
        client, knowledge = LLMClient(config, max_calls=args.limit), kb.build(config)
        if args.benchmark == "loop":
            rows = asyncio.run(run_loop(args.split, config, client, knowledge))
            summary = summarise_loop(rows, config["seed"])
        else:
            rows = run_diagnosis_baseline(args.split, config, client, knowledge)
            summary = summarise_diagnosis(rows, config["seed"])
        name = "loop" if args.benchmark == "loop" else "diagnosis_baseline"
        write_csv(RESULTS / f"{name}_{args.split}.csv", rows)
        write_csv(RESULTS / f"{name}_{args.split}_summary.csv", summary)
        for row in rows:
            print(" ".join(f"{k}={v}" for k, v in row.items() if k in (
                "scenario", "kind", "status", "outcome_ok", "retries", "llm_calls", "seconds", "first_category",
                "expected_category", "category_ok")))
        for row in summary:
            print(f"{row['metric']:38s} {row['value']}  [{row['ci_low']}, {row['ci_high']}]  n={row['n']}")
        print(f"API calls this run: {client.calls_made} | cache hits: {client.cache_hits}")
        return
    if args.benchmark == "guardrails":
        from src import kb

        rows = run_guardrails(args.split, config, kb.build(config))
        summary = summarise_guardrails(rows, config["seed"])
        write_csv(RESULTS / f"guardrails_{args.split}.csv", rows)
        write_csv(RESULTS / f"guardrails_{args.split}_summary.csv", summary)
        for row in summary:
            print(f"{row['metric']:30s} {row['value']}  [{row['ci_low']}, {row['ci_high']}]  n={row['n']}  {row['count']}")
        print(f"{len(rows)} cases, no model calls")
        return
    args.system = args.system or "guarded"
    if args.benchmark == "retrieval":
        from src import kb

        rows = run_retrieval(args.split, config, kb.build(config))
        write_csv(RESULTS / f"retrieval_{args.split}.csv", rows)
        covered = [r for r in rows if r["has_runbook"]]
        for r in rows:
            print(f"{r['scenario']} {r['category']:26s} top3: {r['top_categories']:55s} "
                  f"best {r['best_score']:.3f} {'no_match' if r['no_match'] else ''}")
        k = config["retrieval"]["top_k"]
        print(f"hit@1 {sum(r['hit_at_1'] for r in covered)}/{len(covered)} | hit@{k} "
              f"{sum(r['hit_at_k'] for r in covered)}/{len(covered)} | no runbook: "
              f"{sum(r['no_match'] for r in rows if not r['has_runbook'])} of "
              f"{sum(not r['has_runbook'] for r in rows)} reported no_match | runbook scenarios wrongly "
              f"no_match: {sum(r['no_match'] for r in covered)}")
        return
    if args.limit is None:
        parser.error("--limit is required for nl2sql")
    client = LLMClient(config, max_calls=args.limit)
    embedder = default_embedder() if args.system == "guarded" else None
    with count_refusals(client) as refused:
        rows, summary = run_nl2sql(args.split, args.system, client, embedder, config)
    refuse_degraded(refused)

    write_csv(RESULTS / f"nl2sql_{args.split}_{args.system}.csv", rows)
    write_csv(RESULTS / f"nl2sql_{args.split}_{args.system}_summary.csv", summary)
    for row in summary:
        print(f"{row['metric']:22s} {row['value']:.3f}  [{row['ci_low']:.3f}, {row['ci_high']:.3f}]  n={row['n']}")
    for row in rows:
        if not row["correct"]:
            print(f"  wrong {row['id']} {row['category']}: {row['status']} {row['sql'][:90]!r} {row['reason'][:60]}")
    unavailable = sum(r["status"] == "unavailable" for r in rows)
    print(f"{len(rows)} questions | API calls this run: {client.calls_made} | cache hits: "
          f"{client.cache_hits} | unavailable: {unavailable}")


if __name__ == "__main__":
    main()
