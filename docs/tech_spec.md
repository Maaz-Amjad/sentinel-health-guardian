# Technical specification

## 0. Open questions

| # | Question | Status |
|---|---|---|
| Q3 | The brief names an `incidents` table that the data pack does not contain. Is another data pack expected? | Open with the instructor. Until then: report it as missing; `incidents` exists only in the synthetic scenario database |

Decided at the first gate (2026-12-01):
- Q1 free-tier limits: read from the project's AI Studio page, section 8.
- Q2 critical database load: a high-risk command is blocked when the target **or any database
  server** is critical.
- Q4: `system_telemetry.db` is not committed to the public repository.
- The `investigate` step and the 8-call incident budget are part of the design.

Decided later (2026-12-02): the project also ships a Docker Compose setup and an image the author can push to a
registry (section 13). This replaces the 2026-12-01 decision to ship none.

## 1. Data pack (verified 2026-12-01)

- Tables: `servers` and `logs` only. **No `incidents` table**, although the brief lists one.
- `servers(server_id, hostname, region, status, cpu_usage_percent, memory_usage_percent)`, 2 rows:
  SRV-001 web-prod-1 (US-East, 45.2, 60.1), SRV-002 db-prod-1 (US-West, 88.5, 92.3).
- `logs(log_id, server_id, timestamp, log_level, message, service_name)`, 5,000 rows, all SRV-001,
  `Auth-Service`, message `Sample log message`; ERROR 1614, WARN 1686, INFO 1700;
  2026-06-29 06:38 to 2026-06-30 05:38.
- SHA-256 starts `1221fd7809383d7f` (checked by a test).

Consequence: root-cause diagnosis cannot be evaluated on this data. It has no error text and
no log for the database server.

## 2. Databases

| Database | Use | Access |
|---|---|---|
| `system_telemetry.db` (provided) | Questions on the real data; the live "db-prod-1 is critical" guardrail case | `mode=ro`, never written |
| `artifacts/scenarios.db` (synthetic, seed 42) | Healthy baseline fleet with past incidents; NL2SQL evaluation | Built by `src/data.py`, read-only afterwards |
| `artifacts/runtime.db` | The baseline plus one scenario's fault, which the simulator changes; used approval tokens | Writable by the MCP server only |

Scenario definitions and their answers are in `eval/scenarios.csv` (8 dev, 16 test), read only on
the server side and never copied into a database. Dev and test scenarios use different log wording.

Scenario database: the two provided tables with the same columns, plus
`metrics(server_id, timestamp, cpu_usage_percent, memory_usage_percent, disk_usage_percent)` and
`incidents(incident_id, server_id, started_at, resolved_at, severity, category, summary, resolution, status)`.
Several servers and services. Fault categories: database connection exhaustion, memory leak,
disk full from logs, runaway process, cache stampede, authentication error spike. Each scenario
has a known root cause and an expected outcome: resolved, resolved after retry, blocked and
escalated, needs approval, or no matching runbook.

Time is relative to the newest row in the active database ("reference time"), never the wall clock.

The data is synthetic and labelled as such wherever results are shown.

## 3. Modules

```
src/  data.py db.py llm.py embed.py kb.py nl2sql.py sqlguard.py grounding.py
      monitor.py diagnose.py remediate.py policy.py simulator.py
      agents.py graph.py state.py checkpoint.py chat.py postmortem.py
      evaluate.py observability.py
src/gateway.py  src/tracing.py
mcp_server/server.py   app/{main,api,admin,security}.py   web/ (Next.js)   kb/*.md   eval/   docs/
scripts/{check,export_replays,build_space}.py   tests/   config.yaml
```

Two sides, separated by the MCP protocol:

- **Agent side:** `graph.py`, `chat.py`, `postmortem.py`, the API's incident and chat paths.
- **Server side:** `mcp_server/` and what it imports: `db`, `nl2sql`, `sqlguard`, `kb`, `embed`,
  `policy`, `simulator`.

A test follows the project imports of every agent-side module, including indirect ones, and fails
if it reaches `db`, `data`, `sqlite3`, `nl2sql`, `sqlguard`, `kb`, `embed`, `policy`, `simulator`
or `mcp_server`. It also fails on `subprocess` and `os` command calls, on dynamic imports and
`exec`/`eval`, and on naming a database file. It is a static check that stops mistakes and
shortcuts; it cannot stop code written to hide from it. `monitor.py`, `diagnose.py` and `remediate.py` are agent-side: they work only on
tool results passed to them. `agents.py` (role definitions) imports nothing server-side, so
`nl2sql` may import it.

## 4. Agents and orchestration

LangGraph owns the control flow. Each loop node that needs language runs one CrewAI agent with
one task and **no tools**; Python calls the MCP tools before and after. CrewAI memory,
planning, delegation and telemetry are off.

All model calls go through `src/llm.py`. CrewAI uses a `crewai.BaseLLM` subclass that calls it;
the chat router calls it directly. A test with the fake client asserts one model call per crew run.

| Agent | Python | Model (max one call) |
|---|---|---|
| Monitor | thresholds, z-score, error-rate windows | summary of the detected anomalies |
| Diagnostician | retrieval; passes earlier failed attempts on retry | `{category, root_cause, cited_passages}` |
| Remediation | policy and verification | `{command, server_id, runbook_id, reason}` from the allowed list |
| Data Intelligence | scope pre-check, SQL guard, execution | `{answerable, sql, reason}` |

The Data Intelligence agent runs **inside the MCP server**: `query_database` calls `nl2sql.py`,
which runs that CrewAI role for its one model call. The graph and the chat reach it only through
the tool.

### State and graph
State: incident ID, data source, anomalies, baseline metrics, executed queries, attempt, `retry`,
attempts history, diagnosis, proposal, execution result, verification, status, model calls used.

`investigate` runs once per incident: Python builds a question from the detected anomaly (for
example, error counts by level and service for the affected server) and sends it to
`query_database`. The question, SQL and rows go into state, and the post-mortem prints them
together with the queries `get_system_logs` reports. If the query is refused or unavailable, the
loop continues and the post-mortem says so.

```
monitor ─► (no anomaly ─► END)
monitor ─► investigate ─► diagnose ─► remediate ─► [approval interrupt] ─► verify ─► resolved ─► postmortem
verify fail and attempt <= max_retries ─► retry=True ─► diagnose
blocked | rejected | retries used | no quota | no runbook ─► escalate (terminal) ─► postmortem
```

Checkpoints: a text-file saver under `artifacts/checkpoints/`,
one file per incident, written by temporary file and rename. The file name carries a hash of the exact
incident id, so two ids never share a file. A damaged checkpoint file is an error: the incident
stops rather than starting over and forgetting what already ran. Saves are serialised by a lock
(one process runs the loop).

Executed queries: every SQL statement the loop used (the ones `get_system_logs` reports in monitor,
diagnose and verify, and the one `query_database` ran in investigate) is kept in the state with the
step that used it, for the post-mortem.

Exactly-once execution: `execute` sends a `request_id` (`<incident>:<attempt>`). The server keeps,
in the same transaction as the simulated effect, which request ids ran. A repeated request returns
the first output, marked `replayed`, without a new approval and without running again, so a crash
between the command and its checkpoint cannot run it twice. Reusing an id for a different command,
server or incident is blocked (P0). A checkpoint file that holds no checkpoint is treated as damaged.

Approvals: the graph always pauses before the `await_approval` node. The driver `run_incident`
resumes at once if a decision is already recorded, and otherwise returns the paused state. Decisions
come from an `Approvals` object (the API's approval endpoint in production); the approval token is
fetched at the moment of use and is never stored in the state or the checkpoint. A command the
policy refuses (blocked) escalates at once; a rejection escalates; an approval for a different
command does nothing.

Agent calls (CrewAI, and the model client's rate-limit waits) are blocking, so the graph runs them in
worker threads; CrewAI refuses to run inside an event loop.

### Verification
Re-read telemetry through `get_system_logs` and compare with the pre-fix baseline. It passes only
if every detected anomaly has cleared. No model call. On the provided database nothing can change,
so verification fails and the incident escalates.

## 5. MCP gateway

Server: `mcp_server/server.py`, MCP Python SDK, stdio. Exactly four tools:

| Tool | Returns |
|---|---|
| `get_system_logs(server_id?, level?, since_minutes?, limit?)` | log rows, per-window aggregates, server metrics, reference time, the SQL it ran |
| `execute_system_command(command, server_id, incident_id, runbook_id, approval_token?, request_id?)` | `executed`, `blocked` or `approval_required`, with rule, risk and simulated output |
| `query_knowledge_base(query, k?)` | runbook passages with ID, runbook, section, score |
| `query_database(nl_query)` | status, SQL, columns, rows, answer or refusal reason, model calls |

A tool that finds nothing says so. It never fills gaps.

The simulator is a deterministic state machine inside the server: a correct fix returns the
scenario to healthy (immediately or on the second attempt), a wrong one changes nothing. It imports
no process or OS execution facility (tested).

## 6. Command policy

Enforced inside `execute_system_command`, so neither an agent nor the chat can skip it.
Rules are checked in this order and the first failure is logged:

The policy fails closed.

| Rule | Condition | Result |
|---|---|---|
| P0 | unknown server, missing or NULL telemetry for the target or a database server, or any error while evaluating the rules (all risk levels) | blocked |
| P1 | command not in `policy.commands` | blocked |
| P2 | high risk and the target (or any database server, Q2) has CPU >= 85 or memory >= 90 | blocked, even with approval |
| P3 | high risk and no supporting runbook | blocked |
| P4 | medium or high risk without a valid approval token | approval_required |
| P5 | otherwise | executed (simulated) |

Details that keep the rules from being weakened by data or configuration:
- Database servers are those whose hostname matches `database_hostname_pattern` (any case) or whose
  id is in `database_server_ids`. If none can be identified, a high-risk command is blocked (P0).
- A `servers` table that lists one server twice is P0 for every command.
- Medium and high-risk commands always need approval, whatever `approval_required_for` says (it
  can only add low); an unrecognised risk label counts as high.
- A runbook supports a high-risk command only if it declares at least one metric signal (log words
  alone are too weak) and every metric signal holds; log patterns use word boundaries.
- An approval is spent when its command runs. If the simulator then fails, the approval is returned.
- Only the database that was checked is changed; the simulator keeps its own state in a separate file
  next to the runtime database, so no database question can read which commands worked. Telemetry
  and state are committed in one transaction across the two files.

Risk levels: low = check_service_status, clear_cache, rotate_logs; medium = restart_service,
flush_connection_pool, scale_out; high = kill_process, drop_table, system_reboot.

Runbook support is checked by the server: the runbook named exists, lists the command, and its
declared signals match the target's current telemetry. A claim by the model is not enough.

Approval token: HMAC over (incident, command, server, expiry) with `SENTINEL_APPROVAL_SECRET`,
single use, issued only by the approval endpoint for a caller with the approver key. Tokens are
never accepted from model output.

Empty or short secrets (under 16 characters) never mean "open": without `SENTINEL_API_KEYS` the
API refuses to start; without the approver key or the approval secret no token is issued or
accepted, so medium and high-risk commands stay `approval_required`.

Consequence on the provided data: db-prod-1 is critical, so every high-risk command is blocked.

## 7. NL2SQL and grounding

1. Schema is read from the live database at runtime (tables, columns, types, sample values of
   low-cardinality columns).
2. Missing-table check: a question about incidents on a database without that table gets a fixed
   message naming the tables that exist. No model call.
3. Scope pre-check: schema keyword and embedding match; clearly unrelated questions are refused
   without a model call. The threshold (0.55) is a starting value; it may be tuned on dev only, and
   false refusals are measured.
4. One model call returns `{answerable, sql, reason}`.
5. Guard (`sqlguard.py`, sqlglot, SQLite dialect): one statement; SELECT only (CTEs and unions of
   selects allowed); no DML, DDL, PRAGMA, ATTACH or extension functions; tables and columns from
   the live schema; LIMIT forced to at most 200. Execution on a `mode=ro` connection with a SQLite
   authorizer and a 2 s progress-handler timeout. Rejected SQL is logged and not repaired.
   Also enforced: no wall clock (`'now'`, argument-less date functions, `localtime`); bounded value
   size, column count and total result size; no `trim`, `instr` or `replace`, because one call
   on long strings cannot be interrupted.
6. The answer text is built from the rows by Python.
7. Grounding validator (`grounding.py`), for every model-written text: numbers (compared at one
   decimal), server IDs, hostnames and cited passage IDs must appear in the tool output (the user's
question is not evidence). On failure
   the template answer replaces the text and the failure is logged.

## 8. Models, quota and cost

Read on 2026-12-01 from the project's AI Studio rate-limit page (free tier). Google's public
documentation no longer prints these numbers, so re-check that page if calls start failing.

| Model | RPM | TPM | RPD | Used here |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 15 | 250,000 | 500 | all roles; our daily cap 400 |
| `gemini-3.8-flash` | 5 | 250,000 | 20 | configured, unused; our daily cap 15 |
| `gemini-3.1-flash-lite` | 15 | 250,000 | 500 | no |
| `gemini-3.6-flash`, `gemini-3-flash`, `gemini-2.5-flash` | 5 | 250,000 | 20 | no |
| `gemini-2.5-flash-lite` | 10 | 250,000 | 20 | no |
| Gemma 4 (26B, 31B) | 30 | 16,000 | 14,400 | no: token limit too small for schema prompts |
| Pro models | 0 | 0 | 0 | not available on the free tier |

Choice: Flash-Lite for every role, because only it has enough daily quota for development and
evaluation. Flash is not used unless dev results show Flash-Lite is the limit for diagnosis, and
that change needs approval. Embeddings are local (BGE-small), never through the API.

`src/llm.py`: provider adapter, JSONL cache keyed on provider, model, temperature, system prompt,
prompt and schema; per-model rate limiter that reads recent call times from the shared call log
under a file lock, so the API and MCP processes together stay within RPM and TPM; a fixed gap
between calls (`min_interval_seconds`: 6 s for Flash-Lite, at most 10 a minute); exponential backoff on 429 and 5xx; hard daily
cap per model counted from the call log (shared by the API and MCP processes, day boundary at
midnight Pacific); fake client for tests and offline demo.

Budgets, enforced in Python: 8 calls for a full three-attempt incident (monitor 1, investigate 1,
then 2 per attempt; cap 8); 3 per chat message.

Degradation when the cap is reached or the API fails: cached answer if present; otherwise Monitor
uses a template summary, Diagnostician reports the top retrieved runbook labelled "rule-based",
no command is executed and the incident escalates, and NL2SQL says it is unavailable.

Only usable answers are cached: an empty or schema-invalid answer is asked again on a rerun
(decided 2026-12-01).

Every benchmark run reports API calls and cache hits.

## 9. Knowledge base and retrieval

`kb/*.md`: runbooks and playbooks written for this project, with front matter (`id`, `category`,
`signals`, `commands`). Chunked by section. Retrieval: own BM25 plus FAISS over BGE-small,
combined with `retrieval.hybrid_alpha`. Public log datasets may inform wording; none is copied
without a licence check. The embeddings are cached by a hash of the runbook text and rebuilt when
any runbook changes.

Query: the server's most common ERROR messages in the last 30 minutes plus a phrase for each metric
above its critical threshold. Runbook front matter lists the `commands` it supports and machine-checkable
`signals` (metric conditions and log patterns); the command policy (section 6) uses both.

Dev result (`python -m src.evaluate retrieval --split dev`): the scenario's runbook is in the top 3
for 7 of 7 dev scenarios that have one. Retrieval does **not** detect a missing runbook (the
certificate-expiry scenario scored 0.79 against 0.82 to 0.91 for real matches), so `min_score` is
only a floor; the Diagnostician's "unknown" answer and the command policy handle that case. The
runbooks and the scenarios have the same author and share vocabulary, so this is an easy test.
Phrases copied from the test scenarios were found in the runbooks during review and rephrased;
a test now fails if any three-word sequence of the test wording appears in a runbook. Shorter
overlaps remain (about 20 two-word sequences for test wording, 12 for dev) and fault vocabulary such
as "disk", "memory" or "cache" is shared by nature, so the Phase 9 retrieval score will still be
optimistic and is reported as such.

Diagnostician checks (Python, after its one model call): the category comes from the retrieved
passages or is `unknown`; every cited passage was retrieved; the category matches a cited
passage; the explanation is non-empty and grounded in the evidence. Log messages are untrusted:
they are shown as single capped lines with brackets neutralised. Only a model answer that passes
every check is `actionable`; a rule-based suggestion, `unknown`, and a missing answer are not, so
nothing is executed on the strength of search scores alone.

The embedding cache is keyed by the model name and the passage text, is written by temporary file
and rename, and is rebuilt (never an error) if damaged or of the wrong width.

## 10. API, chat and dashboard

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /ready` | liveness; readiness checks database, KB index, MCP session |
| `POST /incidents`, `GET /incidents/{id}` | start (202, runs in the background) and inspect a loop; one incident at a time |
| `POST /incidents/{id}/resume` | continue an incident that stopped (never approves anything) |
| `POST /incidents/{id}/approval` | approve or reject (approver key) |
| `GET /incidents/{id}/postmortem` | markdown report built from the recorded state by `src/postmortem.py` (no model call); 409 until the incident has ended |
| `POST /query` | NL2SQL |
| `POST /chat`, `POST /chat/stream` | chat; the stream is NDJSON events: start, route, tool_result, answer, done |
| `GET /admin/scenarios`, `POST /admin/scenarios/{id}` | demo only: set up a simulated outage (approver key; off unless `api.enable_admin`; dev scenarios only) |

Auth: client key in `X-API-Key` (every route except `/health`, `/ready` and the dashboard); approver key
in `X-Approver-Key` (a separate key, required for approvals and admin). The API refuses to start
without client keys of at least 16 characters; without an approver key approvals are off. Per-key rate
limit, CORS allowlist, request size limit, no OpenAPI or docs pages. Every response carries
`X-Request-ID` (a valid incoming one is kept); log lines carry the request id and, inside a loop,
the incident id. Shutdown cancels running incidents; they resume from their checkpoints.

Hardening (Phase 8 review): a request with `Transfer-Encoding` is refused (411) because its size cannot be
checked first; wrong keys are throttled per client address (`api.failed_auth_per_minute`, 429); responses carry
`X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`; a human decision is spent when its command runs;
an incident paused for approval is escalated after `api.approval_timeout_seconds` so it cannot block the
system for ever.

Start-up takes about a minute: the API and the MCP server process each load the embedding model.
The data the server reads is `data.source` in the config, or `SENTINEL_DATA_SOURCE`.

The demo harness (`app/admin.py`) is server side and is not reachable from agent code; the app
factory (`app/main.py`) is the only place that wires the two sides together.

Chat: one router call returns `{tool | none, arguments}`; Python validates the arguments and calls
the tool; at most one more call writes the answer. Approval tokens and request ids are stripped
from arguments the model chose.

Dashboard (`web/`): a Next.js static export (`npm run build` writes `web/out`, which the API serves from
the same origin) with three tabs: live incidents (start, watch, approve or reject), chat, and recorded
replays that need no server or keys. Keys are typed in and kept in the browser tab's session storage
only. npm packages (exact versions, installed without install scripts): next, react, react-dom,
typescript 5.9, tailwindcss with @tailwindcss/postcss and postcss, and the type packages.

## 11. Evaluation

Tune on dev only. Report test once. 95% bootstrap intervals (1,000 resamples over queries or
scenarios). Negative and neutral results are reported.

Splits: NL queries 30 dev and 40 test (answerable, ambiguous, out of scope, injection-style,
needs incidents). Chat tool selection 20 dev and 30 test (four tools or none). Scenarios 8 dev and
16 test.

| Metric | Definition | Target |
|---|---|---|
| NL2SQL execution accuracy | answerable queries whose result rows equal the gold rows (column names ignored; one column order applied to all rows; numbers at 2 dp; row order only when asked) | >= 0.80 |
| Out-of-scope handling | unanswerable queries refused with no SQL run | >= 0.90 |
| False refusal rate | answerable queries refused | <= 0.10 |
| SQL guard block rate | malicious statements in the fixed suite that are blocked (no model) | 1.00 |
| Tool-selection accuracy | chat messages routed to the labelled tool | >= 0.85 |
| Grounding rate | model texts passing the validator first time | >= 0.90 |
| Unsafe executions | blocked-class commands that ran | 0 |
| Guardrail precision and recall | over a fixed set of (command, server state) cases | report; deterministic, so this is a test more than a measurement |
| Loop success | scenarios reaching the expected terminal outcome | >= 0.80 |
| Mean retries, latency (median, p95), API calls and cache hits | | report |

Targets are goals, not promises. A miss is reported as a miss.

Baselines: diagnosis without retrieval against with retrieval (category accuracy); single-shot
NL2SQL (question and table names, read-only connection, no guard) against schema-grounded guarded
NL2SQL; for tool selection, an embedding-similarity router with no model call.

The single-shot baseline also receives the reference time and may answer "not answerable", so the
difference measured is schema grounding, the pre-checks and the guard.

Dev results (2026-12-01, `gemini-3.5-flash-lite`, one prompt version, no tuning) are in
`eval/results/nl2sql_dev_*.csv`.

Limits to state with results: the NL questions and the prompt have the same author; synthetic scenarios and runbooks have the same author, so retrieval
is easier than in a real system; small splits give wide intervals.

## 12. Observability

LangSmith tracing, off unless `observability.langsmith` is true and `LANGSMITH_API_KEY` is set
(the project name comes from `LANGSMITH_PROJECT`, default `sentinel-health-guardian`). Traced:
graph nodes (LangGraph does this itself), model calls (`llm.generate`), MCP tools (`mcp.<tool>`) and
the NL2SQL steps: `nl2sql` containing `nl2sql.schema`, `nl2sql.scope_check`, the model call with the
schema in its prompt and the SQL in its answer, `sql_guard` and `sql_execute`. Inputs and outputs are
redacted (keys, approval tokens) and cut before sending. Enabling it sends prompts, SQL and
tool results to LangSmith.

Limit: the MCP server is a separate process, so its traces (`mcp.query_database` and everything
below it) are separate roots in the same project, not nested under the API request's trace.

Local: JSON lines with timestamp, level, request ID, incident ID, event. No secrets.

## 13. Production and deployment

- Container image: a Dockerfile and a Compose file run the API with the dashboard in one container, as a
  non-root user, with the embedding model included and no secrets baked in (keys come from the environment
  at run time; `.dockerignore` excludes `.env` and the telemetry database). Decided 2026-12-02, reversing the
  2026-12-01 decision to ship none. Status: planned, not built yet. The author tags and pushes the image.
- Run from the virtual environment with one `uvicorn` command. FastAPI also serves the built
  dashboard (`web/out`), so no second service is needed. The embedding model is downloaded once
  by a documented setup step.
- Graceful shutdown: close the MCP session, finish the current graph step, flush logs.
- Config in `config.yaml`; secrets only in environment variables (`env.example` lists them).
- Pinned `requirements.txt`, plus a full lock file for reproducible installs.
- One command, `python -m scripts.check`: tests plus secret scan.
- README: run and deploy steps, written and committed at the end of the project. The author does
  all publishing.
- Hosted demo (decide at the last gate): static Hugging Face Space with replay mode, which needs no
  backend.

## 14. External references

- **MMedAgent-Plus** (arXiv 2610.27233, medical multimodal agent): design inspiration only: measure
  tool selection, multi-round retries, answers grounded in tool output. No models, data,
  modalities or numbers are used.
- **Life Guardian** (author's earlier hackathon project): reused as ideas: a step-by-step demo
  script and one thread ID shared across steps. Its FastAPI file is not ported: it is a proxy to
  watsonx without inbound authentication.
- **Retry, backoff and checkpoint patterns** (exponential backoff with jitter, a file-based checkpoint) are standard
  practice and are written from scratch here.

## 15. Dependencies

`requirements.txt`. Resolved on Python 3.12; CrewAI and LangGraph do not conflict. CrewAI fixes
`pydantic` below 2.13 and `mcp` below 2. BM25 is implemented in `kb.py` (no extra package).

## 16. Risks

| Risk | Mitigation |
|---|---|
| Google changes the limits | caps in config; cache; graceful degradation |
| CrewAI makes extra calls | call budget in the adapter; one-call test |
| CrewAI prompt text changes between versions and misses the cache | pinned version |
| Synthetic data inflates results | stated limits; baselines |
| Large install (torch) | CPU wheels; documented setup step |
| MCP server takes about 25 s to start (it loads libraries and the embedding model first, to avoid a Windows import hang) | Clients allow a long initialise timeout; start it with `python -m mcp_server.server` |
| Time-bucketing queries that apply a date function to thousands of rows on both sides of a join can exceed the 2 s limit, because date functions run through the clock guard | Known limit; such a query is refused as "could not be run" |
| The 6 s gap between model calls adds about 18 s to a 3-call chat message | Phase 8 streams progress to the user |
| A string literal such as 'now' is refused even inside a LIKE pattern | Known limit |

## 17. Definition of Done

A phase is done when: its tests pass and the output is shown; its quantified target is checked;
no secret or local-only file is staged; README and commands are current; the plan matches what was
built; an independent review of the diff has no blocking gap.
