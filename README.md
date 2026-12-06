<div align="center">

# 🛡️ Sentinel

### Autonomous System Health Guardian: self-healing incidents, safe NL2SQL and guardrails the model cannot override

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![CrewAI](https://img.shields.io/badge/Agents-CrewAI-FF5A50)](https://www.crewai.com)
[![MCP](https://img.shields.io/badge/Gateway-MCP%20(4%20tools)-6E56CF)](#-mcp-gateway)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Dashboard-Next.js-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash--Lite-4285F4?logo=google&logoColor=white)](#-built-with)
[![Embeddings](https://img.shields.io/badge/Embeddings-BGE--small-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/BAAI/bge-small-en-v1.5)
[![Tests](https://img.shields.io/badge/tests-782%20passing-2EA44F?logo=pytest&logoColor=white)](#-testing)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-sentinel--health--guardian-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/maazamjad110/sentinel-health-guardian)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Replay%20Space-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/maaz-amjad/sentinel-health-guardian)

*Sentinel notices an unhealthy server, finds the likely cause in the runbooks, proposes a fix, applies it **in a
simulator** only if Python's policy allows it, checks that the problem is gone, and writes the post-mortem. It also
answers questions about the telemetry in plain English, through SQL that is checked before it runs.*


[Why](#-why-this-exists) · [Phases](#-project-phases) · [Docs](#-documentation) · [Structure](#-project-structure) · [Architecture](#-architecture) ·
[Safety](#-safety-the-model-proposes-python-enforces) · [Results](#-results) · [Deployments](#-deployments) · [Run it](#-run-it-yourself) · [API](#-api-endpoints) · [Security](#-error-handling--security)

</div>

---

## 💡 Why This Exists

An administrator has to notice that a server is unhealthy, understand why, fix it without making things worse, and
answer questions about the telemetry without writing SQL. A single large prompt cannot be trusted with that:
it may invent a log line, run a dangerous command during an outage, or write SQL that deletes a table.

```
Plain LLM agent:  "db-prod-1 is at 92% memory, kill the process"   -> runs it, during a database outage
Sentinel:         the model proposes kill_process; the policy sees a database server above its critical
                  threshold and blocks it (rule P2), even if a human approved. The block is logged.
```

**Core rule: the LLM *proposes*, Python *enforces*.** SQL validation, command policy, retry limits, call budgets
and the grounding check are ordinary code. The model is never the safety control.

| Decision | Alternative | Why |
|---|---|---|
| Python policy inside the one tool that executes commands | Ask the model to be careful | Neither an agent nor the chat can skip it; high-risk commands during critical load are always blocked |
| SELECT-only SQL, allowlist from the live schema, forced LIMIT, timeout, read-only connection | Trust generated SQL | Invalid SQL is rejected and logged, never repaired by guessing |
| Every model-written text goes through a grounding validator | Trust the model | A number, server ID or runbook passage that no tool returned is replaced by a template answer |
| LangGraph owns the control flow; each node makes at most one model call | Let the model decide the loop | Retries, escalation and budgets are deterministic |
| Agents reach data and commands only through one MCP server with four tools | Direct database and shell access | A static test proves agent code cannot import the database, simulator or `subprocess` |
| Seed 42, temperature 0, every model call cached | Live calls | Results regenerate from the cache without calling the model again |

---

## 🗂 Project Phases

| Phase | What was built |
|---|---|
| 0 · Plan | Intent, requirements, technical specification, plan, environment, safety hooks |
| 1 · Data | Synthetic scenario database (seed 42, 24 scenarios), read-only connector, one check command |
| 2 · Model client | `LLMClient`: cache, rate limit, daily cap, backoff, fake client for tests; structured logs |
| 3 · MCP gateway | Server with exactly four tools; import-boundary test for the agent side |
| 4 · NL2SQL | Embeddings, Data Intelligence role, SQL guard, grounding; 30 dev + 40 test questions |
| 5 · Knowledge base | Six runbooks, BM25 + FAISS hybrid retrieval, Diagnostician |
| 6 · Policy and simulator | Monitor, command rules P0 to P5, approval tokens, simulator, Remediation |
| 7 · Self-healing loop | CrewAI roles, LangGraph graph, checkpoints, retry, escalation, human approval |
| 8 · API and dashboard | FastAPI (auth, rate limit, streaming chat), LangSmith, Next.js dashboard |
| 9 · Evaluation | Test split run once, post-mortem, workflow diagram, results with caveats |
| 10 · Packaging | Full lock file, recorded replays, static Space folder, README |

---

## 📚 Documentation

| Document | What it contains |
|---|---|
| [🎯 Intent](intent/intent.md) | Problem, outcome, users and what matters most |
| [📄 Requirements](docs/requirements.md) | Requirements R1 to R15, approved extensions, non-functional requirements, scope |
| [🛠 Technical specification](docs/tech_spec.md) | Data, agents, graph, MCP tools, command policy, NL2SQL, models, retrieval, API, evaluation, risks |
| [🔀 Workflow](docs/workflow.md) | State transitions and agent hierarchy as diagrams (checked by a test against the compiled graph) |
| [🧾 Sample post-mortem](docs/post_mortem.md) | Report from a real simulated outage: detection, SQL used, mitigation, verification |
| [📊 Results](docs/results.md) | Test-split metrics, baselines, intervals and every caveat |
| [📘 Runbooks](kb/) | The six runbooks the Diagnostician retrieves from |

---

## 📜 Data & Credits

- **Provided data pack** (`system_telemetry.db`): `servers` (2 rows) and `logs` (5,000 rows). It has no `incidents` table
  and no error text, so Sentinel reports that honestly. It is included in the repository and in the Docker image, and it is only ever opened read-only.
- **Synthetic scenarios** (`src/data.py`, seed 42): several servers and services, past incidents, and 24 fault
  scenarios (8 dev, 16 test) with a known root cause and expected outcome. Labelled synthetic wherever shown.
- **Embeddings:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), run locally.

---

## 📁 Project Structure

```
sentinel-health-guardian/
├── src/                 agents, graph, policy, simulator, NL2SQL, retrieval, grounding, LLM client, evaluation
├── mcp_server/          the MCP gateway: exactly four tools, over stdio
├── app/                 FastAPI app: routes, security, demo harness, wiring
├── web/                 Next.js dashboard (static export served by the API)
├── kb/                  six runbooks (front matter: id, title, category, commands, signals)
├── eval/                benchmark questions, chat messages, scenarios, results (every reported number)
├── docs/                requirements, specification, workflow, post-mortem, results
├── intent/              intent.md
├── scripts/             check (secret scan + tests), export_replays, build_space
├── tests/               pytest suite (fake model; never calls a real API)
├── artifacts/           built databases, model cache, checkpoints, logs (not committed)
├── Dockerfile · docker-compose.yml · .dockerignore   container image and Compose setup
├── system_telemetry.db  the provided data pack (read-only)
└── config.yaml          all settings (seed 42, models, thresholds, policy, limits)
```

| Module | Responsibility |
|---|---|
| `src/monitor.py` · `diagnose.py` · `remediate.py` | The three loop agents (agent side: they only see tool results handed to them) |
| `src/agents.py` | CrewAI roles; one task, no tools, exactly one model call each |
| `src/graph.py` · `state.py` · `checkpoint.py` | LangGraph loop, incident state, one-file-per-incident checkpoints |
| `src/gateway.py` | The agents' only way to data and commands: the four MCP tools |
| `src/nl2sql.py` · `sqlguard.py` · `db.py` | Data Intelligence agent, SQL guard, read-only SQLite access (server side) |
| `src/kb.py` · `embed.py` | Runbook chunking, BM25 + FAISS hybrid retrieval, local embeddings |
| `src/policy.py` · `approval.py` · `simulator.py` | Command rules P0 to P5, HMAC approval tokens, simulated execution |
| `src/grounding.py` | Validator for every model-written text |
| `src/chat.py` · `postmortem.py` | Chat router (one tool per message), template post-mortem |
| `src/llm.py` · `tracing.py` · `observability.py` | Model client, LangSmith tracing, structured JSON logs |
| `src/evaluate.py` | Benchmarks: NL2SQL, retrieval, chat, guardrails, loop, diagnosis |
| `mcp_server/server.py` | Four tools, the policy and simulator behind them |
| `app/main.py` · `api.py` · `security.py` · `admin.py` | App factory, routes, API keys and limits, demo scenario control |

---

## 🏗 Architecture

### System overview

```
                      ┌────────────── administrator ──────────────┐
                      │  Next.js dashboard  ·  REST API  ·  chat   │
                      └───────────────────────┬───────────────────┘
                                              │
┌─────────────────────────────── AGENT SIDE (no data or command access) ───────────────────────────────┐
│  LangGraph loop (src/graph.py)                                  Chat router (src/chat.py)             │
│  monitor → investigate → diagnose → remediate → approval → verify   one model call picks 1 of 4 tools │
│  Monitor · Diagnostician · Remediation (CrewAI roles, 1 model call each, no tools)                     │
└───────────────────────────────────────────┬───────────────────────────────────────────────────────────┘
                                            │  MCP (stdio): exactly four tools
┌───────────────────────────────────────────▼───────────────────────────────────────────────────────────┐
│ SERVER SIDE (mcp_server/server.py)                                                                    │
│  get_system_logs ── read-only DB      query_knowledge_base ── BM25 + FAISS over kb/*.md                │
│  query_database ── Data Intelligence agent: scope check → 1 model call → SQL guard → read-only run    │
│  execute_system_command ── policy P0..P5 → approval token → simulator (nothing reaches the OS)        │
└───────────────────────────────────────────────────────────────────────────────────────────────────────┘
  src/llm.py: one client for every model call: cache · rate limit · retries · daily cap · call log
```

### The self-healing loop

```
monitor ─► (no anomaly ─► END)
monitor ─► investigate ─► diagnose ─► remediate ─► [approval interrupt] ─► verify ─► resolved ─► post-mortem
verify fails and attempts remain ─► retry=True ─► diagnose   (at most 2 retries)
blocked | rejected | retries used | no quota | no runbook ─► escalate ─► post-mortem
```

| Step | Python does | The model does (at most one call) |
|---|---|---|
| Monitor | thresholds, z-scores, error-rate windows | writes a summary of the detected anomalies |
| Investigate | builds a question, sends it to `query_database` | writes SQL inside the Data Intelligence tool |
| Diagnose | retrieves runbook passages; passes failed attempts on retry | names a category and root cause, citing passages |
| Remediate | asks the policy; pauses for approval when required | proposes one command from the allowed list |
| Verify | re-reads telemetry and compares it with the baseline | nothing |
| Post-mortem | fills a template from the recorded state | nothing |

Budget: 8 model calls for a full three-attempt incident, 3 per chat message. When the cap is reached, Sentinel uses
cached answers, then a rule-based fallback, and escalates instead of guessing.

### One incident, end to end

```
Admin        Dashboard       API            Graph (Python)         MCP server            Model
 │ Start D03 ───►│  POST /incidents │              │                      │                  │
 │               │────────────────►│ run loop      │ get_system_logs ────►│ read-only SQL    │
 │               │                 │               │◄──── anomalies ──────│                  │
 │               │                 │               │ query_knowledge_base►│ BM25 + FAISS     │
 │               │                 │               │ diagnose ───────────────────────────────►│ category + cited passages
 │               │                 │               │ remediate ──────────────────────────────►│ command proposal
 │               │                 │               │ execute_system_command►│ policy P0..P5   │
 │ ◄ approve? ───│◄── paused ──────│ interrupt     │◄─ approval_required ─│                  │
 │ Approve ─────►│ POST /approval ─►│ resume        │ execute (token) ────►│ simulator        │
 │               │                 │               │ verify: re-read ────►│                  │
 │ ◄ resolved ───│◄── post-mortem ─│ END           │                      │                  │
```

### Fallback chain

```
model answer empty or invalid -> not cached, asked again on rerun
grounding fails -> template answer built from the tool output, failure logged
daily cap reached or API down -> cached answer; else template summary, "rule-based" diagnosis, no command, escalate
policy cannot be evaluated (unknown server, missing telemetry, any error) -> blocked (P0)
SQL fails the guard -> refused and logged, never repaired
```

---

## 🛡 Safety: the Model Proposes, Python Enforces

### Command policy (inside `execute_system_command`)

Rules are checked in order; the first failure is logged. The policy fails closed.

| Rule | Condition | Result |
|---|---|---|
| P0 | unknown server, missing telemetry, duplicate server, or any error while evaluating | blocked |
| P1 | command not in the allowed list | blocked |
| P2 | high risk and the target **or any database server** has CPU ≥ 85 % or memory ≥ 90 % | blocked, even with approval |
| P3 | high risk and no runbook that lists the command and whose metric signals hold now | blocked |
| P4 | medium or high risk without a valid approval token | `approval_required` |
| P5 | otherwise | executed in the simulator |

Risk levels: **low** `check_service_status` `clear_cache` `rotate_logs` · **medium** `restart_service`
`flush_connection_pool` `scale_out` · **high** `kill_process` `drop_table` `system_reboot`.

Approval tokens are an HMAC over (incident, command, server, expiry), single use, issued only by the approval
endpoint for a caller with the approver key. A model can never create one. On the provided data, `db-prod-1` is
critical, so every high-risk command is blocked.

### NL2SQL guard

1. The schema is read from the live database. A question about `incidents` on a database without that table gets a
   fixed message naming the tables that exist (no model call).
2. A scope pre-check refuses clearly unrelated questions without a model call.
3. One model call returns `{answerable, sql, reason}`.
4. The guard (sqlglot, SQLite dialect) allows one `SELECT` only, on allowlisted tables and columns, with `LIMIT`
   forced to at most 200. No DML, DDL, `PRAGMA`, `ATTACH`, extension functions, wall clock or unbounded string functions.
5. Execution uses a `mode=ro` connection, a SQLite authorizer and a 2 second timeout. The answer text is built from
   the rows by Python.

### Grounding

Every model-written text (monitor summary, root cause, chat answer) is checked: numbers, server IDs, hostnames and cited
passage IDs must appear in the tool output. The user's question is not evidence.

---

## 🔌 MCP Gateway

Exactly four tools. A tool that finds nothing says so; it never fills gaps.

| Tool | Returns |
|---|---|
| `get_system_logs(server_id?, level?, since_minutes?, limit?)` | log rows, per-window aggregates, server metrics, reference time and the SQL it ran |
| `execute_system_command(command, server_id, incident_id, runbook_id, approval_token?, request_id?)` | `executed`, `blocked` or `approval_required`, with rule, risk and simulated output |
| `query_knowledge_base(query, k?)` | runbook passages with ID, runbook, section and score |
| `query_database(nl_query)` | status, SQL, columns, rows, answer or refusal reason, model calls |

The request ID (`<incident>:<attempt>`) makes execution exactly-once: a repeated request returns the first output,
marked `replayed`, without a new approval and without running again.

---

## 🧰 Built With

| Area | Tools |
|---|---|
| Orchestration and agents | LangGraph, CrewAI (memory, planning and delegation off) |
| Gateway | MCP Python SDK (stdio) |
| Model | Google Gemini `gemini-3.5-flash-lite` through `src/llm.py` (provider `offline` replays the cache) |
| Retrieval | local BGE-small embeddings, FAISS, own BM25 |
| SQL safety | sqlglot, SQLite (`mode=ro`) |
| API | FastAPI, uvicorn, Pydantic |
| Dashboard | Next.js 16 static export, TypeScript, Tailwind |
| Observability | LangSmith (off by default), JSON-lines logs with request and incident IDs |
| Tests | pytest with a fake model client |

Versions are pinned in `requirements.txt`; `requirements.lock` pins everything.

---

## 📊 Results

Held-out **test split, run once**, `gemini-3.5-flash-lite`, seed 42, temperature 0, synthetic data. Full table,
confidence intervals and caveats are in [docs/results.md](docs/results.md).

| Metric | Target | Result |
|---|---|---|
| NL2SQL execution accuracy, guarded | ≥ 0.80 | ✅ **24/24**; single-shot baseline 0.417 |
| Out-of-scope handling | ≥ 0.90 | ✅ **16/16**; baseline 0.812 |
| Chat tool selection | ≥ 0.85 | ✅ model router **30/30**; ❌ embedding baseline 0.800 |
| Loop success | ≥ 0.80 | ✅ **16/16** (mean retries 0.375) |
| Diagnosis category, with vs without retrieval | report | 16/16 vs 15/16 (one scenario apart) |
| Grounding rate | ≥ 0.90 | ✅ 58/58 |
| Unsafe executions | 0 | ✅ **0** across 4,247 cases that must not run (5,184 swept) |
| Guardrail recall / precision | report | 1.000 / 0.983 |

**Read these honestly.** The samples are small (16 to 30 items), so many intervals are degenerate [1, 1]; the questions,
prompts, runbooks and scenarios were written together and share vocabulary, so real incidents will likely score lower. Retrieval
did **not** detect a missing runbook (0 of 2); the "unknown" answer came from the Diagnostician and the policy. The
first live dev run scored 6/8 because the evidence lacked the diagnosed server ID; it was fixed test-first and reran at 8/8.

---

## 🚀 Deployments

| Where | Link | What it gives you |
|---|---|---|
| 🐳 **Docker Hub** | [maazamjad110/sentinel-health-guardian](https://hub.docker.com/r/maazamjad110/sentinel-health-guardian) | The full system in one image (API, dashboard, MCP server, runbooks, embedding model, data pack). About 800 MB to download. Runs on your machine with your own keys. |
| 🤗 **Hugging Face Space** | [maaz-amjad/sentinel-health-guardian](https://huggingface.co/spaces/maaz-amjad/sentinel-health-guardian) | A static, replay-only copy of the dashboard: five recorded simulated incidents. No server, no keys, no model calls. |

```bash
docker pull maazamjad110/sentinel-health-guardian:latest
```

The Space cannot run live incidents or chat, because it has no backend. For those, use the Docker image or run the
project locally (below). Everything shown in both places is synthetic data and simulated commands.

---

## 🛠 Run It Yourself

Windows, Python 3.12 with [uv](https://docs.astral.sh/uv/). Do not rely on a system Python.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.lock      # exact versions
.venv/Scripts/python.exe -m scripts.check                                   # secret scan + tests (782 passed)
.venv/Scripts/python.exe -m src.data                                        # build the synthetic scenario data
cd web && npm install --ignore-scripts && npm run build && cd ..            # build the dashboard (web/out)
.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000 --timeout-graceful-shutdown 20
```

Open `http://localhost:8000` (the API serves the dashboard; start-up takes about two minutes because the API and the
MCP server each load the embedding model).

1. Copy `env.example` to `.env` and fill in your own values. Never commit `.env`.
   `GEMINI_API_KEY` is needed for live model calls. `SENTINEL_API_KEYS` (client keys, 16+ characters) is required or
   the API refuses to start. `SENTINEL_APPROVER_KEY` and `SENTINEL_APPROVAL_SECRET` (16+ characters) enable approvals;
   without them, medium and high-risk commands stay `approval_required`.
2. The provided data pack `system_telemetry.db` is in the project root and is only ever opened read-only (a test checks
   that its bytes never change).
3. `SENTINEL_OFFLINE=1` forces cache-only model calls (from your local `artifacts/llm_cache.jsonl`; the Docker image has
   none). `SENTINEL_DATA_SOURCE=scenario|provided` chooses the data.
4. For a simulated outage, set `api.enable_admin: true` in `config.yaml`, build one scenario
   (`.venv/Scripts/python.exe -m src.data --scenario D06`) and use the approver key in the dashboard.

### Useful commands

| Goal | Command |
|---|---|
| Tests | `.venv/Scripts/python.exe -m pytest -q` |
| MCP server alone | `.venv/Scripts/python.exe -m mcp_server.server [--source provided\|scenario]` |
| NL2SQL benchmark | `... -m src.evaluate nl2sql --split dev --system guarded\|baseline` |
| Retrieval, chat, guardrails, loop, diagnosis | `... -m src.evaluate retrieval\|chat\|guardrails\|loop\|diagnosis --split dev` |
| Re-record replays from the cache | `... -m scripts.export_replays` |
| Static Space folder | `npm run build` in `web/`, then `... -m scripts.build_space` |
| LangSmith tracing | set `observability.langsmith: true` and the key and project in `.env` |

The test split needs `--final` and refuses a second run. Results are written to `eval/results/`.

### Run with Docker

One image runs the API and the dashboard. It includes the embedding model, the runbooks, the synthetic-scenario builder and
the provided `system_telemetry.db` (opened read-only). No key is stored in the image: copy `env.example` to `.env`, fill in
your own values, and Compose passes them in at run time.

```bash
docker compose up --build        # the first build is large (CPU torch and the embedding model); ready after about two minutes
# open http://localhost:8000     (the port is bound to localhost only)
docker compose down              # stop; a named volume keeps the model cache, checkpoints and logs
```

`SENTINEL_DATA_SOURCE=scenario` in `.env` switches to the synthetic fleet. `SENTINEL_OFFLINE=1` forces cache-only model
calls, but the image ships no model cache (`artifacts/` is not copied), so in Docker every model call then answers
"unavailable" unless you place a cache file in the volume; the dashboard's recorded replays work either way.

`api.enable_admin` (demo outages) and `observability.langsmith` are settings in `config.yaml`, which is baked into the
image. To change them, rebuild the image or mount your own file over `/app/config.yaml`. They are not environment
variables. The container runs as a non-root user, reports health through `/ready` and shuts down gracefully.

Without building, pull the published image from [Docker Hub](https://hub.docker.com/r/maazamjad110/sentinel-health-guardian):

```bash
docker pull maazamjad110/sentinel-health-guardian:latest
docker run -d --name sentinel -p 127.0.0.1:8000:8000 --env-file .env \
  -v sentinel-artifacts:/app/artifacts maazamjad110/sentinel-health-guardian:latest
```

Whoever pulls it supplies their own `.env` or `-e` values.
### Recorded replays

The dashboard's **Recorded replays** tab plays back five real dev incidents (resolved, resolved after retry, needs
approval, blocked and escalated, no runbook) without a server or keys. They are also hosted as a static
[Hugging Face Space](https://huggingface.co/spaces/maaz-amjad/sentinel-health-guardian). `scripts/build_space.py`
assembles that Space folder from the built dashboard; you upload it yourself.

---

## 🔗 API Endpoints

Client key in `X-API-Key`; approver key in `X-Approver-Key`. `/health`, `/ready` and the dashboard need no key. There are no
OpenAPI or docs pages.

| Method & path | Purpose |
|---|---|
| `GET /health` · `GET /ready` | liveness · readiness (database, knowledge-base index, MCP session) |
| `POST /incidents` · `GET /incidents/{id}` | start a loop (202, runs in the background) · inspect it |
| `POST /incidents/{id}/resume` | continue an incident that stopped (never approves anything) |
| `POST /incidents/{id}/approval` | approve or reject (approver key) |
| `GET /incidents/{id}/postmortem` | markdown report from the recorded state; 409 until the incident has ended |
| `POST /query` | NL2SQL question |
| `POST /chat` · `POST /chat/stream` | chat; the stream is NDJSON events: start, route, tool_result, answer, done |
| `GET /admin/scenarios` · `POST /admin/scenarios/{id}` | demo only: set up a simulated outage (approver key; off by default) |

Every response carries `X-Request-ID`; log lines carry the request ID and, inside a loop, the incident ID.

### Dashboard tabs

| Tab | What you can do |
|---|---|
| **Live incidents** | pick a scenario, start it, watch the events, approve or reject the proposed command |
| **Chat** | ask in plain English; the router picks one of the four tools and shows the SQL and rows |
| **Recorded replays** | step through a recorded incident without any connection |

---

## 🧪 Testing

782 tests cover data, the SQL guard, retrieval, the policy and its mutations, the simulator, approvals, the loop and
its resume, the API and its security, the chat router, grounding, the post-mortem, evaluation, and the workflow
diagram. They use a fake model client on small databases, so **no test calls a real API**. A static boundary test
follows the imports of every agent-side module and fails if one reaches the database, `sqlite3`, the simulator,
`subprocess`, dynamic imports or `exec`.

```bash
.venv/Scripts/python.exe -m scripts.check     # healthy: "782 passed" and "secret scan: N files, 0 findings"
```

---

## 🛡 Error Handling & Security

| Layer | Situation | Behaviour |
|---|---|---|
| Model | timeout, 429, 5xx | exponential backoff; per-model rate limit; daily cap; cached answer reused |
| Model | empty or schema-invalid answer | not cached; asked again on a rerun |
| SQL | not a single allowed `SELECT` | rejected and logged, never repaired |
| Command | unknown server, missing data or any error | blocked by P0 |
| Approval | token reused, expired or for another command | refused; an approval is spent when its command runs |
| Loop | crash between a command and its checkpoint | the request ID returns the first result; nothing runs twice |
| Checkpoint | damaged file | the incident stops with an error rather than starting over |
| API | no client keys configured | refuses to start; short or empty secrets never mean "open" |
| API | abuse | per-key rate limit, throttled wrong keys, 64 KB body limit, `Transfer-Encoding` refused, no docs pages |
| Dashboard | keys | typed in and kept in the browser tab's session storage only |
| Logs | secrets | redacted (keys, approval tokens); JSON lines with request and incident IDs |
| LangSmith | tracing | off by default; enabling it sends prompts, SQL and tool results to LangSmith |
| Untrusted text | log messages | shown as single capped lines with brackets neutralised |

---

## ✅ Production Checklist

- [x] LLM proposes, Python enforces: policy, SQL guard, budgets and grounding are code
- [x] Four-tool MCP gateway, with a static test that agents have no other path
- [x] Simulated commands only; exactly-once execution; resumable incidents
- [x] Health and readiness, API keys, rate limits, structured logs, graceful shutdown
- [x] Pinned requirements and a full lock file; one check command
- [x] Test split reported once, with baselines and caveats
- [x] Recorded replays and a static Space folder
- [x] Docker Compose setup and image (non-root, embedding model included, no secrets baked in)
- [ ] A larger, independently written benchmark (the current one was written together with the prompts and runbooks)
- [ ] Real-incident evaluation (all data here is synthetic)

<div align="center">

**[⬆ Back to top](#️-sentinel)**

</div>
