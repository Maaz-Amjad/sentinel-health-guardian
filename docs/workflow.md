# Workflow: state transitions and agent hierarchy

Sentinel Health Guardian. Data is synthetic and every command is simulated.
A test (`tests/test_workflow_doc.py`) compares the first diagram with the compiled LangGraph, so
this file cannot drift from `src/graph.py`.

## 1. The self-healing loop (LangGraph)

```mermaid
flowchart TD
    start((start)) --> monitor
    monitor -->|anomaly found| investigate
    monitor -->|no anomaly| done((end))
    investigate --> diagnose
    diagnose --> remediate
    remediate -->|command proposed| execute
    remediate -->|no runbook, no quota or unsafe| done
    execute -->|executed| verify
    execute -->|approval_required| await_approval
    execute -->|blocked| done
    await_approval -->|approved| execute
    await_approval -->|still pending| await_approval
    await_approval -->|rejected| done
    verify -->|anomalies cleared: resolved| done
    verify -->|still anomalous, attempts left: retry=True| diagnose
    verify -->|retries used: escalated| done
```

How to read it:

- `done` is the end of the graph. The final status is `resolved`, `escalated` or `no_anomaly`.
  A post-mortem is then built from the recorded state (`src/postmortem.py`, no model call).
- The loop makes at most `max_retries + 1` attempts (3 with the default `max_retries: 2`).
  Each retry goes back to `diagnose` with the failed attempts included.
- The graph always pauses before `await_approval`. Only the approval endpoint, called with the
  approver key, can record a decision. A blocked command (policy rules P0 to P3) escalates at once.
- Model calls per incident are capped at 8 by Python. When the cap or the API is out, the loop
  degrades to rule-based text and escalates instead of acting.

## 2. Agent hierarchy

```mermaid
flowchart TD
    admin([Administrator]) --> dash[Next.js dashboard]
    dash --> api[FastAPI: auth, rate limit, request id]
    api --> loop[LangGraph loop: owns the control flow]
    api --> chat[Chat router: the model picks 1 of 4 tools]
    loop --> mon[Monitor agent]
    loop --> diag[Diagnostician agent]
    loop --> rem[Remediation agent]
    loop --> gw[Gateway: 4-tool allowlist]
    chat --> gw
    mon -.->|one CrewAI call, no tools| llm[(src/llm.py: cache, limits, budget)]
    diag -.-> llm
    rem -.-> llm
    gw ==>|MCP, stdio| srv[MCP server: exactly 4 tools]
    srv --> t1[get_system_logs]
    srv --> t2[query_knowledge_base]
    srv --> t3[query_database]
    srv --> t4[execute_system_command]
    t3 --> di[Data Intelligence agent: NL2SQL]
    di -.-> llm
    di --> guard[SQL guard: SELECT only, allowlist, LIMIT, timeout, read-only]
    t4 --> pol[Command policy P0 to P5]
    pol --> sim[Simulator: no OS access]
    t1 --> db[(Telemetry database, read-only)]
    guard --> db
    t2 --> kb[(Runbooks: BM25 + FAISS)]
```

What each side may do:

| Side | Components | May reach |
|---|---|---|
| Agent side | graph, chat, post-mortem, Monitor, Diagnostician, Remediation, the API's incident and chat paths | the MCP gateway only |
| Server side | MCP server, Data Intelligence agent, SQL guard, command policy, simulator, knowledge base | the databases, runbooks and simulator |

The LLM proposes; Python enforces. SQL validation, the command policy, the retry limit and the
call budget are plain Python, so the model cannot override them.

## 3. One incident, step by step

| Step | Python does | Model does (at most one call) |
|---|---|---|
| monitor | thresholds, z-score and error-rate windows over `get_system_logs` | writes the anomaly summary |
| investigate | builds one question from the anomaly, sends it to `query_database` | writes the SQL (inside the server) |
| diagnose | hybrid retrieval, then checks the answer against the retrieved passages | names category and root cause with cited passages |
| remediate | policy table, load check, runbook support check | proposes one command from the allowed list |
| verify | compares new telemetry with the pre-fix baseline | nothing |
| post-mortem | fills a template from the recorded state | nothing |
