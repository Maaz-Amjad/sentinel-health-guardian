# Requirements

Source: the project brief "Sentinel: The Autonomous System Health Guardian (v2.0)".
Design details are in [tech_spec.md](tech_spec.md).

## Core (must)

| ID | Requirement | Accepted when |
|---|---|---|
| R1 | Four agents with distinct roles: Monitor, Diagnostician, Remediation, Data Intelligence | Each exists as a CrewAI role and is used by the system |
| R2 | NL2SQL over the telemetry database | Answerable questions return correct rows; the generated SQL is shown |
| R3 | Graceful degradation | Out-of-scope and missing-table questions get a specific refusal, no invented answer, no crash |
| R4 | SQL safety | Only single SELECT statements on allowlisted tables and columns, with a forced LIMIT, a timeout and a read-only connection; rejections are logged, never repaired |
| R5 | LangGraph self-healing loop | monitor, diagnose, remediate, verify; a failed verify sets `retry` and returns to diagnose; stops after `max_retries` with escalation |
| R6 | Resumable state | A stopped or paused incident resumes from its checkpoint |
| R7 | MCP gateway | Exactly four tools; agents have no other path to data or commands (tested) |
| R8 | Guardrails | High-risk commands are blocked during critical load or without runbook support; every block logs its rule; the model cannot override |
| R9 | Simulated commands only | No command reaches the operating system (tested) |
| R10 | Grounded answers | Numbers, server IDs and cited passages must appear in tool output |
| R11 | Observability | LangSmith traces (toggle) and local JSONL logs with a request or incident ID; one NL2SQL trace can be screenshotted |
| R12 | Post-mortem report | A simulated outage: detection, SQL used, mitigation results |
| R13 | Workflow diagram | State transitions and agent hierarchy |
| R14 | Evaluation | Metrics and baselines of tech_spec section 11, test split reported once |
| R15 | Production-ready run | One command starts the API and dashboard; health and readiness, API auth and rate limit, structured logs, graceful shutdown, pinned dependencies, one check command, README |

## Approved extensions
| ID | Extension |
|---|---|
| E1 | Post-mortem generated from loop state and executed SQL (this is how R12 is produced) |
| E3 | Human approval for medium and high-risk remediation |
| E7 | Chat interface with a streaming endpoint; the model picks one of the four tools |

## Proposed extensions not approved (not built)
| ID | Extension | Note |
|---|---|---|
| E2 | Alerts to Slack, email or WhatsApp | Not selected |
| E4 | Capacity and trend charts | NL2SQL can still answer trend questions as tables |
| E5 | Runbook add/update with re-embedding of changed files | Not selected |
| E6 | Multi-server and multi-service support as a feature | The scenario database has several servers and services, and no code assumes two |

## Non-functional
- Seed 42, temperature 0, every model call cached.
- Free-tier friendly: per-model rate limit, daily cap, graceful behaviour when exhausted.
- Tests never call a real model.
- Secrets only from the environment; never printed, logged or committed.
- `system_telemetry.db` is never modified.

## Out of scope
Real command execution, real infrastructure access, medical or patient-health use cases,
voice output. (Container images were out of scope on 2026-12-01; the author reversed that on
2026-12-02, so a Docker Compose setup is now planned. See tech_spec section 13.)
