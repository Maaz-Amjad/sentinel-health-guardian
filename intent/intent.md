# Intent

## Problem
An administrator of a cloud platform needs to notice when a server is unhealthy,
understand why, fix it without making things worse, and ask questions about the
telemetry without writing SQL.

## What Sentinel is
A multi-agent system with four roles (Monitor, Diagnostician, Remediation, Data
Intelligence) that runs a self-healing loop (monitor, diagnose, remediate, verify),
answers natural-language questions through NL2SQL, and reaches data and commands only
through one MCP gateway.

## Who it is for
- A system administrator investigating or approving a fix.
- Reviewers of the atomcamp Agentic AI project, who need to run it and read how it behaves.

## What matters most
1. Safety is enforced by code. A language model proposes; Python decides.
2. Honesty about data. Missing data is reported as missing.
3. Reproducibility: seed 42, temperature 0, cached model calls, deterministic scenarios.
4. Works within a free model tier and still behaves sensibly when quota runs out.

## Success
The three deliverables of the brief (repository, post-mortem report, workflow diagram),
an evaluation reported on a held-out test split, and a system that starts with one
command from its virtual environment.

## Not goals
Controlling real infrastructure, any medical or patient-health use, and claims of
real-world diagnosis accuracy from synthetic data.
