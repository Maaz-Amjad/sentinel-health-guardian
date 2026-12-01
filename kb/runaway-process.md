---
id: runaway-process
title: Runaway process consuming CPU
category: runaway_process
commands: [kill_process]
signals:
  - {metric: cpu_usage_percent, op: ">=", value: 75}
  - {log: '\b(?:cpu|busy|queue|queueing|starved|stuck|loop|spinning)\b'}
---

## Symptoms
One process uses far more CPU than its peers and does not respond normally. Logs mention a worker
that has been busy for a long time, requests queueing because workers are starved, or a process that
ignores signals. CPU use of the host is high and request latency rises.

## Likely causes
A request triggered an endless loop or a pathological query. A worker spins without making progress.
Runaway regular-expression matching on unexpected input.

## Diagnosis
Identify the process with the highest CPU time and compare it with its peers on the same host. Check
whether it still serves requests. A single outlier means a stuck worker, not a general overload.

## Remediation
Run kill_process on the offending process so the supervisor starts a fresh worker. Killing a process
is high risk. It needs approval, and it is blocked when the host or any database server is already
at critical load. In that case do not retry: escalate to a human.

## Verification
CPU use falls back to the normal range and the request queue drains.

## Escalation
If the load is critical, or a new worker misbehaves in the same way, hand over to the owning team
with the process name and the request that triggered it.
