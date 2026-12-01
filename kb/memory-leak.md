---
id: memory-leak
title: Memory leak in a service
category: memory_leak
commands: [clear_cache, restart_service]
signals:
  - {metric: memory_usage_percent, op: ">=", value: 88}
  - {log: "memory|heap|garbage|oom|allocate"}
---

## Symptoms
Memory use of a host rises steadily and does not come back down. Logs mention out-of-memory errors,
a heap that keeps growing, garbage collection that frees almost nothing, or failed memory
allocations. Response time degrades and the service may be killed and restarted by the platform.

## Likely causes
A long-running process keeps references it should release, for example an unbounded in-memory cache,
a growing queue or unclosed resources. The problem often appears after a release and grows with
uptime.

## Diagnosis
Check whether memory grows with uptime rather than with traffic. Check the size of in-process caches.
Compare memory after a restart: a leak climbs again at the same slope.

## Remediation
If the service holds a large cache, run clear_cache first to release memory without interrupting
requests. If memory stays high, run restart_service for the affected service, which frees the leaked
memory. Restarting is medium risk and needs approval. Do not reboot the host.

## Verification
Memory use drops well below the critical threshold and out-of-memory errors stop.

## Escalation
If memory climbs again within hours, the leak is in the code. Open a ticket for the owning team with
the memory graph and the release number, and schedule periodic restarts as a stopgap.
