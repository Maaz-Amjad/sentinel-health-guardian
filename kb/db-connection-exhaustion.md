---
id: db-connection-exhaustion
title: Database connection exhaustion
category: db_connection_exhaustion
commands: [flush_connection_pool, restart_service]
signals:
  - {metric: cpu_usage_percent, op: ">=", value: 80}
  - {log: "connection|too many clients|pool"}
---

## Symptoms
Applications cannot obtain a database connection. Logs on the database host or its clients mention
that no connection slots are left, that the pool is exhausted, that clients time out waiting for a
connection, or that the server refuses new clients. CPU on the database host climbs because many
sessions are open and retrying. Query latency rises for every service that uses the database.

## Likely causes
A service leaks connections and never returns them to the pool. A traffic spike opens more sessions
than the configured maximum. Long-running transactions hold connections. A restart of an
application tier opened a burst of new connections at once.

## Diagnosis
Compare the number of open sessions with the configured maximum. Look for idle-in-transaction
sessions that are very old. Check which application host owns most of the connections. If errors
began right after a deployment, suspect a connection leak in that release.

## Remediation
First run flush_connection_pool on the database server to drop idle and stuck sessions and let the
applications reconnect. If errors continue after the flush, run restart_service for the database
service during a quiet moment. Restarting is medium risk and needs approval.

## Verification
Error logs about connections stop within a few minutes. CPU on the database host falls below the
critical threshold. New sessions are accepted.

## Escalation
If the pool fills again within ten minutes, a client is leaking connections. Hand over to the owning
team with the host that holds most sessions.
