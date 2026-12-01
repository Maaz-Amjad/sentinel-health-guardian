---
id: cache-stampede
title: Cache stampede after key expiry
category: cache_stampede
commands: [clear_cache, scale_out]
signals:
  - {metric: cpu_usage_percent, op: ">=", value: 80}
  - {log: "cache|miss|expir|lock|hot key|hit ratio"}
---

## Symptoms
Many requests ask for the same expired entry at once and all try to rebuild it. Logs mention a flood
of cache misses, lock waits that time out while refilling an entry, cache efficiency that dropped sharply, or a
the data store behind the cache overloaded by rebuilds of popular entries. CPU on the cache host is high.

## Likely causes
A large set of keys was given the same lifetime and expired together. A cache restart emptied the
cache while traffic stayed high. A lock used for refilling is held too long.

## Diagnosis
Check the hit ratio over time: a sudden drop to near zero points to mass expiry. Look for refill
locks that are held by a single slow worker.

## Remediation
Run clear_cache to remove the stale refill locks and half-built entries so requests can rebuild them
normally. If load stays high while the cache warms up, run scale_out to add capacity until the hit
ratio recovers. Scaling out is medium risk and needs approval.

## Verification
The hit ratio recovers, lock timeouts stop and CPU falls below the critical threshold.

## Escalation
If the stampede repeats at each expiry, key lifetimes need jitter. Hand over to the owning team.
