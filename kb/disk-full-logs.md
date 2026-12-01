---
id: disk-full-logs
title: Disk full because log files were not rotated
category: disk_full_logs
commands: [rotate_logs]
signals:
  - {metric: disk_usage_percent, op: ">=", value: 90}
  - {log: "space|disk|volume"}
---

## Symptoms
Writes fail because the volume is full. Logs report that there is no space left on the device, that
a write failed with an out-of-space code, or that the log writer cannot continue. Disk usage of the
host is above ninety percent. Services that write to disk begin to fail or hang.

## Likely causes
Log files were never rotated or compressed and grew until no free space remained. A burst of debug
logging after a configuration change can fill a disk within hours.

## Diagnosis
Find the largest directories under the log path. Check the age of the oldest rotated file. Check
whether log rotation ran at its last scheduled time.

## Remediation
Run rotate_logs on the affected server. It compresses and removes old log files and frees space
without interrupting services. It is low risk and needs no approval.

## Verification
Disk usage falls below the critical threshold and write errors stop.

## Escalation
If usage returns to the same level within a day, rotation is misconfigured or a service is logging
too much. Hand over to the owning team with the name of the largest log file.
