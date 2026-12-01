---
id: auth-error-spike
title: Authentication errors with valid credentials
category: auth_error_spike
commands: [clear_cache, restart_service]
signals:
  - {log: "token|login|jwt|signature|unauthorized|authentication|401|signing key"}
---

## Symptoms
Users who are signed in with valid sessions get refused. Logs from the authentication service show failures to verify
tokens, missing or unknown signing keys, signature errors, or rising counts of unauthorised
responses. Error counts rise sharply while CPU and memory stay normal.

## Likely causes
The service holds an outdated copy of the signing keys after a key rotation. A key or session cache
is stale. A configuration change was only applied to part of the fleet.

## Diagnosis
Check whether the failures began at the time of a key rotation or a deployment. Compare the key
identifiers the service knows with the ones used by recent tokens.

## Remediation
Run clear_cache on the authentication service so it reloads the signing keys. If failures continue,
run restart_service for the authentication service. Restarting is medium risk and needs approval.

## Verification
Token verification succeeds again and the error rate returns to its normal level within minutes.

## Escalation
If failures persist after a restart, the new signing key was not published. Hand over to the
security team.
