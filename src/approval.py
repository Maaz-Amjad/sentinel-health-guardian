"""Approval tokens for medium and high-risk commands.

A token says: a human approved this command, on this server, for this incident, until this time.
It is a keyed hash (HMAC) made with SENTINEL_APPROVAL_SECRET. The model never sees the secret and
a token in model output is never trusted on its own. This module has no data access: the server
keeps the list of used tokens (src.policy).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time

MIN_SECRET_LENGTH = 16
SECRET_ENV = "SENTINEL_APPROVAL_SECRET"


class ApprovalError(ValueError):
    """A token cannot be issued."""


def configured_secret() -> str | None:
    """The secret from the environment, or None if it is missing or too short."""
    value = os.environ.get(SECRET_ENV, "")
    return value if len(value) >= MIN_SECRET_LENGTH else None


def _sign(secret: str, incident: str, command: str, server: str, expires: int, nonce: str) -> str:
    message = "|".join((incident, command, server, str(expires), nonce)).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def issue(incident: str, command: str, server: str, ttl_seconds: int, secret: str | None = None,
          now: float | None = None) -> str:
    """A token valid for exactly this incident, command and server."""
    secret = secret if secret is not None else configured_secret()
    if not secret or len(secret) < MIN_SECRET_LENGTH:
        raise ApprovalError("no approval secret is configured, so no token can be issued")
    expires = int((time.time() if now is None else now) + ttl_seconds)
    nonce = secrets.token_hex(8)
    return f"{expires}.{nonce}.{_sign(secret, incident, command, server, expires, nonce)}"


def verify(token: str | None, incident: str, command: str, server: str, secret: str | None = None,
           now: float | None = None) -> str | None:
    """The token's nonce if it is genuine, unexpired and for exactly this action; else None."""
    secret = secret if secret is not None else configured_secret()
    if not token or not secret or len(secret) < MIN_SECRET_LENGTH:
        return None
    parts = token.split(".")
    if len(parts) != 3 or not parts[0].isdigit():
        return None
    expires, nonce, signature = int(parts[0]), parts[1], parts[2]
    if (time.time() if now is None else now) > expires:
        return None
    expected = _sign(secret, incident, command, server, expires, nonce)
    return nonce if hmac.compare_digest(expected, signature) else None
