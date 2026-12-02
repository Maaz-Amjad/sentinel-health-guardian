"""API keys and rate limiting. No data access.

Client keys come from SENTINEL_API_KEYS (comma separated), the approver key from
SENTINEL_APPROVER_KEY. A missing or short client key stops the API from starting; a missing
approver key switches approvals off. Keys are compared in constant time and never logged: a key is
known inside the process only by a short hash.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass

MIN_KEY_LENGTH = 16


class ConfigError(RuntimeError):
    """The API is not safely configured; it must not start."""


def key_id(key: str) -> str:
    """A short, non-reversible label for a key, for rate limiting and logs."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _matches(presented: str | None, keys: tuple[str, ...]) -> bool:
    """True if presented equals one of the keys. Always compares against every key."""
    found = False
    candidate = (presented or "").encode("utf-8")
    for key in keys:
        found |= hmac.compare_digest(candidate, key.encode("utf-8"))
    return found and bool(presented)


@dataclass(frozen=True)
class Auth:
    api_keys: tuple[str, ...]
    approver_key: str | None

    def check_api(self, presented: str | None) -> str | None:
        """The key's id if it is a valid client key, else None."""
        return key_id(presented) if presented and _matches(presented, self.api_keys) else None

    def check_approver(self, presented: str | None) -> str | None:
        if self.approver_key is None or not presented:
            return None
        return key_id(presented) if _matches(presented, (self.approver_key,)) else None


def load_auth(env: Mapping[str, str] | None = None) -> Auth:
    env = os.environ if env is None else env
    keys = tuple(k.strip() for k in env.get("SENTINEL_API_KEYS", "").split(",") if k.strip())
    if not keys:
        raise ConfigError("SENTINEL_API_KEYS is not set: the API will not start without client keys")
    if any(len(k) < MIN_KEY_LENGTH for k in keys):
        raise ConfigError(f"every API key must have at least {MIN_KEY_LENGTH} characters")
    approver = env.get("SENTINEL_APPROVER_KEY", "").strip() or None
    if approver is not None and len(approver) < MIN_KEY_LENGTH:
        raise ConfigError(f"the approver key must have at least {MIN_KEY_LENGTH} characters")
    if approver is not None and approver in keys:
        raise ConfigError("the approver key must differ from the client keys")
    return Auth(keys, approver)


class RateLimiter:
    """At most `limit` requests per key in any `window` seconds."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window, self.clock = limit, window, clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def hit(self, identity: str) -> float:
        """0 if the request is allowed, otherwise the seconds to wait."""
        now = self.clock()
        queue = self.hits[identity]
        while queue and now - queue[0] >= self.window:
            queue.popleft()
        if len(queue) >= self.limit:
            return max(0.1, self.window - (now - queue[0]))
        queue.append(now)
        return 0.0
