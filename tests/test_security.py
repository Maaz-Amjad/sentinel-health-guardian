"""Keys and rate limits: refuse to start unsafe, compare safely, limit per key."""

import pytest

from app.security import MIN_KEY_LENGTH, ConfigError, RateLimiter, key_id, load_auth

GOOD = "k" * 20


def test_it_will_not_start_without_client_keys() -> None:
    for env in ({}, {"SENTINEL_API_KEYS": ""}, {"SENTINEL_API_KEYS": " , ,"}):
        with pytest.raises(ConfigError, match="SENTINEL_API_KEYS"):
            load_auth(env)


@pytest.mark.parametrize("env", [
    {"SENTINEL_API_KEYS": "short"},
    {"SENTINEL_API_KEYS": f"{GOOD},short"},
    {"SENTINEL_API_KEYS": GOOD, "SENTINEL_APPROVER_KEY": "x" * (MIN_KEY_LENGTH - 1)},
    {"SENTINEL_API_KEYS": GOOD, "SENTINEL_APPROVER_KEY": GOOD},
])
def test_weak_or_reused_keys_are_refused(env: dict) -> None:
    with pytest.raises(ConfigError):
        load_auth(env)


def test_checking_keys() -> None:
    auth = load_auth({"SENTINEL_API_KEYS": f"{GOOD}, {'j' * 20}", "SENTINEL_APPROVER_KEY": "a" * 20})
    assert auth.check_api(GOOD) == key_id(GOOD) and auth.check_api("j" * 20) == key_id("j" * 20)
    for wrong in (None, "", "k" * 19, GOOD + "x", GOOD.upper(), "a" * 20):
        assert auth.check_api(wrong) is None
    assert auth.check_approver("a" * 20) == key_id("a" * 20)
    assert auth.check_approver(GOOD) is None and auth.check_approver(None) is None


def test_without_an_approver_key_approvals_are_off() -> None:
    auth = load_auth({"SENTINEL_API_KEYS": GOOD})
    assert auth.approver_key is None and auth.check_approver("anything" * 5) is None and auth.check_approver("") is None


def test_the_key_id_does_not_reveal_the_key() -> None:
    label = key_id(GOOD)
    assert len(label) == 12 and GOOD not in label and key_id(GOOD) == label and key_id(GOOD + "x") != label


def test_rate_limit_is_per_key_and_recovers() -> None:
    now = [0.0]
    limiter = RateLimiter(3, window=60, clock=lambda: now[0])
    assert [limiter.hit("a") for _ in range(3)] == [0, 0, 0]
    wait = limiter.hit("a")
    assert 59 <= wait <= 60
    assert limiter.hit("b") == 0                    # another key is not affected
    now[0] = 30
    assert limiter.hit("a") > 0                     # still inside the window
    now[0] = 61
    assert limiter.hit("a") == 0                    # recovered
