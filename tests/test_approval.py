"""Tokens bind one action, expire, and never work without a proper secret."""

import pytest

from src import approval
from src.approval import ApprovalError, issue, verify

SECRET = "s" * 32
ACTION = ("INC-1", "restart_service", "SRV-003")


def test_a_token_works_for_exactly_its_action() -> None:
    token = issue(*ACTION, ttl_seconds=60, secret=SECRET, now=1000)
    assert verify(token, *ACTION, secret=SECRET, now=1030)
    for changed in (("INC-2", "restart_service", "SRV-003"), ("INC-1", "kill_process", "SRV-003"),
                    ("INC-1", "restart_service", "SRV-001")):
        assert verify(token, *changed, secret=SECRET, now=1030) is None


def test_expiry_and_tampering() -> None:
    token = issue(*ACTION, ttl_seconds=60, secret=SECRET, now=1000)
    assert verify(token, *ACTION, secret=SECRET, now=1061) is None
    expires, nonce, signature = token.split(".")
    for forged in (f"{int(expires) + 999}.{nonce}.{signature}", f"{expires}.other.{signature}",
                   f"{expires}.{nonce}.{'0' * 64}", f"{expires}.{nonce}", "garbage", "", "a.b.c"):
        assert verify(forged, *ACTION, secret=SECRET, now=1030) is None
    assert verify(token, *ACTION, secret="x" * 32, now=1030) is None       # another secret


@pytest.mark.parametrize("secret", [None, "", "short", "x" * 15])
def test_no_proper_secret_means_no_tokens(secret, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(approval.SECRET_ENV, raising=False)
    with pytest.raises(ApprovalError):
        issue(*ACTION, ttl_seconds=60, secret=secret)
    good = issue(*ACTION, ttl_seconds=60, secret=SECRET, now=1000)
    assert verify(good, *ACTION, secret=secret, now=1030) is None


def test_the_environment_secret_is_used_and_short_ones_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(approval.SECRET_ENV, SECRET)
    token = issue(*ACTION, ttl_seconds=60)
    assert verify(token, *ACTION)
    monkeypatch.setenv(approval.SECRET_ENV, "short")
    assert approval.configured_secret() is None and verify(token, *ACTION) is None


def test_two_tokens_for_one_action_differ() -> None:
    first, second = (issue(*ACTION, ttl_seconds=60, secret=SECRET, now=1000) for _ in range(2))
    assert first != second
