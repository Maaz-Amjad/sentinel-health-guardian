"""Tracing is off by default, redacts secrets, and never breaks the code it wraps."""

import os
from pathlib import Path

import pytest

from src import load_config, tracing
from src.tracing import redact, setup, span, traced

KEY = "lsv2_sk_" + "a1" * 16
TOKEN = "1700000000." + "ab" * 8 + "." + "cd" * 32


NAMES = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT")


@pytest.fixture(autouse=True)
def clean_env() -> None:
    """setup() writes environment variables: start clean and put everything back afterwards, so
    tracing can never stay switched on for the rest of the test session."""
    saved = {name: os.environ.pop(name, None) for name in NAMES}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def test_off_by_default_and_sends_nothing() -> None:
    assert load_config()["observability"]["langsmith"] is False
    assert setup() is False and os.environ["LANGSMITH_TRACING"] == "false" and not tracing.enabled()


def test_on_needs_the_switch_and_a_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config()
    config["observability"]["langsmith"] = True
    env_file = tmp_path / "env"                      # an empty file: no key anywhere
    env_file.write_text("", encoding="utf-8")
    assert setup(config, env_file) is False and not tracing.enabled()
    env_file.write_text(f"LANGSMITH_API_KEY={KEY}\n", encoding="utf-8")
    assert setup(config, env_file) is True and tracing.enabled()
    assert os.environ["LANGSMITH_PROJECT"] == "sentinel-health-guardian"      # the default
    monkeypatch.setenv("LANGSMITH_PROJECT", "mine")
    assert setup(config, env_file) is True and os.environ["LANGSMITH_PROJECT"] == "mine"


def test_the_project_name_comes_from_the_environment_when_set(tmp_path: Path) -> None:
    config = load_config()
    config["observability"]["langsmith"] = True
    env_file = tmp_path / "env"
    env_file.write_text(f"LANGSMITH_API_KEY={KEY}\nLANGSMITH_PROJECT=sentinel-health-guardian\n", encoding="utf-8")
    setup(config, env_file)
    assert os.environ["LANGSMITH_PROJECT"] == "sentinel-health-guardian"


def test_redaction() -> None:
    out = redact({"approval_token": "abc", "note": f"key {KEY} and {TOKEN}", "nested": {"api_key": "x", "ok": 1},
                  "rows": [[i] for i in range(100)], "long": "z" * 50_000})
    text = str(out)
    assert KEY not in text and TOKEN not in text and out["approval_token"] == "[redacted]"
    assert out["nested"] == {"api_key": "[redacted]", "ok": 1}
    assert len(out["rows"]) == 40 and len(out["long"]) == tracing.MAX_TEXT


def test_redaction_covers_the_approver_key_header_name() -> None:
    out = redact({"X-Approver-Key": "approver-key-" + "c" * 10, "x_approver_key": "another-value-123",
                  "headers": {"approver": "v" * 20}})
    assert "ccccc" not in str(out) and "another-value" not in str(out) and "vvvvv" not in str(out)


def test_wrapping_does_not_change_behaviour() -> None:
    @traced("demo", "chain", inputs=lambda **kw: {"x": kw.get("x")})
    def double(x: int, flag: bool = False) -> int:
        if flag:
            raise ValueError("boom")
        return x * 2

    assert double(4) == 8
    with pytest.raises(ValueError, match="boom"):
        double(1, flag=True)
    with span("block", inputs={"a": 1}) as run:
        assert run is None                              # tracing is off
