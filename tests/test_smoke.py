"""Smoke checks: config loads and the provided data pack is untouched."""

import hashlib
import sqlite3

import pytest

from src import ROOT, load_config

DB_SHA256_PREFIX = "1221fd7809383d7f"
DB_PATH = ROOT / "system_telemetry.db"


def test_config_seed() -> None:
    assert load_config()["seed"] == 42


def test_llm_is_deterministic_and_every_model_has_limits() -> None:
    llm = load_config()["llm"]
    assert llm["temperature"] == 0
    for model in llm["models"].values():
        limits = llm["limits"][model]
        assert 0 < limits["daily_cap"] <= limits["rpd"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="data pack not present")
def test_data_pack_unchanged_and_as_documented() -> None:
    assert hashlib.sha256(DB_PATH.read_bytes()).hexdigest().startswith(DB_SHA256_PREFIX)
    con = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        assert tables == {"servers", "logs"}
        assert con.execute("select count(*) from servers").fetchone()[0] == 2
        assert con.execute("select count(*) from logs").fetchone()[0] == 5000
    finally:
        con.close()
