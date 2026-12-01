"""Detection rules and the summary, with a fake model."""

import json
from pathlib import Path

import pytest

from mcp_server.server import system_logs
from src import ROOT, load_config
from src.llm import FakeTransport, LLMClient
from src.monitor import detect, error_series, robust_z, summarise, template_summary

CONFIG = load_config()


def row(sid: str = "SRV-001", cpu: float = 40, mem: float = 50, disk: float | None = 50) -> dict:
    return {"server_id": sid, "hostname": f"host-{sid[-1]}", "cpu_usage_percent": cpu,
            "memory_usage_percent": mem, "disk_usage_percent": disk}


def telemetry(servers: list[dict], windows: dict[str, list[int]]) -> dict:
    """`windows`: errors per window, newest first, per server."""
    return {"all_servers": servers, "reference_time": "2026-06-30 06:00:00",
            "history_by_server": {s: len(w) for s, w in windows.items()},
            "error_windows": [{"server_id": s, "windows_ago": i, "errors": e, "total": e + 3}
                              for s, w in windows.items() for i, e in enumerate(w) if e]}


def found(t: dict) -> set[tuple[str, str]]:
    return {(a["server_id"], a["kind"]) for a in detect(t, CONFIG)["anomalies"]}


@pytest.mark.parametrize("cpu, mem, disk, expected", [
    (84.9, 89.9, 89.9, set()),
    (85, 50, 50, {"cpu"}), (50, 90, 50, {"memory"}), (50, 50, 90, {"disk"}),
    (99, 99, 99, {"cpu", "memory", "disk"}), (50, 50, None, set()),
])
def test_metric_thresholds(cpu, mem, disk, expected) -> None:
    t = telemetry([row(cpu=cpu, mem=mem, disk=disk)], {"SRV-001": [0] * 20})
    assert {k for _, k in found(t)} == expected


def test_error_rate_needs_enough_errors_and_a_jump() -> None:
    quiet = [0] * 30
    assert found(telemetry([row()], {"SRV-001": [4, *quiet]})) == set()               # below the minimum
    assert found(telemetry([row()], {"SRV-001": [5, *quiet]})) == {("SRV-001", "error_rate")}
    noisy = [20, 15, 25, 18, 22, 17, 19, 21, 16, 24] * 3                             # always about 20
    assert found(telemetry([row()], {"SRV-001": [24, *noisy]})) == set()               # normal for it
    assert found(telemetry([row()], {"SRV-001": [60, *noisy]})) == {("SRV-001", "error_rate")}


def test_earlier_faulty_windows_do_not_hide_a_fault() -> None:
    history = [12, 12, 12, 12, 12, 12, 12, 12, *([0] * 40)]     # eight windows of the same fault so far
    assert found(telemetry([row()], {"SRV-001": history})) == {("SRV-001", "error_rate")}


def test_too_little_history_is_said_not_guessed() -> None:
    t = telemetry([row()], {"SRV-001": [30, 0, 0]})
    result = detect(t, CONFIG)
    assert result["anomalies"] == [] and "not enough log history" in result["notes"][0]


def test_a_server_without_logs_gets_no_error_judgement() -> None:
    t = telemetry([row("SRV-002", cpu=90)], {"SRV-002": []})
    result = detect(t, CONFIG)
    assert {a["kind"] for a in result["anomalies"]} == {"cpu"} and result["primary"] == "SRV-002"


def test_error_series_fills_zero_windows_only_inside_the_history() -> None:
    t = telemetry([row()], {"SRV-001": [3, 0, 0, 7]})
    assert error_series(t, "SRV-001") == [3, 0, 0, 7] and error_series(t, "SRV-009") == []


def test_robust_z_basics() -> None:
    z, typical = robust_z(12, [0] * 10)
    assert z == 12 and typical == 0                       # the scale is floored at one error
    assert robust_z(20, [20] * 5)[0] == 0


def test_primary_prefers_error_rate_then_the_biggest_overshoot() -> None:
    servers = [row("SRV-001", cpu=95), row("SRV-002", cpu=99), row("SRV-003")]
    windows = {"SRV-001": [0] * 20, "SRV-002": [0] * 20, "SRV-003": [30, *([0] * 20)]}
    assert detect(telemetry(servers, windows), CONFIG)["primary"] == "SRV-003"
    del windows["SRV-003"]
    assert detect(telemetry(servers, windows), CONFIG)["primary"] == "SRV-002"
    assert detect(telemetry([row()], {"SRV-001": [0] * 20}), CONFIG)["primary"] is None


@pytest.mark.skipif(not (ROOT / "system_telemetry.db").exists(), reason="data pack not present")
def test_the_data_pack_flags_db_prod_1() -> None:
    config = load_config()
    config["data"]["source"] = "provided"
    result = detect(system_logs(config, ROOT, None, None, 60, 200), config)
    kinds = {(a["server_id"], a["kind"]) for a in result["anomalies"]}
    assert {("SRV-002", "cpu"), ("SRV-002", "memory")} <= kinds
    assert ("SRV-002", "error_rate") not in kinds                  # it has no logs at all
    assert any("db-prod-1" in n for n in result["notes"])           # and the monitor says so


SUMMARY_INPUT = detect(telemetry([row("SRV-002", cpu=88.5, mem=92.3)], {"SRV-002": []}), CONFIG)


def summarise_with(tmp_path: Path, outcome) -> tuple[dict, LLMClient]:
    config = load_config()
    config["llm"]["max_backoff_retries"] = 0
    client = LLMClient(config, root=tmp_path, transport=FakeTransport([outcome]))
    return summarise(SUMMARY_INPUT, client), client


def test_a_grounded_summary_is_used(tmp_path: Path) -> None:
    text = "SRV-002 (host-2) has cpu at 88.5 and memory at 92.3, both past their thresholds."
    out, client = summarise_with(tmp_path, json.dumps({"summary": text}))
    assert out == {"summary": text, "source": "model", "llm_calls": 1}
    assert "88.5" in client.transport.requests[0].prompt


@pytest.mark.parametrize("outcome", [
    json.dumps({"summary": "SRV-002 is at 99 percent CPU."}),                 # invented number
    json.dumps({"summary": "SRV-007 (host-7) cpu at 88.5."}),                 # invented server
    json.dumps({"summary": "The database is under load."}),                   # omits the server
    json.dumps({"summary": ""}), "not json", ValueError("down"),
])
def test_anything_else_falls_back_to_the_template(tmp_path: Path, outcome) -> None:
    out, client = summarise_with(tmp_path, outcome)
    assert out["summary"] == template_summary(SUMMARY_INPUT) and out["source"] == "template"
    assert len(client.transport.requests) == 1


def test_nothing_detected_costs_no_call(tmp_path: Path) -> None:
    config = load_config()
    client = LLMClient(config, root=tmp_path, transport=FakeTransport([]))
    out = summarise(detect(telemetry([row()], {"SRV-001": [0] * 20}), CONFIG), client)
    assert out == {"summary": "No anomalies detected.", "source": "template", "llm_calls": 0}
