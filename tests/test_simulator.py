"""The simulator and monitor together: fixes that work, fixes that do not, and what the monitor sees."""

import ast
from pathlib import Path

import pytest

from mcp_server.server import system_logs
from src import ROOT, simulator
from src.data import content_hash, load_scenarios
from src.monitor import detect

SCENARIOS = load_scenarios()


def telemetry(w) -> dict:
    return system_logs(w.config, w.root, None, None, 60, 200)


def anomalies(w) -> set[tuple[str, str]]:
    return {(a["server_id"], a["kind"]) for a in detect(telemetry(w), w.config)["anomalies"]}


def run(w, command: str, server: str) -> str:
    return simulator.apply(command, server, w.runtime)


def test_the_healthy_fleet_has_no_anomalies(world) -> None:
    assert detect(telemetry(world(None)), world(None).config)["anomalies"] == []


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_the_monitor_finds_each_scenarios_server_first(world, scenario_id: str) -> None:
    scenario = SCENARIOS[scenario_id]
    w = world(scenario_id)
    result = detect(telemetry(w), w.config)
    assert result["primary"] == scenario.server_id
    assert (scenario.server_id, "error_rate") in anomalies(w)
    if scenario.database_load:
        assert ("SRV-002", "cpu") in anomalies(w) and ("SRV-002", "memory") in anomalies(w)


@pytest.mark.parametrize("scenario_id", sorted(i for i, s in SCENARIOS.items() if s.fix_commands))
def test_the_right_fixes_clear_the_fault_and_only_the_last_one_does(world, scenario_id: str) -> None:
    scenario = SCENARIOS[scenario_id]
    w = world(scenario_id)
    for position, command in enumerate(scenario.fix_commands, 1):
        output = run(w, command, scenario.server_id)
        assert output.startswith("[simulated]") and command in output
        left = {a for a in anomalies(w) if a[0] == scenario.server_id}
        if position < len(scenario.fix_commands):
            assert (scenario.server_id, "error_rate") in left, "a partial fix must not look fixed"
        else:
            assert left == set(), f"{scenario_id} should be clear after {scenario.fix_commands}"


@pytest.mark.parametrize("scenario_id", ["D01", "D05", "T09"])
def test_wrong_commands_and_wrong_servers_change_nothing(world, scenario_id: str) -> None:
    scenario = SCENARIOS[scenario_id]
    w = world(scenario_id)
    other = "SRV-005" if scenario.server_id != "SRV-005" else "SRV-001"
    for command, server in (("check_service_status", scenario.server_id), ("scale_out", scenario.server_id),
                            (scenario.fix_commands[0], other)):
        run(w, command, server)
    assert (scenario.server_id, "error_rate") in anomalies(w)      # time moved on; the fault is still there


def test_a_scenario_with_no_runbook_is_never_healed(world) -> None:
    w = world("D08")
    for command in ("clear_cache", "rotate_logs", "restart_service", "flush_connection_pool", "scale_out",
                    "kill_process", "check_service_status"):
        run(w, command, "SRV-001")
    assert ("SRV-001", "error_rate") in anomalies(w)


def test_repeating_a_command_does_not_count_twice(world) -> None:
    w = world("D03")                                    # needs clear_cache and restart_service
    for _ in range(3):
        run(w, "clear_cache", "SRV-004")
    assert ("SRV-004", "error_rate") in anomalies(w)
    run(w, "restart_service", "SRV-004")
    assert not {a for a in anomalies(w) if a[0] == "SRV-004"}


def test_time_moves_forward_half_an_hour_per_command(world) -> None:
    w = world("D01")
    before = telemetry(w)["reference_time"]
    run(w, "check_service_status", "SRV-003")
    after = telemetry(w)["reference_time"]
    assert after > before
    run(w, "check_service_status", "SRV-003")
    assert telemetry(w)["reference_time"] > after


def test_the_secondary_database_load_persists(world) -> None:
    scenario = SCENARIOS["T14"]
    w = world("T14")
    for command in scenario.fix_commands:
        run(w, command, scenario.server_id)
    left = anomalies(w)
    assert (scenario.server_id, "error_rate") not in left
    assert ("SRV-002", "cpu") in left                   # a fix elsewhere does not cool the database


def test_it_is_deterministic(world, tmp_path: Path) -> None:
    hashes = []
    for _ in range(2):
        w = world("D04")
        run(w, "flush_connection_pool", "SRV-002")
        run(w, "scale_out", "SRV-002")
        hashes.append(content_hash(w.runtime))
    assert hashes[0] == hashes[1]


def test_a_rebuilt_runtime_starts_without_old_progress(world) -> None:
    w = world("D01")
    run(w, "rotate_logs", "SRV-003")
    assert not any(a[0] == "SRV-003" for a in anomalies(w))
    w = world("D01")                                    # the same scenario, built again
    assert ("SRV-003", "error_rate") in anomalies(w)
    run(w, "rotate_logs", "SRV-003")
    assert not any(a[0] == "SRV-003" for a in anomalies(w))


def test_the_data_pack_is_never_changed(tmp_path: Path) -> None:
    pack = ROOT / "system_telemetry.db"
    if not pack.exists():
        pytest.skip("data pack not present")
    before = pack.read_bytes()
    out = simulator.apply("restart_service", "SRV-002", tmp_path / "runtime.db")
    assert out.startswith("[simulated]") and pack.read_bytes() == before
    assert not (tmp_path / "runtime.db").exists()       # nothing to change, so nothing is written


def test_the_simulator_cannot_run_real_commands() -> None:
    tree = ast.parse((ROOT / "src" / "simulator.py").read_text(encoding="utf-8"))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"os", "subprocess", "shutil", "multiprocessing", "ctypes", "socket",
                           "importlib", "runpy", "pty", "asyncio", "threading"}
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not calls & {"exec", "eval", "compile", "__import__", "open"}
