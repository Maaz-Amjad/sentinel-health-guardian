"""Crashes, damaged checkpoints, recorded queries and tokens: what the loop leaves behind."""

import json
import re
import sqlite3
from contextlib import closing

import pytest

from src.checkpoint import CheckpointError, TextFileCheckpointSaver
from src.gateway import Gateway
from tests.support import AutoApprover, Manual
from tests.test_graph import approval_secret, categories, real_kb, rig  # noqa: F401 (fixtures)

pytestmark = pytest.mark.anyio

TOKEN_SHAPE = re.compile(r"\b\d{9,}\.[0-9a-f]{16}\.[0-9a-f]{64}\b")


class Crash(Exception):
    """The process dies right after a command ran, before its result is checkpointed."""


def crash_after_execute(gateway: Gateway):
    class Wrapped:
        async def call(self, tool, arguments=None):
            result = await gateway.call(tool, arguments)
            if tool == "execute_system_command" and result.get("status") == "executed":
                raise Crash()
            return result

    return Wrapped()


def flatten(error: BaseException) -> list[BaseException]:
    """An exception and, if it is a group (the gateway's task group wraps them), everything inside."""
    inner = getattr(error, "exceptions", None)
    return [error] if inner is None else [e for item in inner for e in flatten(item)]


def metric_rows(w) -> int:
    with closing(sqlite3.connect(w.runtime)) as con:
        return con.execute("SELECT count(*) FROM metrics").fetchone()[0]


async def test_every_query_the_loop_used_is_recorded(rig) -> None:
    state, _ = await rig("D01").run()
    steps = [q["step"] for q in state["queries"]]
    assert list(dict.fromkeys(steps)) == ["monitor", "investigate", "diagnose", "verify"]    # in order
    assert steps.count("monitor") >= 1 and steps[-1] == "verify"
    assert all(q["sql"].lstrip().upper().startswith(("SELECT", "WITH")) for q in state["queries"])
    assert any("FROM logs" in q["sql"] and q["step"] == "investigate" for q in state["queries"])


async def test_no_approval_token_is_ever_stored(rig, tmp_path) -> None:
    """After a whole approved incident, neither the checkpoint nor the state holds a token."""
    state, _ = await rig("D06", approvals=AutoApprover()).run()
    assert state["status"] == "resolved"                    # an approval really was used
    text = "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "checkpoints").glob("*.txt"))
    assert text and "approval_token" not in text and not TOKEN_SHAPE.search(text)
    assert not TOKEN_SHAPE.search(json.dumps(state, default=str))


@pytest.mark.parametrize("scenario_id", ["D01", "D06"])      # low risk, and high risk with approval
async def test_a_command_is_not_run_twice_when_the_incident_resumes_after_a_crash(rig, scenario_id) -> None:
    r = rig(scenario_id, approvals=AutoApprover())
    before = metric_rows(r.w)
    with pytest.raises(BaseException) as crashed:
        await r.run(wrap=crash_after_execute)
    assert any(isinstance(e, Crash) for e in flatten(crashed.value))
    assert metric_rows(r.w) == before + 36                   # the command ran once
    state, _ = await r.run()                                 # resume from the checkpoint
    assert state["status"] == "resolved"
    assert metric_rows(r.w) == before + 36                   # and was not run again


async def test_a_damaged_checkpoint_stops_the_incident_instead_of_restarting_it(rig, tmp_path) -> None:
    r = rig("D06", approvals=Manual())
    await r.run()
    path = TextFileCheckpointSaver(tmp_path / "checkpoints")._path("INC-1")
    path.write_text(path.read_text(encoding="utf-8")[:200], encoding="utf-8")
    before = metric_rows(r.w)
    with pytest.raises(BaseException) as stopped:
        await r.run()
    assert any(isinstance(e, CheckpointError) for e in flatten(stopped.value))
    assert metric_rows(r.w) == before and len(r.client.transport.requests) <= 8
