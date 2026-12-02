"""Demo harness: set up a simulated outage. Server side, kept apart from the agents.

This is not something an agent can do. It is for a human running a demo, it needs the approver
key, it is off unless api.enable_admin is true, and by default it offers only the dev scenarios
(the test scenarios are reserved for the final evaluation).
"""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request

from app.api import approver_key, expire_stale, state_of
from src import ROOT
from src.data import build_baseline, build_runtime, load_scenarios
from src.observability import log_event

router = APIRouter(prefix="/admin")


def _allowed(request: Request) -> dict:
    state = state_of(request)
    api = state.config["api"]
    if not api.get("enable_admin"):
        raise HTTPException(404, "not found")
    return {i: s for i, s in load_scenarios().items()
            if s.split == "dev" or api.get("admin_allow_test_split", False)}


@router.get("/scenarios")
async def list_scenarios(request: Request, _: str = Depends(approver_key)) -> list[dict]:
    """Scenario ids with a plain label. The expected outcome and the fix are not shown."""
    return [{"scenario_id": s.scenario_id, "server_id": s.server_id,
             "label": f"{s.category.replace('_', ' ')} on {s.server_id}"}
            for s in _allowed(request).values()]


@router.post("/scenarios/{scenario_id}")
async def start_scenario(scenario_id: str, request: Request, approver: str = Depends(approver_key)) -> dict:
    """Build the runtime database for the scenario. Not while an incident is in progress."""
    scenarios = _allowed(request)
    if scenario_id not in scenarios:
        raise HTTPException(404, "unknown scenario")
    state = state_of(request)
    await expire_stale(state)
    if state.busy():
        raise HTTPException(409, "an incident is in progress")
    config = state.config
    root = getattr(request.app.state, "root", ROOT)

    def prepare() -> None:
        baseline = root / config["data"]["scenario_db"]
        if not baseline.exists():
            build_baseline(baseline, config["seed"])
        build_runtime(scenario_id, baseline, root / config["data"]["runtime_db"], config["seed"])

    await anyio.to_thread.run_sync(prepare)
    log_event("scenario_prepared", scenario=scenario_id, approver=approver)
    return {"scenario_id": scenario_id, "server_id": scenarios[scenario_id].server_id}
