"""Export recorded incidents for the dashboard's replay tab (no server, no keys needed to watch them).

Runs dev scenarios through the real loop from the model cache only (SENTINEL_OFFLINE is forced, so no
live call is possible), and writes web/public/replays/<name>.json plus index.json.
Run: python -m scripts.export_replays [D01 D03 ...]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

os.environ["SENTINEL_OFFLINE"] = "1"
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from app.api import public                                   # noqa: E402
from src import ROOT, kb, load_config                         # noqa: E402
from src.data import load_scenarios                           # noqa: E402
from src.evaluate import run_incident_for, throwaway_secret   # noqa: E402
from src.llm import LLMClient                                 # noqa: E402

OUT = ROOT / "web" / "public" / "replays"
DEFAULTS = ["D01", "D03", "D06", "D07", "D08"]
NOTE = ("Recorded from a simulated outage on synthetic data, replayed from the model cache "
        "(gemini-3.5-flash-lite, seed 42, temperature 0). Commands are simulated. The approval "
        "step was answered automatically by the evaluation harness, not by a person.")


async def export(ids: list[str]) -> None:
    config = load_config()
    client, knowledge = LLMClient(config), kb.build(config)
    scenarios = load_scenarios()
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    with throwaway_secret():
        for sid in ids:
            scenario = scenarios[sid]
            if scenario.split != "dev":
                raise SystemExit(f"{sid} is not a dev scenario")
            state = await run_incident_for(scenario, config, client, knowledge)
            name = f"{sid.lower()}-{scenario.kind.replace('_', '-')}"
            title = f"{sid}: {scenario.category.replace('_', ' ')} ({scenario.kind.replace('_', ' ')})"
            recording = {"name": name, "title": title, "note": NOTE, "incident": public(state, False, None)}
            (OUT / f"{name}.json").write_text(json.dumps(recording, indent=2, default=str) + "\n", encoding="utf-8")
            index.append({"name": name, "title": title})
            print(f"{sid}: {state.get('status')} -> {name}.json")
    (OUT / "index.json").write_text(json.dumps({"recordings": index}, indent=2) + "\n", encoding="utf-8")
    print(f"live calls: {client.calls_made} (must be 0) | cache hits: {client.cache_hits}")


if __name__ == "__main__":
    asyncio.run(export(sys.argv[1:] or DEFAULTS))
