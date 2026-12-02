"""Assemble the static Hugging Face Space: the built dashboard (web/out) plus a Space README.

Run `npm run build` in web/ first, then: python -m scripts.build_space
Output: artifacts/space/ (not tracked). The author uploads it; nothing here publishes.
The Space shows recorded replays only: it has no backend, no keys and no model.
"""

from __future__ import annotations

import shutil

from src import ROOT

SOURCE = ROOT / "web" / "out"
TARGET = ROOT / "artifacts" / "space"
CARD = """---
title: Sentinel Health Guardian (replays)
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
---

Recorded replays of Sentinel, an autonomous system health guardian: four agents, a LangGraph
self-healing loop, one MCP gateway and Python guardrails.

Everything here is a recording of a **simulated outage on synthetic data**, replayed from the model
cache (gemini-3.5-flash-lite, seed 42, temperature 0). No command touches a real system. The live
mode needs the API running locally and is not available in this Space.

## What to look at
- **D03** resolved after retry: the first fix does not clear the anomaly, verification fails, the second attempt works.
- **D06** needs approval: a human decision is recorded before the simulated command runs.
- **D07** blocked and escalated: the command policy refuses a high-risk command during critical load.
- **D08** no runbook: Sentinel says so and escalates instead of guessing.

## Run it yourself
The project runs with one `uvicorn` command from a Python 3.12 virtual environment, or with `docker compose up`.
Keys come from your own `.env`; none are stored in the image or in this Space.
"""


def main() -> None:
    if not (SOURCE / "index.html").exists():
        raise SystemExit("web/out is missing: run `npm run build` in web/ first")
    if TARGET.exists():
        shutil.rmtree(TARGET)
    shutil.copytree(SOURCE, TARGET)
    (TARGET / "README.md").write_text(CARD, encoding="utf-8")
    files = sum(1 for p in TARGET.rglob("*") if p.is_file())
    print(f"{TARGET}: {files} files, replays: {len(list((TARGET / 'replays').glob('*.json')))}")


if __name__ == "__main__":
    main()
