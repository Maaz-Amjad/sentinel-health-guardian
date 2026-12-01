"""Numbers, server names and citations must come from the tool output."""

import pytest

from src.grounding import validate

EVIDENCE = {"rows": [["SRV-002", "db-prod-1", 88.46, 1614, "2026-06-30 05:38:02"]], "row_count": 1}


@pytest.mark.parametrize("text", [
    "SRV-002 (db-prod-1) is at 88.5 percent CPU.",
    "db-prod-1 logged 1,614 errors; 1 row.",
    "Last seen 2026-06-30 05:38.",
    "Nothing to report.",
])
def test_grounded(text: str) -> None:
    assert validate(text, EVIDENCE) == []


@pytest.mark.parametrize("text, problem", [
    ("CPU is 95 percent.", "number not in the data: 95"),
    ("SRV-009 is failing.", "server not in the data: srv-009"),
    ("web-prod-7 is failing.", "host not in the data: web-prod-7"),
    ("See INC-0042.", "incident not in the data: inc-0042"),
    ("Restart it [KB:disk-full#fix].", "passage not in the data: disk-full#fix"),
])
def test_invented(text: str, problem: str) -> None:
    assert validate(text, EVIDENCE) == [problem]


def test_known_passage_ids() -> None:
    assert validate("See [KB:disk-full#fix].", "", passage_ids={"disk-full#fix"}) == []
