"""Grounding validator: model-written text may only name what the tools returned.

Checked: numbers (at one decimal), server IDs, hostnames and cited passage IDs.
"""

from __future__ import annotations

import json
import re
from typing import Any

SERVER_ID = re.compile(r"\bSRV-\d+\b", re.IGNORECASE)
HOSTNAME = re.compile(r"\b(?:web|db|api|cache)(?:-[a-z]+)*-\d+\b", re.IGNORECASE)
PASSAGE = re.compile(r"\[KB:([^\]\s]+)\]")
INCIDENT = re.compile(r"\bINC-\d+\b", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
NAMED = (("passage", PASSAGE), ("server", SERVER_ID), ("host", HOSTNAME), ("incident", INCIDENT))


def _split(text: str) -> tuple[dict[str, set[str]], set[float]]:
    """Named things in the text, and the numbers left once those are removed."""
    names: dict[str, set[str]] = {}
    for kind, pattern in NAMED:
        names[kind] = {m.group(1 if pattern.groups else 0).lower() for m in pattern.finditer(text)}
        text = pattern.sub(" ", text)
    return names, {round(float(n.replace(",", "")), 1) for n in NUMBER.findall(text)}


def validate(text: str, evidence: Any, passage_ids: set[str] = frozenset()) -> list[str]:
    """Problems found; an empty list means the text is grounded in the evidence."""
    source = evidence if isinstance(evidence, str) else json.dumps(evidence, default=str)
    found, numbers = _split(text)
    known, known_numbers = _split(source)
    known["passage"] |= {p.lower() for p in passage_ids}
    problems = [f"{kind} not in the data: {name}"
                for kind, values in found.items() for name in sorted(values - known[kind])]
    problems += [f"number not in the data: {n:g}" for n in sorted(numbers - known_numbers)]
    return problems
