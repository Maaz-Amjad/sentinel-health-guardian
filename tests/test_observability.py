"""JSON log lines carry IDs and never carry secrets."""

import json
from pathlib import Path

from src.observability import log_context, log_event


def test_ids_and_redaction(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    fake = "AIza" + "a1" * 18
    with log_context(incident_id="INC-1") as request_id:
        log_event("x", path=path, note=f"key is {fake}", approval_token="abc",
                  nested={"api_key": "abc", "ok": [fake]}, tokens=12)
    log_event("y", path=path)
    first, second = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert first["request_id"] == request_id and first["incident_id"] == "INC-1"
    assert first["approval_token"] == "[redacted]" and first["nested"]["api_key"] == "[redacted]"
    assert fake not in json.dumps(first) and first["tokens"] == 12
    assert second["request_id"] is None and second["incident_id"] is None


def test_logging_failure_does_not_raise(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    log_event("x", path=blocker / "log.jsonl")
