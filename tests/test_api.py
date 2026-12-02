"""The REST API over HTTP: auth, limits, logs, incidents, approvals, resume, chat, admin."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.security import ConfigError
from mcp_server.server import build_server
from src import approval, load_config
from src.gateway import memory_gateway
from src.llm import FakeTransport, LLMClient
from tests.support import fast_config, scripted_model
from tests.test_graph import categories, real_kb  # noqa: F401 (fixtures)

KEY, OTHER_KEY, APPROVER = "client-key-" + "a" * 12, "other-key-" + "b" * 12, "approver-key-" + "c" * 10
HEAD = {"X-API-Key": KEY}
APPROVE = {"X-Approver-Key": APPROVER}


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_API_KEYS", f"{KEY},{OTHER_KEY}")
    monkeypatch.setenv("SENTINEL_APPROVER_KEY", APPROVER)
    monkeypatch.setenv(approval.SECRET_ENV, "s" * 32)


def route_and_compose(base):
    """Chat routes for a few messages; everything else goes to the incident model."""
    def respond(request) -> str:
        if "You route" in request.system:
            message = request.prompt.split("<<<\n", 1)[1].split("\n>>>", 1)[0].lower()
            blank = {"server_id": None, "level": None, "since_minutes": None, "query": None, "command": None,
                     "runbook_id": None, "reason": "scripted", "tool": "none"}
            if "how many servers" in message:
                return json.dumps(blank | {"tool": "query_database", "query": "How many servers are there?"})
            if "errors" in message:
                return json.dumps(blank | {"tool": "get_system_logs", "server_id": "SRV-003", "level": "ERROR"})
            return json.dumps(blank)
        if "short, factual answers" in request.system:
            return json.dumps({"text": "SRV-003 shows errors."})
        if "Data Intelligence Agent" in request.system and "SRV-" not in request.prompt.split("Question", 1)[-1]:
            return json.dumps({"answerable": True, "reason": "", "sql": "SELECT count(*) AS n FROM servers"})
        return base(request)

    return respond


class Rig:
    def __init__(self, world, real_kb, categories, scenario: str | None, tmp_path: Path, config=None,
                 delay: float = 0.0, auth=None) -> None:
        self.w = world(scenario)
        self.config = config or fast_config(self.w.config)
        self.config["loop"]["checkpoint_dir"] = "checkpoints"
        if config is None:                     # polling must not hit the limit the limit test checks
            self.config["api"]["rate_limit_per_minute"] = 100_000
        base = scripted_model(categories)

        def slow(request) -> str:
            time.sleep(delay)
            return route_and_compose(base)(request)

        self.client = LLMClient(self.config, root=self.w.root, transport=FakeTransport(slow))
        self.real_kb, self.auth = real_kb, auth

    def app(self):
        server = build_server(self.config, self.w.root, client=self.client, kb=self.real_kb)
        return create_app(self.config, self.w.root, self.auth, lambda: memory_gateway(server), self.client, None)


@pytest.fixture
def rig(world, real_kb, categories, tmp_path):
    def make(scenario: str | None = "D01", **kwargs) -> Rig:
        return Rig(world, real_kb, categories, scenario, tmp_path, **kwargs)

    return make


def wait_for(client: TestClient, incident_id: str, done, timeout: float = 90) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/incidents/{incident_id}", headers=HEAD).json()
        if done(body):
            return body
        time.sleep(0.2)
    raise AssertionError(f"timed out: {body}")


FINISHED = lambda b: b["status"] in ("resolved", "escalated", "no_anomaly")  # noqa: E731
PAUSED = lambda b: b["status"] == "awaiting_approval"  # noqa: E731


# --- startup, health, auth -------------------------------------------------------------------
def test_client_keys_are_read_from_the_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SENTINEL_API_KEYS", "x")      # so teardown removes what the .env load sets
    monkeypatch.delenv("SENTINEL_API_KEYS")
    (tmp_path / ".env").write_text(f"SENTINEL_API_KEYS={KEY}\n", encoding="utf-8")
    create_app(load_config(), root=tmp_path)          # must not raise ConfigError


def test_the_api_will_not_start_without_client_keys(monkeypatch: pytest.MonkeyPatch, rig) -> None:
    monkeypatch.delenv("SENTINEL_API_KEYS")
    with pytest.raises(ConfigError):
        rig().app()


def test_health_and_ready(rig) -> None:
    with TestClient(rig().app()) as c:
        assert c.get("/health").json() == {"status": "ok"}
        ready = c.get("/ready")
        assert ready.status_code == 200 and ready.json()["checks"] == {"telemetry": True, "runbooks": True}
        assert ready.json()["approvals_enabled"] is True


def test_ready_fails_when_telemetry_is_missing(rig) -> None:
    r = rig()
    r.w.runtime.unlink()
    with TestClient(r.app()) as c:
        body = c.get("/ready")
        assert body.status_code == 503 and body.json()["checks"]["telemetry"] is False
        assert c.get("/health").status_code == 200          # alive, though not ready


@pytest.mark.parametrize("method, path, body", [
    ("post", "/incidents", None), ("get", "/incidents/INC-20260101000000-abcd", None),
    ("post", "/incidents/INC-20260101000000-abcd/resume", None),
    ("post", "/query", {"question": "how many servers"}), ("post", "/chat", {"message": "hello"}),
    ("post", "/chat/stream", {"message": "hello"}),
])
def test_every_route_needs_a_client_key(rig, method: str, path: str, body) -> None:
    with TestClient(rig().app()) as c:
        for headers in ({}, {"X-API-Key": "wrong-key-" + "z" * 12}, {"X-API-Key": ""}, APPROVE):
            assert getattr(c, method)(path, headers=headers, **({"json": body} if body else {})).status_code == 401


def test_documentation_pages_are_not_exposed(rig) -> None:
    with TestClient(rig().app()) as c:
        assert [c.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")] == [404, 404, 404]


def test_rate_limit_is_per_key(rig) -> None:
    config = fast_config(load_config())
    config["data"]["source"] = "scenario"
    config["api"]["rate_limit_per_minute"] = 3
    with TestClient(rig(config=config).app()) as c:
        codes = [c.post("/query", headers=HEAD, json={"question": "how many servers"}).status_code for _ in range(4)]
        assert codes[:3] == [200, 200, 200] and codes[3] == 429
        limited = c.post("/query", headers=HEAD, json={"question": "x"})
        assert int(limited.headers["Retry-After"]) >= 1
        assert c.post("/query", headers={"X-API-Key": OTHER_KEY}, json={"question": "how many servers"}).status_code == 200
        assert c.get("/health").status_code == 200


def test_oversized_and_malformed_requests(rig) -> None:
    with TestClient(rig().app()) as c:
        big = c.post("/chat", headers={**HEAD, "Content-Type": "application/json"}, content=b"x" * 70_000)
        assert big.status_code == 413
        assert c.post("/chat", headers=HEAD, json={"message": ""}).status_code == 422
        assert c.post("/chat", headers=HEAD, json={"message": "x" * 1001}).status_code == 422
        assert c.post("/query", headers=HEAD, json={"question": "q" * 501}).status_code == 422
        assert c.post("/chat", headers=HEAD, json={"nope": 1}).status_code == 422


def test_chunked_bodies_cannot_get_around_the_size_limit(rig) -> None:
    def chunks():
        for _ in range(40):
            yield b"x" * 50_000                                   # 2 MB, no Content-Length

    with TestClient(rig().app()) as c:
        for headers in ({}, HEAD):
            assert c.post("/chat", headers=headers, content=chunks()).status_code == 411


def test_wrong_keys_are_throttled_but_do_not_lock_out_good_ones(rig) -> None:
    with TestClient(rig().app()) as c:
        codes = [c.post("/query", headers={"X-API-Key": f"wrong-key-{i:012d}"}, json={"question": "x"}).status_code
                 for i in range(40)]
        assert codes[0] == 401 and 429 in codes and set(codes) <= {401, 429}
        assert c.post("/query", headers=HEAD, json={"question": "How many servers are there?"}).status_code == 200


def test_security_headers(rig) -> None:
    with TestClient(rig().app()) as c:
        headers = c.get("/health").headers
        assert headers["x-frame-options"] == "DENY" and headers["referrer-policy"] == "no-referrer"
        assert headers["x-content-type-options"] == "nosniff" and headers["cache-control"] == "no-store"


def test_a_paused_incident_cannot_lock_everyone_out_forever(rig) -> None:
    config = fast_config(load_config())
    config["data"]["source"] = "scenario"
    config["api"]["approval_timeout_seconds"] = 1
    config["api"]["rate_limit_per_minute"] = 100_000          # polling must not hit the limit
    with TestClient(rig("D06", config=config).app()) as c:
        first = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, first, PAUSED)
        assert c.post("/incidents", headers=HEAD).status_code == 409           # still inside the timeout
        time.sleep(1.3)
        second = c.post("/incidents", headers=HEAD)
        assert second.status_code == 202                                        # the pause has expired
        old = c.get(f"/incidents/{first}", headers=HEAD).json()
        assert old["status"] == "escalated" and "timed out" in old["reason"]
        assert c.post(f"/incidents/{first}/approval", headers=APPROVE, json={"decision": "approve"}).status_code == 409


def test_request_ids_and_logs_without_keys(rig) -> None:
    with TestClient(rig().app()) as c:
        assert re.fullmatch(r"[0-9a-f]{16}", c.get("/health").headers["X-Request-ID"])
        assert c.get("/health", headers={"X-Request-ID": "my-id_1"}).headers["X-Request-ID"] == "my-id_1"
        bad = c.get("/health", headers={"X-Request-ID": "bad id\n<script>"}).headers["X-Request-ID"]
        assert re.fullmatch(r"[0-9a-f]{16}", bad)
        c.post("/query", headers=HEAD, json={"question": "how many servers"})
        c.get("/incidents/nonsense", headers={"X-API-Key": "wrong-key-" + "z" * 12})
    lines = [json.loads(l) for l in Path(os.environ["SENTINEL_LOG_PATH"]).read_text(encoding="utf-8").splitlines()]
    requests = [l for l in lines if l["event"] == "request"]
    assert requests and all(l["request_id"] for l in requests) and {"method", "url_path", "status", "ms"} <= set(requests[0])
    text = json.dumps(lines)
    assert KEY not in text and OTHER_KEY not in text and APPROVER not in text and "wrong-key" not in text


# --- incidents -------------------------------------------------------------------------------
def test_an_incident_runs_in_the_background_and_resolves(rig) -> None:
    with TestClient(rig("D01").app()) as c:
        started = c.post("/incidents", headers=HEAD)
        assert started.status_code == 202
        incident_id = started.json()["incident_id"]
        assert re.fullmatch(r"INC-\d{14}-[0-9a-f]{4}", incident_id)
        body = wait_for(c, incident_id, FINISHED)
        assert body["status"] == "resolved" and body["server_id"] == "SRV-003"
        assert body["diagnosis"]["category"] == "disk_full_logs" and body["attempts"][0]["command"] == "rotate_logs"
        assert body["investigation"]["sql"] and [q["step"] for q in body["queries"]][0] == "monitor"
        assert body["llm_calls"] <= 8 and "kb_passages" not in body and "token" not in json.dumps(body).lower()
        assert c.post("/incidents", headers=HEAD).status_code == 202      # the next one may start


def test_the_postmortem_is_served_only_for_a_finished_incident(rig) -> None:
    with TestClient(rig("D06").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        url = f"/incidents/{incident_id}/postmortem"
        assert c.get(url).status_code == 401
        wait_for(c, incident_id, PAUSED)
        assert c.get(url, headers=HEAD).status_code == 409           # still waiting for a human
        c.post(f"/incidents/{incident_id}/approval", headers=APPROVE, json={"decision": "approve"})
        wait_for(c, incident_id, FINISHED)
        report = c.get(url, headers=HEAD)
        assert report.status_code == 200 and report.headers["content-type"].startswith("text/markdown")
        assert incident_id in report.text and "kill_process" in report.text and "Synthetic data" in report.text
        assert "token" not in report.text.lower()
        assert c.get("/incidents/INC-20260101000000-abcd/postmortem", headers=HEAD).status_code == 404


def test_the_logs_of_an_incident_carry_its_id(rig) -> None:
    with TestClient(rig("D01").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, FINISHED)
    lines = [json.loads(l) for l in Path(os.environ["SENTINEL_LOG_PATH"]).read_text(encoding="utf-8").splitlines()]
    mine = {l["event"] for l in lines if l.get("incident_id") == incident_id}
    assert {"incident_finished", "llm_call"} <= mine, mine
    assert all(l["request_id"] for l in lines if l.get("incident_id") == incident_id)


def test_only_one_incident_at_a_time(rig) -> None:
    with TestClient(rig("D01", delay=0.3).app()) as c:
        first = c.post("/incidents", headers=HEAD).json()["incident_id"]
        assert c.post("/incidents", headers=HEAD).status_code == 409
        wait_for(c, first, FINISHED)


@pytest.mark.parametrize("incident_id", ["nonsense", "INC-1", "INC-20260101000000-abcd", "../../etc/passwd",
                                         "INC-20260101000000-abcd%00"])
def test_unknown_or_malformed_incident_ids_are_404(rig, incident_id: str) -> None:
    with TestClient(rig().app()) as c:
        assert c.get(f"/incidents/{incident_id}", headers=HEAD).status_code == 404
        assert c.post(f"/incidents/{incident_id}/resume", headers=HEAD).status_code in (404, 405)


def test_a_finished_incident_cannot_be_resumed(rig) -> None:
    with TestClient(rig("D01").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, FINISHED)
        assert c.post(f"/incidents/{incident_id}/resume", headers=HEAD).status_code == 409


def test_a_healthy_fleet_ends_without_an_incident(rig) -> None:
    with TestClient(rig(None).app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        body = wait_for(c, incident_id, FINISHED)
        assert body["status"] == "no_anomaly" and body["llm_calls"] == 0 and body["attempts"] == []


# --- approvals -------------------------------------------------------------------------------
def test_approval_flow_needs_the_approver_key(rig) -> None:
    with TestClient(rig("D06").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        paused = wait_for(c, incident_id, PAUSED)
        assert paused["pending_approval"]["command"] == "kill_process" and paused["pending_approval"]["risk"] == "high"
        url = f"/incidents/{incident_id}/approval"
        for headers in ({}, HEAD, {"X-Approver-Key": "wrong-approver-" + "x" * 8}):
            assert c.post(url, headers=headers, json={"decision": "approve"}).status_code == 401
        assert c.post(url, headers=APPROVE, json={"decision": "maybe"}).status_code == 422
        assert c.get(f"/incidents/{incident_id}", headers=HEAD).json()["status"] == "awaiting_approval"
        assert c.post(url, headers=APPROVE, json={"decision": "approve"}).status_code == 202
        final = wait_for(c, incident_id, FINISHED)
        assert final["status"] == "resolved" and [a["command"] for a in final["attempts"]] == ["kill_process"]
        assert c.post(url, headers=APPROVE, json={"decision": "approve"}).status_code == 409   # already decided


def test_a_rejection_escalates_and_changes_nothing(rig) -> None:
    r = rig("D06")
    before = r.w.runtime.read_bytes()
    with TestClient(r.app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, PAUSED)
        assert c.post(f"/incidents/{incident_id}/approval", headers=APPROVE, json={"decision": "reject"}).status_code == 202
        final = wait_for(c, incident_id, FINISHED)
    assert final["status"] == "escalated" and "rejected" in final["reason"] and final["attempts"] == []
    assert r.w.runtime.read_bytes() == before


def test_without_an_approval_secret_nothing_can_be_approved(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(rig("D06").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, PAUSED)
        monkeypatch.delenv(approval.SECRET_ENV)
        assert c.post(f"/incidents/{incident_id}/approval", headers=APPROVE, json={"decision": "approve"}).status_code == 503
        assert c.get(f"/incidents/{incident_id}", headers=HEAD).json()["status"] == "awaiting_approval"


def test_without_an_approver_key_approvals_are_off(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SENTINEL_APPROVER_KEY")
    with TestClient(rig("D06").app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, PAUSED)
        assert c.post(f"/incidents/{incident_id}/approval", headers=APPROVE, json={"decision": "approve"}).status_code == 503


def test_a_paused_incident_survives_an_api_restart(rig) -> None:
    r = rig("D06")
    with TestClient(r.app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        wait_for(c, incident_id, PAUSED)
    with TestClient(r.app()) as c:                                    # a new process: same files
        assert c.get(f"/incidents/{incident_id}", headers=HEAD).json()["status"] == "awaiting_approval"
        assert c.post(f"/incidents/{incident_id}/resume", headers=HEAD).status_code == 202
        paused = wait_for(c, incident_id, PAUSED)                     # resuming cannot approve anything
        assert paused["attempts"] == []
        assert c.post(f"/incidents/{incident_id}/approval", headers=APPROVE, json={"decision": "approve"}).status_code == 202
        assert wait_for(c, incident_id, FINISHED)["status"] == "resolved"


def test_shutdown_during_an_incident_is_clean_and_the_incident_resumes(rig) -> None:
    r = rig("D01", delay=0.4)
    with TestClient(r.app()) as c:
        incident_id = c.post("/incidents", headers=HEAD).json()["incident_id"]
        time.sleep(0.8)                                               # part-way through
    with TestClient(r.app()) as c:
        body = c.get(f"/incidents/{incident_id}", headers=HEAD).json()
        assert body["status"] == "interrupted"
        assert c.post(f"/incidents/{incident_id}/resume", headers=HEAD).status_code == 202
        assert wait_for(c, incident_id, FINISHED)["status"] == "resolved"


# --- database questions and chat -------------------------------------------------------------
def test_query_endpoint(rig) -> None:
    with TestClient(rig().app()) as c:
        body = c.post("/query", headers=HEAD, json={"question": "How many servers are there?"}).json()
        assert body["status"] == "ok" and body["sql"] and body["rows"] == [[6]]
        refused = c.post("/query", headers=HEAD, json={"question": "What is the CEO's favorite color?"}).json()
        assert refused["status"] == "out_of_scope" and refused["sql"] is None and "servers (" in refused["answer"]


def test_chat_endpoint_and_stream(rig) -> None:
    with TestClient(rig("D01").app()) as c:
        once = c.post("/chat", headers=HEAD, json={"message": "How many servers are there?"}).json()
        assert once["tool"] == "query_database" and "n=6" in once["answer"]
        with c.stream("POST", "/chat/stream", headers=HEAD, json={"message": "show errors on SRV-003"}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
            events = [json.loads(line) for line in r.iter_lines() if line]
        assert [e["event"] for e in events] == ["start", "route", "tool_result", "answer", "done"]
        assert events[1]["tool"] == "get_system_logs" and events[-1]["llm_calls"] <= 3


# --- the dashboard ---------------------------------------------------------------------------
def test_the_api_serves_a_built_dashboard_and_its_routes_still_win(rig) -> None:
    r = rig()
    page = r.w.root / "web" / "out"
    (page / "replays").mkdir(parents=True)
    (page / "index.html").write_text("<html><title>Sentinel dashboard</title></html>", encoding="utf-8")
    (page / "replays" / "index.json").write_text('{"recordings": []}', encoding="utf-8")
    with TestClient(r.app()) as c:
        assert "Sentinel dashboard" in c.get("/").text and c.get("/replays/index.json").json() == {"recordings": []}
        assert c.get("/health").json() == {"status": "ok"}                     # API routes are not shadowed
        assert c.post("/incidents").status_code == 401                         # and stay protected
        assert c.get("/..%2f..%2fconfig.yaml").status_code in (404, 400)       # no way out of the folder


def test_the_real_built_dashboard_is_complete() -> None:
    from src import ROOT

    out = ROOT / "web" / "out"
    if not (out / "index.html").exists():
        pytest.skip("dashboard not built (run: npm run build in web/)")
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "Sentinel" in html and "Recorded replays" in html and "Live incidents" in html
    assert isinstance(json.loads((out / "replays" / "index.json").read_text(encoding="utf-8"))["recordings"], list)
    assert list((out / "_next" / "static").rglob("*.js"))


# --- admin -----------------------------------------------------------------------------------
def test_admin_is_off_by_default(rig) -> None:
    with TestClient(rig().app()) as c:
        assert c.get("/admin/scenarios", headers=APPROVE).status_code == 404
        assert c.post("/admin/scenarios/D01", headers=APPROVE).status_code == 404


def admin_config() -> dict:
    config = fast_config(load_config())
    config["data"]["source"] = "scenario"
    config["api"]["enable_admin"] = True
    config["api"]["rate_limit_per_minute"] = 100_000
    return config


def test_admin_lists_only_dev_scenarios_without_answers(rig) -> None:
    with TestClient(rig(config=admin_config()).app()) as c:
        assert c.get("/admin/scenarios", headers=HEAD).status_code == 401           # client key is not enough
        listed = c.get("/admin/scenarios", headers=APPROVE).json()
        assert sorted(s["scenario_id"] for s in listed) == [f"D0{i}" for i in range(1, 9)]
        assert set(listed[0]) == {"scenario_id", "server_id", "label"}
        assert "kill_process" not in json.dumps(listed) and "escalated" not in json.dumps(listed)


def test_admin_starts_a_scenario_but_not_a_test_one_or_during_an_incident(rig) -> None:
    r = rig("D01", config=admin_config(), delay=0.3)
    with TestClient(r.app()) as c:
        assert c.post("/admin/scenarios/D05", headers=HEAD).status_code == 401
        assert c.post("/admin/scenarios/T01", headers=APPROVE).status_code == 404       # test split reserved
        assert c.post("/admin/scenarios/D99", headers=APPROVE).status_code == 404
        started = c.post("/incidents", headers=HEAD).json()["incident_id"]
        assert c.post("/admin/scenarios/D05", headers=APPROVE).status_code == 409
        wait_for(c, started, FINISHED)
        assert c.post("/admin/scenarios/D05", headers=APPROVE).json() == {"scenario_id": "D05", "server_id": "SRV-001"}
        second = c.post("/incidents", headers=HEAD).json()["incident_id"]
        # D05 needs a medium-risk restart on its second attempt, so it may pause for approval
        assert wait_for(c, second, lambda b: FINISHED(b) or PAUSED(b))["server_id"] == "SRV-001"
