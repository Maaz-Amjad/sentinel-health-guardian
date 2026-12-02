"""The application: wiring, middleware, health checks. The composition root.

Run: uvicorn app.main:app --port 8000 --timeout-graceful-shutdown 20
Needs SENTINEL_API_KEYS in the environment (the API refuses to start without it). Startup takes
about half a minute because the MCP server loads the embedding model first.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import admin, api
from app.security import RateLimiter, load_auth
from src import ROOT, approval, load_config, tracing
from src.checkpoint import TextFileCheckpointSaver
from src.gateway import Gateway, open_gateway
from src.graph import Deps, build_graph
from src.llm import LLMClient
from src.observability import log_context, log_event

REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
READY_CACHE_SECONDS = 5.0


def create_app(config: dict[str, Any] | None = None, root: Path = ROOT, auth: Any = None,
               gateway_factory: Callable[[], AbstractAsyncContextManager[Gateway]] | None = None,
               client: LLMClient | None = None, embedder: Any = None) -> FastAPI:
    """gateway_factory, client and embedder are replaced by fakes in tests."""
    config = config or load_config()
    if auth is None:
        from dotenv import load_dotenv

        load_dotenv(root / ".env")                # keys may live in .env; real environment values win
        auth = load_auth()                  # raises ConfigError without proper keys
    limiter = RateLimiter(config["api"]["rate_limit_per_minute"])
    failure_limiter = RateLimiter(config["api"]["failed_auth_per_minute"])
    max_body = config["api"]["max_body_bytes"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        tracing.setup(config)
        source = os.environ.get("SENTINEL_DATA_SOURCE") or config["data"]["source"]
        factory = gateway_factory or (lambda: open_gateway(source))
        shared_embedder = embedder
        if shared_embedder is None:
            def warm() -> Any:
                from src.embed import default_embedder

                found = default_embedder()
                found.encode(["warm up"])
                return found

            try:
                shared_embedder = await anyio.to_thread.run_sync(warm)
            except Exception as exc:  # noqa: BLE001 - chat then has no no-model fallback
                log_event("embedder_unavailable", "warning", error=type(exc).__name__)
        async with factory() as gateway:
            llm = client or LLMClient(config, root=root)
            approvals = api.ApiApprovals(config["policy"]["approval_ttl_seconds"])
            graph = build_graph(Deps(gateway, llm, config, approvals),
                                TextFileCheckpointSaver(root / config["loop"]["checkpoint_dir"]))
            app.state.sentinel = api.AppState(config, gateway, llm, graph, approvals, auth, limiter, shared_embedder,
                                              failure_limiter)
            app.state.root = root
            log_event("api_started", source=source)
            try:
                yield
            finally:                              # graceful shutdown: stop incidents; they resume from checkpoints
                state = app.state.sentinel
                for task in list(state.tasks.values()):
                    task.cancel()
                await asyncio.gather(*state.tasks.values(), return_exceptions=True)
                log_event("api_stopped")

    app = FastAPI(title="Sentinel", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        presented = request.headers.get("x-request-id", "")
        request_id = presented if REQUEST_ID.fullmatch(presented) else uuid.uuid4().hex[:16]
        started = time.perf_counter()
        with log_context(request_id):
            length = request.headers.get("content-length")
            if "transfer-encoding" in request.headers:        # a chunked body has no size to check up front
                response = JSONResponse({"error": "send a Content-Length: chunked bodies are not accepted",
                                         "request_id": request_id}, status_code=411)
            elif length and length.isdigit() and int(length) > max_body:
                response = JSONResponse({"error": "request too large", "request_id": request_id}, status_code=413)
            else:
                try:
                    response = await call_next(request)
                except Exception as exc:  # noqa: BLE001 - never leak internals
                    log_event("request_failed", "error", error=type(exc).__name__)
                    response = JSONResponse({"error": "internal error", "request_id": request_id}, status_code=500)
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers.setdefault("Cache-Control", "no-store")
            log_event("request", method=request.method, url_path=request.url.path, status=response.status_code,
                      ms=round((time.perf_counter() - started) * 1000, 1))
            return response

    app.add_middleware(CORSMiddleware, allow_origins=config["api"]["cors_origins"],
                       allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "X-Approver-Key", "Content-Type"],
                       max_age=600)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        state = getattr(request.app.state, "sentinel", None)
        if state is None:
            return JSONResponse({"ready": False, "checks": {"started": False}}, status_code=503)
        cached = state.ready_cache
        if cached and time.monotonic() - cached[0] < READY_CACHE_SECONDS:
            body = cached[1]
        else:
            logs = await state.gateway.call("get_system_logs", {"limit": 1})
            runbooks = await state.gateway.call("query_knowledge_base", {"query": "disk", "k": 1})
            checks = {"telemetry": logs.get("status") in ("ok", "no_data"),
                      "runbooks": runbooks.get("status") in ("ok", "no_match")}
            body = {"ready": all(checks.values()), "checks": checks,
                    "approvals_enabled": state.auth.approver_key is not None and approval.configured_secret() is not None}
            state.ready_cache = (time.monotonic(), body)
        return JSONResponse(body, status_code=200 if body["ready"] else 503)

    app.include_router(api.router)
    app.include_router(admin.router)
    dashboard = root / "web" / "out"
    if dashboard.is_dir():                         # the built dashboard, served from the same origin
        app.mount("/", StaticFiles(directory=dashboard, html=True), name="dashboard")
    return app


def app_from_environment() -> FastAPI:
    return create_app()


def __getattr__(name: str):
    """`uvicorn app.main:app` builds the application on first use, so importing this module for
    tests does not need API keys."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
