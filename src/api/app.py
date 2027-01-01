"""FastAPI app factory: one process serves the HTTP API, runs the agent runs
(`RunEngine`) and the queue worker (follow-ups, maintenance, chat titles) that
the `Scheduler` supervises."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from procrastinate import App as QueueApp
from sqlalchemy.ext.asyncio import AsyncEngine

from src.api.handlers import register_exception_handlers
from src.api.middleware import UploadSizeLimitMiddleware
from src.api.openapi import OPENAPI_URL, build_openapi
from src.api.routers import health, v1
from src.core.chat_model import (
    configure_models,
    configure_openrouter_provider_sort,
    configure_reasoning_effort,
)
from src.core.login_throttle import LoginThrottle
from src.core.observability import setup_telemetry, shutdown_telemetry
from src.core.openrouter import (
    OpenRouterClient,
    configure_openrouter,
    configure_openrouter_attribution,
)
from src.core.push import close_push_client, configure_push_relay
from src.core.realtime import UserEventHub, user_events
from src.core.run_limits import (
    configure_compaction_limits,
    configure_goal_limits,
    configure_run_limits,
)
from src.core.run_rate_limit import RunRateLimiter
from src.core.scheduler import Scheduler
from src.core.secrets import SecretStore, configure_secrets
from src.core.settings import Settings
from src.db.engine import get_engine
from src.mcp.catalog import McpCatalogClient
from src.mcp.oauth import McpOAuthManager
from src.mcp.pool import McpConnectionPool, configure_mcp_pool
from src.runs.engine import RunEngine


def create_app(
    settings: Settings,
    *,
    scheduler: Scheduler | None = None,
    queue: QueueApp | None = None,
    engine: AsyncEngine | None = None,
    run_engine: RunEngine | None = None,
    events: UserEventHub | None = None,
    login_throttle: LoginThrottle | None = None,
    run_rate_limiter: RunRateLimiter | None = None,
    openrouter: OpenRouterClient | None = None,
    mcp_pool: McpConnectionPool | None = None,
    mcp_oauth: McpOAuthManager | None = None,
    mcp_catalog: McpCatalogClient | None = None,
    on_startup: Callable[[], Awaitable[object]] | None = None,
) -> FastAPI:
    scheduler = scheduler or Scheduler()
    engine = engine or get_engine()
    run_engine = run_engine or RunEngine(
        max_concurrent_runs=settings.max_concurrent_runs
    )
    events = events or user_events
    openrouter = openrouter or OpenRouterClient(
        settings.openrouter_api_key.get_secret_value(),
        attribution_enabled=settings.openrouter_attribution_enabled,
    )
    secrets = SecretStore(settings.secret_key.get_secret_value())
    mcp_pool = mcp_pool or McpConnectionPool(
        tools_cache_ttl=settings.mcp_tools_ttl_seconds,
    )
    mcp_oauth = mcp_oauth or McpOAuthManager(
        logo_uri=settings.mcp_oauth_logo_uri,
        client_uri=settings.mcp_oauth_client_uri,
    )
    mcp_catalog = mcp_catalog or McpCatalogClient(
        settings.mcp_catalog_url,
        ttl_seconds=settings.mcp_catalog_ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        setup_telemetry(fastapi_app)
        queue_opened = False
        scheduler_started = False
        try:
            configure_secrets(settings.secret_key.get_secret_value())
            configure_models(
                default_model=settings.default_model,
                small_model=settings.small_model,
                retrieval_model=settings.retrieval_model,
            )
            configure_run_limits(settings.run_limits)
            configure_goal_limits(settings.goal_limits)
            configure_compaction_limits(settings.compaction_limits)
            configure_openrouter_attribution(settings.openrouter_attribution_enabled)
            configure_openrouter_provider_sort(settings.openrouter_provider_sort)
            configure_reasoning_effort(settings.openrouter_reasoning_effort)
            configure_openrouter(openrouter)
            if isinstance(openrouter, OpenRouterClient):
                openrouter.start_prewarm()
            configure_mcp_pool(mcp_pool)
            configure_push_relay(
                settings.push_relay_url,
                settings.push_relay_secret.get_secret_value()
                if settings.push_relay_secret is not None
                else None,
            )
            if on_startup is not None:
                await on_startup()
            await run_engine.recover()
            if queue is not None:
                await queue.open_async()
                queue_opened = True
            await scheduler.start()
            scheduler_started = True
            yield
        finally:
            if scheduler_started:
                await scheduler.stop()
            if queue is not None and queue_opened:
                await queue.close_async()
            await run_engine.shutdown()
            await mcp_pool.close_all()
            configure_mcp_pool(None)
            configure_push_relay(None, None)
            await close_push_client()
            configure_openrouter(None)
            configure_secrets(None)
            await openrouter.aclose()
            await mcp_catalog.aclose()
            await engine.dispose()
            shutdown_telemetry(fastapi_app)

    app = FastAPI(
        title="Korgi API",
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.scheduler = scheduler
    app.state.engine = engine
    app.state.run_engine = run_engine
    app.state.user_events = events
    app.state.openrouter = openrouter
    app.state.secrets = secrets
    app.state.mcp_pool = mcp_pool
    app.state.mcp_oauth = mcp_oauth
    app.state.mcp_catalog = mcp_catalog
    app.state.login_throttle = login_throttle or LoginThrottle()
    app.state.run_rate_limiter = run_rate_limiter or RunRateLimiter(
        max_per_minute=settings.run_rate_limit_per_minute
    )

    app.add_middleware(UploadSizeLimitMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    app.add_api_route(
        OPENAPI_URL,
        lambda: build_openapi(app),
        methods=["GET"],
        include_in_schema=False,
    )
    return app
