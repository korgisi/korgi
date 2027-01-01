"""FastAPI dependencies shared by the routers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncEngine

from src.api.errors import ApiError, ApiErrorCode
from src.api.services.artifacts import ArtifactsService
from src.api.services.auth import AuthService
from src.api.services.bookmarks import BookmarksService
from src.api.services.bots import BotsService
from src.api.services.chats import ChatsService
from src.api.services.devices import DevicesService
from src.api.services.events import EventsService
from src.api.services.files import FilesService
from src.api.services.goals import GoalsService
from src.api.services.mcp import McpServersService
from src.api.services.memory import MemoryService
from src.api.services.models import ModelsService
from src.api.services.notifications import NotificationsService
from src.api.services.persona import PersonaService
from src.api.services.routines import RoutinesService
from src.api.services.runs import RunsService
from src.api.services.settings import UserSettingsService
from src.api.services.usage import UsageService
from src.core.app_version import APP_VERSION_HEADER, is_app_outdated
from src.core.auth import SESSION_RENEW_AFTER, SESSION_TTL
from src.core.login_throttle import LoginThrottle
from src.core.openrouter import OpenRouterClient
from src.core.realtime import UserEventHub
from src.core.run_rate_limit import RunRateLimiter
from src.core.scheduler import Scheduler
from src.core.settings import Settings
from src.core.tokens import hash_token
from src.domain.auth_session.repository import AuthSessionRepository
from src.mcp.catalog import McpCatalogClient
from src.mcp.oauth import McpOAuthManager
from src.mcp.pool import McpConnectionPool
from src.runs.engine import RunEngine

BEARER_PREFIX = "bearer "


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_scheduler(request: Request) -> Scheduler:
    return request.app.state.scheduler


async def require_supported_app_version(
    request: Request,
    x_app_version: Annotated[
        str | None,
        Header(
            alias=APP_VERSION_HEADER,
            description="Marketing version of the iOS app, e.g. `1.4.2`.",
        ),
    ] = None,
) -> None:
    """426 `app_outdated` when `X-App-Version` is below `MIN_APP_VERSION`."""
    min_version = get_settings(request).min_app_version
    if is_app_outdated(x_app_version, min_version):
        raise ApiError(ApiErrorCode.APP_OUTDATED, details={"minVersion": min_version})


def get_engine(request: Request) -> AsyncEngine:
    return request.app.state.engine


def get_run_engine(request: Request) -> RunEngine:
    return request.app.state.run_engine


def get_user_events(request: Request) -> UserEventHub:
    return request.app.state.user_events


def get_run_rate_limiter(request: Request) -> RunRateLimiter:
    return request.app.state.run_rate_limiter


def get_runs_service(request: Request) -> RunsService:
    return RunsService(
        get_run_engine(request),
        get_settings(request),
        get_run_rate_limiter(request),
    )


def get_goals_service(request: Request) -> GoalsService:
    return GoalsService(
        get_run_engine(request),
        get_settings(request),
        get_run_rate_limiter(request),
    )


def get_user_settings_service(request: Request) -> UserSettingsService:
    return UserSettingsService(get_settings(request))


def get_chats_service(request: Request) -> ChatsService:
    return ChatsService(get_run_engine(request))


def get_bookmarks_service() -> BookmarksService:
    return BookmarksService()


def get_artifacts_service() -> ArtifactsService:
    return ArtifactsService()


def get_files_service() -> FilesService:
    return FilesService()


def get_notifications_service() -> NotificationsService:
    return NotificationsService()


def get_devices_service() -> DevicesService:
    return DevicesService()


def get_openrouter(request: Request) -> OpenRouterClient:
    return request.app.state.openrouter


def get_models_service(request: Request) -> ModelsService:
    return ModelsService(get_openrouter(request), get_settings(request).default_model)


def get_usage_service() -> UsageService:
    return UsageService()


def get_events_service(request: Request) -> EventsService:
    return EventsService(get_user_events(request))


def get_login_throttle(request: Request) -> LoginThrottle:
    return request.app.state.login_throttle


def get_auth_service(request: Request) -> AuthService:
    return AuthService(get_login_throttle(request))


def get_mcp_pool(request: Request) -> McpConnectionPool:
    return request.app.state.mcp_pool


def get_mcp_oauth(request: Request) -> McpOAuthManager:
    return request.app.state.mcp_oauth


def get_mcp_catalog(request: Request) -> McpCatalogClient:
    return request.app.state.mcp_catalog


def get_mcp_service(request: Request) -> McpServersService:
    return McpServersService(
        get_mcp_pool(request),
        oauth_manager=get_mcp_oauth(request),
        catalog_client=get_mcp_catalog(request),
    )


def get_persona_service() -> PersonaService:
    return PersonaService()


def get_bots_service(request: Request) -> BotsService:
    return BotsService(get_run_engine(request))


def get_memory_service() -> MemoryService:
    return MemoryService()


def get_routines_service() -> RoutinesService:
    return RoutinesService()


@dataclass(frozen=True)
class CurrentUser:
    id: str


@dataclass(frozen=True)
class AuthenticatedSession:
    id: str
    user_id: str


async def require_session(
    authorization: Annotated[
        str | None,
        Header(description="`Bearer <session token>`."),
    ] = None,
) -> AuthenticatedSession:
    """401 `unauthorized` unless the request carries a live bearer session.
    Using a session renews it."""
    if not authorization or not authorization.lower().startswith(BEARER_PREFIX):
        raise ApiError(ApiErrorCode.UNAUTHORIZED)
    token = authorization[len(BEARER_PREFIX) :].strip()
    live = await AuthSessionRepository.authenticate(
        hash_token(token),
        now=datetime.now(UTC).replace(tzinfo=None),
        ttl=SESSION_TTL,
        renew_after=SESSION_RENEW_AFTER,
    )
    if live is None:
        raise ApiError(ApiErrorCode.UNAUTHORIZED)
    return AuthenticatedSession(live.id, live.user_id)


async def require_user(
    session: Annotated[AuthenticatedSession, Depends(require_session)],
) -> CurrentUser:
    return CurrentUser(session.user_id)
