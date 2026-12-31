from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

from src.api.errors import ApiError, ApiErrorCode
from src.api.mcp_mapping import (
    mcp_catalog_response,
    mcp_probe_response,
    mcp_server_response,
    mcp_tool_infos,
)
from src.api.schemas.mcp import (
    CreateMcpServerRequest,
    McpCatalogResponse,
    McpOAuthStartResponse,
    McpProbeResponse,
    McpServerResponse,
    McpTestResponse,
    McpToolInfo,
    ProbeMcpServerRequest,
    StartMcpOAuthRequest,
    UpdateMcpServerRequest,
)
from src.core.realtime import publish_bot_updated
from src.core.secrets import SecretDecryptionError
from src.db.models import McpServer, McpToolConfig
from src.domain.bot.repository import BotRepository
from src.domain.mcp_server.models import (
    MCP_AUTH_HEADERS,
    MCP_AUTH_NONE,
    MCP_AUTH_OAUTH,
    MCP_AUTH_STATE_AUTHENTICATED,
    MCP_AUTH_STATE_NEEDS_AUTH,
    MCP_AUTH_STATE_NONE,
    MCP_STATUS_CONNECTED,
    MCP_STATUS_DISABLED,
    MCP_STATUS_FAILED,
    MCP_STATUS_NEEDS_AUTH,
    MCP_TRANSPORT_STREAMABLE_HTTP,
    UNSET,
    McpServerCreate,
    McpServerUpdate,
)
from src.domain.mcp_server.repository import McpServerRepository
from src.mcp.helpers import (
    encrypt_server_headers,
    merge_server_headers,
    namespaced_tool_name,
    slugify_server_name,
)
from src.mcp.oauth import (
    McpOAuthDiscoveryError,
    McpOAuthError,
    McpOAuthExchangeError,
    McpOAuthManager,
    McpOAuthRegistrationError,
    build_app_auth_redirect_url,
    validate_oauth_endpoint_url,
)
from src.mcp.catalog import CatalogSnapshot, McpCatalogClient
from src.mcp.oauth_storage import decrypt_oauth_state, encrypt_oauth_state
from src.mcp.pool import McpConnectionPool, PoolSnapshot
from src.mcp.probe import probe_remote_mcp

logger = logging.getLogger(__name__)


class McpServersService:
    """Manage user-configured remote MCP servers, tool toggles, OAuth, and probes."""

    def __init__(
        self,
        pool: McpConnectionPool,
        *,
        oauth_manager: McpOAuthManager | None = None,
        catalog_client: McpCatalogClient | None = None,
    ) -> None:
        self._pool = pool
        self._oauth = oauth_manager or McpOAuthManager()
        self._catalog = catalog_client

    async def get_catalog(self) -> McpCatalogResponse:
        if self._catalog is None:
            return mcp_catalog_response(CatalogSnapshot(enabled=False, stale=False))
        snapshot = await self._catalog.get_catalog()
        return mcp_catalog_response(snapshot)

    async def probe(self, body: ProbeMcpServerRequest) -> McpProbeResponse:
        result = await probe_remote_mcp(
            body.url,
            http_transport=self._oauth._http_transport,
        )
        return mcp_probe_response(result)

    async def _connect_and_sync(
        self,
        server: McpServer,
        *,
        force_reconnect: bool = False,
        allow_when_disabled: bool = False,
    ) -> tuple[PoolSnapshot, list[McpToolConfig]]:
        snapshot = await self._pool.ensure_connected(
            server,
            force_reconnect=force_reconnect,
            allow_when_disabled=allow_when_disabled,
        )
        tools = list(server.tools or ())
        if snapshot.status == MCP_STATUS_CONNECTED:
            tools = await McpServerRepository.sync_discovered_tools(
                server.id, snapshot.tools
            )
            if server.last_error is not None:
                await McpServerRepository.set_last_error(server.id, None)
        elif snapshot.status == MCP_STATUS_FAILED:
            if server.last_error != snapshot.error:
                await McpServerRepository.set_last_error(server.id, snapshot.error)
        elif snapshot.status == MCP_STATUS_NEEDS_AUTH and not snapshot.auth_conflict:
            if not snapshot.needs_auth_persisted and (
                server.auth_state != MCP_AUTH_STATE_NEEDS_AUTH
                or server.last_error != snapshot.error
            ):
                persisted = await McpServerRepository.update(
                    server.id,
                    server.user_id,
                    McpServerUpdate(
                        auth_state=MCP_AUTH_STATE_NEEDS_AUTH,
                        last_error=snapshot.error,
                    ),
                    expected_oauth_tokens=snapshot.credential_version,
                    expected_oauth_generation=snapshot.oauth_generation,
                )
                if persisted is not None:
                    server.auth_state = MCP_AUTH_STATE_NEEDS_AUTH
                    server.last_error = snapshot.error
            else:
                server.auth_state = MCP_AUTH_STATE_NEEDS_AUTH
                server.last_error = snapshot.error
        return snapshot, tools

    async def list_servers(self, user_id: str) -> list[McpServerResponse]:
        servers = await McpServerRepository.list_for_user(user_id)
        if not servers:
            return []

        async def resolve(server: McpServer) -> McpServerResponse:
            cached = self._pool.get_cached_status(server)
            if cached is not None:
                return mcp_server_response(server, cached, server.tools or ())
            snapshot, tools = await self._connect_and_sync(server)
            return mcp_server_response(server, snapshot, tools)

        return list(await asyncio.gather(*(resolve(server) for server in servers)))

    async def create(
        self, user_id: str, body: CreateMcpServerRequest
    ) -> McpServerResponse:
        auth_type = body.auth_type
        if auth_type is None:
            auth_type = MCP_AUTH_HEADERS if body.headers else MCP_AUTH_NONE
        auth_state = (
            MCP_AUTH_STATE_NEEDS_AUTH
            if auth_type == MCP_AUTH_OAUTH
            else MCP_AUTH_STATE_NONE
        )
        if auth_type == MCP_AUTH_OAUTH:
            self._validate_oauth_server_url(body.url, path="body.url")

        server_id = str(uuid4())
        existing_slugs = await McpServerRepository.list_slugs_for_user(user_id)
        slug = slugify_server_name(body.name, existing_slugs)

        encrypted_headers = encrypt_server_headers(server_id, body.headers)

        server = await McpServerRepository.create(
            McpServerCreate(
                id=server_id,
                user_id=user_id,
                name=body.name,
                slug=slug,
                transport=MCP_TRANSPORT_STREAMABLE_HTTP,
                url=body.url,
                headers=encrypted_headers,
                enabled=body.enabled,
                auth_type=auth_type,
                auth_state=auth_state,
                approval_policy=body.approval_policy,
            )
        )

        if not server.enabled:
            return mcp_server_response(
                server, PoolSnapshot(status=MCP_STATUS_DISABLED), ()
            )
        if server.auth_state == MCP_AUTH_STATE_NEEDS_AUTH:
            return mcp_server_response(
                server, PoolSnapshot(status=MCP_STATUS_NEEDS_AUTH), ()
            )

        snapshot, tools = await self._connect_and_sync(server)
        return mcp_server_response(server, snapshot, tools)

    async def update(
        self, server_id: str, user_id: str, body: UpdateMcpServerRequest
    ) -> McpServerResponse:
        existing = await McpServerRepository.get_for_user(server_id, user_id)
        if existing is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")

        updated: McpServer | None = None
        prior_gen = 0
        revoked_bot_ids: list[str] = []
        for attempt in range(3):
            if attempt > 0:
                existing = await McpServerRepository.get_for_user(server_id, user_id)
                if existing is None:
                    raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
            prior_gen = getattr(existing, "oauth_generation", 0) or 0

            expected_url: str | None | object = UNSET
            expected_auth_type: str | object = UNSET
            effective_auth_type = (
                body.auth_type if body.auth_type is not None else existing.auth_type
            )
            effective_url = body.url if body.url is not None else existing.url
            url_changed = body.url is not None and body.url != existing.url
            if url_changed:
                revoked_bot_ids = await BotRepository.list_ids_trusting_mcp_server(
                    user_id, server_id
                )
            else:
                revoked_bot_ids = []
            if effective_auth_type == MCP_AUTH_OAUTH and effective_url:
                self._validate_oauth_server_url(effective_url, path="body.url")
            if body.url is not None and body.auth_type is None:
                expected_auth_type = existing.auth_type
            if (
                (body.auth_type is not None and body.url is None)
                or (body.headers is not None)
                or url_changed
            ):
                expected_url = existing.url

            update_fields: dict[str, object] = {}
            if body.name is not None:
                update_fields["name"] = body.name
                if body.name != existing.name:
                    existing_slugs = await McpServerRepository.list_slugs_for_user(
                        user_id, exclude_id=server_id
                    )
                    update_fields["slug"] = slugify_server_name(
                        body.name, existing_slugs
                    )
            if body.url is not None:
                update_fields["url"] = body.url
            if body.headers is not None:
                # Never carry retained secret headers across a URL change; callers
                # must supply fresh headers when pointing at a different endpoint.
                base_headers = {} if url_changed else (existing.headers or {})
                update_fields["headers"] = merge_server_headers(
                    server_id, base_headers, body.headers
                )
            elif url_changed:
                update_fields["headers"] = {}
            if body.enabled is not None:
                update_fields["enabled"] = body.enabled
            if body.auth_type is not None:
                update_fields["auth_type"] = body.auth_type
            if body.approval_policy is not None:
                update_fields["approval_policy"] = body.approval_policy

            updated = await McpServerRepository.update(
                server_id,
                user_id,
                McpServerUpdate(**update_fields),  # type: ignore[arg-type]
                expected_url=expected_url,
                expected_auth_type=expected_auth_type,
            )
            if updated is not None:
                break

        if updated is None:
            current = await McpServerRepository.get_for_user(server_id, user_id)
            if current is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "MCP server configuration changed concurrently; please try again",
            )

        updated_gen = getattr(updated, "oauth_generation", 0) or 0
        if updated_gen > prior_gen:
            self._oauth.cancel_for_server(server_id, before_generation=updated_gen)
        for bot_id in revoked_bot_ids:
            publish_bot_updated(user_id, bot_id)

        if not updated.enabled:
            await self._pool.disconnect(server_id)
            return mcp_server_response(
                updated, PoolSnapshot(status=MCP_STATUS_DISABLED), updated.tools or ()
            )
        if updated.auth_state == MCP_AUTH_STATE_NEEDS_AUTH:
            await self._pool.disconnect(server_id)
            return mcp_server_response(
                updated, PoolSnapshot(status=MCP_STATUS_NEEDS_AUTH), updated.tools or ()
            )

        self._pool.invalidate_tools_cache(server_id)
        snapshot, tools = await self._connect_and_sync(updated)
        return mcp_server_response(updated, snapshot, tools)

    async def delete(self, server_id: str, user_id: str) -> None:
        existing = await McpServerRepository.get_for_user(server_id, user_id)
        if existing is None:
            return
        affected_bot_ids = await BotRepository.list_ids_trusting_mcp_server(
            user_id, server_id
        )
        self._oauth.cancel_for_server(server_id)
        await self._pool.disconnect(server_id)
        deleted = await McpServerRepository.delete_for_user(server_id, user_id)
        if deleted:
            for bot_id in affected_bot_ids:
                publish_bot_updated(user_id, bot_id)

    async def list_tools(self, server_id: str, user_id: str) -> list[McpToolInfo]:
        server = await McpServerRepository.get_for_user(server_id, user_id)
        if server is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")

        tools = list(server.tools or ())
        if server.enabled and server.auth_state != MCP_AUTH_STATE_NEEDS_AUTH:
            _, tools = await self._connect_and_sync(server)
        return mcp_tool_infos(server.slug, tools)

    async def set_tool_enabled(
        self, server_id: str, user_id: str, tool_name: str, *, enabled: bool
    ) -> McpToolInfo:
        server = await McpServerRepository.get_for_user(server_id, user_id)
        if server is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
        row = await McpServerRepository.set_tool_enabled(
            server_id, user_id, tool_name, enabled
        )
        if row is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
        return McpToolInfo(
            name=row.tool_name,
            namespaced_name=namespaced_tool_name(server.slug, row.tool_name),
            description=row.description,
            enabled=row.enabled,
            read_only=bool(getattr(row, "read_only", False)),
            destructive=bool(getattr(row, "destructive", False)),
            schema_drifted=bool(getattr(row, "schema_drifted", False)),
            drift_reason=getattr(row, "drift_reason", None),
            pending_description=getattr(row, "pending_description", None),
        )

    async def test(self, server_id: str, user_id: str) -> McpTestResponse:
        server = await McpServerRepository.get_for_user(server_id, user_id)
        if server is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")

        snapshot, tools = await self._connect_and_sync(
            server, force_reconnect=True, allow_when_disabled=True
        )
        if snapshot.status == MCP_STATUS_CONNECTED:
            infos = mcp_tool_infos(server.slug, tools)
            return McpTestResponse(
                status=MCP_STATUS_CONNECTED,
                error=None,
                tool_count=len(infos),
                tools=infos,
            )
        if snapshot.status == MCP_STATUS_NEEDS_AUTH:
            return McpTestResponse(
                status=MCP_STATUS_NEEDS_AUTH,
                error=snapshot.error,
            )
        return McpTestResponse(
            status=MCP_STATUS_FAILED,
            error=snapshot.error,
        )

    async def start_oauth(
        self,
        server_id: str,
        user_id: str,
        *,
        callback_url: str,
        body: StartMcpOAuthRequest | None = None,
    ) -> McpOAuthStartResponse:
        server = await McpServerRepository.get_for_user(server_id, user_id)
        if server is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
        self._validate_oauth_server_url(server.url, path="path.server_id")

        existing_state = None
        if server.oauth_tokens:
            try:
                existing_state = decrypt_oauth_state(server.id, server.oauth_tokens)
            except SecretDecryptionError:
                existing_state = None

        try:
            started = await self._oauth.start_authorization(
                server_id=server.id,
                user_id=user_id,
                server_url=server.url,
                callback_url=callback_url,
                existing_state=existing_state,
                client_id=body.client_id if body is not None else None,
                client_secret=body.client_secret if body is not None else None,
                scope=body.scope if body is not None else None,
                auth_generation=getattr(server, "oauth_generation", 0) or 0,
            )
        except McpOAuthDiscoveryError as exc:
            raise ApiError(ApiErrorCode.UPSTREAM_ERROR, str(exc)) from exc
        except McpOAuthRegistrationError as exc:
            code = (
                ApiErrorCode.BAD_REQUEST
                if exc.unsupported_dcr
                else ApiErrorCode.UPSTREAM_ERROR
            )
            raise ApiError(code, str(exc)) from exc

        return McpOAuthStartResponse(
            authorization_url=started.authorization_url,
            callback_url=started.callback_url,
            expires_at=started.expires_at,
        )

    async def handle_oauth_callback(
        self,
        *,
        code: str | None,
        state: str | None,
        error: str | None,
        error_description: str | None,
    ) -> str:
        if not state:
            return build_app_auth_redirect_url(
                status="error",
                error="invalid_state",
                error_description="Missing OAuth state parameter.",
            )

        flow = self._oauth.pop_flow(state)
        if flow is None:
            return build_app_auth_redirect_url(
                status="error",
                error="invalid_state",
                error_description="Authorization session expired or is invalid. Please try again.",
            )

        if error:
            return build_app_auth_redirect_url(
                status="error",
                server_id=flow.server_id,
                error=error,
                error_description=error_description,
            )

        if not code:
            return build_app_auth_redirect_url(
                status="error",
                server_id=flow.server_id,
                error="missing_code",
                error_description="Authorization server did not return an authorization code.",
            )

        server = await McpServerRepository.get_for_user(flow.server_id, flow.user_id)
        if server is None or server.url != flow.server_url:
            return build_app_auth_redirect_url(
                status="error",
                server_id=flow.server_id,
                error="server_not_found",
                error_description="MCP server was removed or changed during sign-in.",
            )

        try:
            stored_state = await self._oauth.exchange_code(flow, code)
        except McpOAuthExchangeError as exc:
            try:
                await McpServerRepository.set_last_error(
                    server.id,
                    str(exc),
                    expected_url=flow.server_url,
                    expected_oauth_generation=flow.auth_generation,
                )
            except Exception:
                logger.debug(
                    "Failed to record OAuth exchange error for MCP server %s",
                    server.id,
                    exc_info=True,
                )
            return build_app_auth_redirect_url(
                status="error",
                server_id=flow.server_id,
                error="token_exchange_failed",
                error_description=str(exc),
            )

        encrypted = encrypt_oauth_state(server.id, stored_state)
        updated = await McpServerRepository.set_oauth_tokens(
            server.id,
            encrypted,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            last_error=None,
            expected_url=flow.server_url,
            expected_oauth_generation=flow.auth_generation,
            bump_oauth_generation=True,
        )
        if updated is None:
            return build_app_auth_redirect_url(
                status="error",
                server_id=flow.server_id,
                error="server_not_found",
                error_description="MCP server was removed or changed during sign-in.",
            )
        await self._pool.disconnect(server.id)
        if updated.enabled:
            try:
                await self._connect_and_sync(updated, force_reconnect=True)
            except Exception:
                logger.warning(
                    "Initial MCP connect after OAuth sign-in failed for server %s",
                    server.id,
                    exc_info=True,
                )

        return build_app_auth_redirect_url(
            status="success",
            server_id=flow.server_id,
        )

    @staticmethod
    def _validate_oauth_server_url(url: str, *, path: str) -> None:
        try:
            validate_oauth_endpoint_url(url, endpoint_name="MCP server URL")
        except McpOAuthError as exc:
            raise ApiError(
                ApiErrorCode.VALIDATION_ERROR,
                details=[{"path": path, "message": str(exc)}],
            ) from exc

    async def revoke_oauth(self, server_id: str, user_id: str) -> McpServerResponse:
        updated: McpServer | None = None
        for _ in range(3):
            server = await McpServerRepository.get_for_user(server_id, user_id)
            if server is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")

            self._oauth.cancel_for_server(server_id)
            await self._pool.disconnect(server_id)

            captured_blob = server.oauth_tokens
            existing_state = None
            if captured_blob:
                try:
                    existing_state = decrypt_oauth_state(server.id, captured_blob)
                except SecretDecryptionError:
                    existing_state = None

            await self._oauth.revoke_tokens(existing_state)

            updated = await McpServerRepository.set_oauth_tokens(
                server_id,
                None,
                derive_cleared_auth_state=True,
                last_error=None,
                expected_oauth_tokens=captured_blob,
                bump_oauth_generation=True,
            )
            if updated is not None:
                break

        if updated is None:
            current = await McpServerRepository.get_for_user(server_id, user_id)
            if current is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "MCP server not found")
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "OAuth credentials changed during disconnect; please try again",
            )

        tools = list(updated.tools or ())
        if not updated.enabled:
            snapshot = PoolSnapshot(status=MCP_STATUS_DISABLED)
        elif updated.auth_state == MCP_AUTH_STATE_NEEDS_AUTH:
            snapshot = PoolSnapshot(status=MCP_STATUS_NEEDS_AUTH)
        else:
            snapshot, tools = await self._connect_and_sync(updated)
        return mcp_server_response(updated, snapshot, tools)
