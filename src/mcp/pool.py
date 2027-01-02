"""Connection pool for user-configured remote MCP servers.

Keeps one live pydantic-ai MCP client per enabled server keyed by `(server_id,
config_hash)`. When a server's config changes, the previous client is closed
before connecting the new one. Failures are isolated per server so a broken MCP
server never fails a chat run.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, Self

import httpx
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_ai.toolsets.abstract import AbstractToolset

from mcp.client.streamable_http import streamable_http_client
from src.core.run_limits import default_run_limits
from src.core.secrets import SecretDecryptionError
from src.db.models import McpServer
from src.domain.mcp_server.models import (
    MCP_AUTH_OAUTH,
    MCP_AUTH_STATE_NEEDS_AUTH,
    MCP_STATUS_CONNECTED,
    MCP_STATUS_DISABLED,
    MCP_STATUS_FAILED,
    MCP_STATUS_NEEDS_AUTH,
    MCP_TRANSPORT_STREAMABLE_HTTP,
    UNSET,
    DiscoveredTool,
)
from src.domain.mcp_server.repository import McpServerRepository
from src.domain.mcp_server.utils import plan_tool_sync
from src.mcp.discovery import (
    MCP_EAGER_TOOL_THRESHOLD,
    LazyMcpRegistry,
    LazyMcpServerSummary,
    LazyMcpToolEntry,
)
from src.mcp.helpers import (
    collect_secret_values,
    config_hash_for_server,
    decrypt_server_headers,
    format_mcp_error,
    namespaced_tool_name,
    tool_prefix_for_slug,
)
from src.mcp.oauth import (
    McpOAuthAuthProvider,
    McpOAuthNeedsAuthError,
    find_needs_auth_error,
    validate_oauth_endpoint_url,
)
from src.mcp.oauth_storage import (
    EncryptedMcpTokenStorage,
    StoredOAuthState,
    collect_oauth_secret_values,
    decrypt_oauth_state,
)
from src.mcp.schema_drift import (
    ApprovedToolBaseline,
    compute_tool_definition_hash,
    describe_tool_drift,
)
from src.mcp.toolset import ResilientMcpToolset

logger = logging.getLogger(__name__)

DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_CLOSE_TIMEOUT_SECONDS = 5.0
DEFAULT_TOOLS_CACHE_TTL_SECONDS = 900

McpStatus = Literal["connected", "failed", "needs_auth", "disabled"]
McpClientFactory = Callable[
    [McpServer, Mapping[str, str]],
    Any,
]

_pool: McpConnectionPool | None = None


@dataclass(frozen=True)
class PoolSnapshot:
    status: McpStatus
    error: str | None = None
    tools: tuple[DiscoveredTool, ...] = ()
    raw_tools: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    tools_fetched_at: float | None = field(default=None, repr=False, compare=False)
    invalidation_gen: int = field(default=0, repr=False, compare=False)
    freshly_fetched: bool = field(default=False, repr=False, compare=False)
    needs_db_sync: bool = field(default=False, repr=False, compare=False)
    client: Any | None = field(default=None, repr=False, compare=False)
    secrets: tuple[str, ...] = field(default=(), repr=False, compare=False)
    secrets_provider: Callable[[], tuple[str, ...]] | None = field(
        default=None, repr=False, compare=False
    )
    credential_version: str | None | Any = field(
        default=UNSET, repr=False, compare=False
    )
    oauth_generation: int | Any = field(default=UNSET, repr=False, compare=False)
    needs_auth_persisted: bool = field(default=False, repr=False, compare=False)
    auth_conflict: bool = field(default=False, repr=False, compare=False)


@dataclass(frozen=True)
class RunMcpContext:
    toolsets: list[AbstractToolset[Any]] = field(default_factory=list)
    tool_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    lazy_registry: LazyMcpRegistry | None = None
    mode: Literal["eager", "lazy"] = "eager"


@dataclass
class _PoolEntry:
    server_id: str
    config_hash: str
    client: Any | None
    status: McpStatus
    error: str | None = None
    tools: tuple[DiscoveredTool, ...] = ()
    raw_tools: tuple[Any, ...] = field(default=(), repr=False)
    tools_fetched_at: float | None = field(default=None, repr=False)
    tools_synced: bool = field(default=False, repr=False)
    secrets: tuple[str, ...] = field(default=(), repr=False)
    secrets_provider: Callable[[], tuple[str, ...]] | None = field(
        default=None, repr=False
    )


class OAuthMcpServerStreamableHTTP(MCPServerStreamableHTTP):
    """Streamable HTTP MCP client that owns an OAuth-authenticated `httpx.AsyncClient`
    and closes it cleanly when the MCP session exits.

    Disables HTTP redirect following on the owned client so credential-bearing
    OAuth token refresh POSTs never forward `refresh_token` or `client_secret`
    to another origin.
    """

    def __init__(
        self,
        url: str,
        *,
        auth: httpx.Auth,
        headers: dict[str, str] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        id: str | None = None,
        tool_prefix: str | None = None,
        timeout: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        max_retries: int | None = None,
    ) -> None:
        self._owned_auth = auth
        self._owned_headers = dict(headers) if headers else None
        self._owned_transport = http_transport
        effective_max_retries = (
            max_retries if max_retries is not None else default_run_limits().max_steps
        )
        super().__init__(
            url,
            id=id,
            tool_prefix=tool_prefix,
            timeout=timeout,
            max_retries=effective_max_retries,
        )

    async def _await_or_auth_failure(self, coro: Any) -> Any:
        """Fail fast when OAuth refresh fails mid-session (permanent or transient).

        The MCP Streamable HTTP transport runs requests in a background task group
        and does not wake pending `ClientSession.send_request` waiters when auth
        raises, so without racing a provider failure waiter a call would wait
        until the session read timeout (300s).
        """
        if not isinstance(self._owned_auth, McpOAuthAuthProvider):
            return await coro
        if self._owned_auth.needs_auth_event.is_set():
            coro.close()
            raise self._owned_auth.needs_auth_error or McpOAuthNeedsAuthError(
                "OAuth authorization is required; please sign in again"
            )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[BaseException] = loop.create_future()
        self._owned_auth.register_failure_waiter(waiter)
        op_task = asyncio.create_task(coro)
        try:
            done, _ = await asyncio.wait(
                {op_task, waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            if waiter in done:
                if not op_task.done():
                    op_task.cancel()
                with suppress(BaseException):
                    await op_task
                raise waiter.result()
            return op_task.result()
        except asyncio.CancelledError:
            if not op_task.done():
                op_task.cancel()
                with suppress(BaseException):
                    await op_task
            raise
        finally:
            self._owned_auth.unregister_failure_waiter(waiter)

    async def __aenter__(self) -> Self:
        if not isinstance(self._owned_auth, McpOAuthAuthProvider):
            return await super().__aenter__()
        if self._owned_auth.needs_auth_event.is_set():
            raise self._owned_auth.needs_auth_error or McpOAuthNeedsAuthError(
                "OAuth authorization is required; please sign in again"
            )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[BaseException] = loop.create_future()
        self._owned_auth.register_failure_waiter(waiter)
        op_task = asyncio.create_task(super().__aenter__())
        try:
            done, _ = await asyncio.wait(
                {op_task, waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            if waiter in done:
                if not op_task.done():
                    op_task.cancel()
                entered_successfully = False
                try:
                    await op_task
                    entered_successfully = True
                except BaseException:
                    entered_successfully = False
                if entered_successfully:
                    # Release the session reference acquired by base `__aenter__`
                    # because Python does not call `__aexit__` when `__aenter__` raises.
                    with suppress(BaseException):
                        await super().__aexit__(None, None, None)
                raise waiter.result()
            return op_task.result()
        except asyncio.CancelledError:
            if not op_task.done():
                op_task.cancel()
            entered_successfully = False
            try:
                await op_task
                entered_successfully = True
            except BaseException:
                entered_successfully = False
            if entered_successfully:
                with suppress(BaseException):
                    await super().__aexit__(None, None, None)
            raise
        finally:
            self._owned_auth.unregister_failure_waiter(waiter)

    async def list_tools(self) -> list[Any]:
        return await self._await_or_auth_failure(super().list_tools())

    async def direct_call_tool(
        self,
        name: str,
        args: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        return await self._await_or_auth_failure(
            super().direct_call_tool(name, args, metadata)
        )

    @asynccontextmanager
    async def client_streams(self) -> AsyncGenerator[tuple[Any, Any]]:
        async with (
            httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, read=self.read_timeout),
                headers=self._owned_headers,
                auth=self._owned_auth,
                transport=self._owned_transport,
                follow_redirects=False,
            ) as http_client,
            streamable_http_client(self.url, http_client=http_client) as (
                read_stream,
                write_stream,
                *_,
            ),
        ):
            yield read_stream, write_stream


def default_mcp_client_factory(
    server: McpServer,
    headers: Mapping[str, str],
    *,
    oauth_auth: httpx.Auth | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> MCPServerStreamableHTTP:
    prefix = tool_prefix_for_slug(server.slug)
    if server.transport != MCP_TRANSPORT_STREAMABLE_HTTP:
        raise ValueError(f"Unsupported MCP transport: {server.transport!r}")
    if not server.url:
        raise ValueError("Remote MCP server is missing a URL")
    max_retries = default_run_limits().max_steps
    if oauth_auth is not None:
        return OAuthMcpServerStreamableHTTP(
            server.url,
            auth=oauth_auth,
            headers=dict(headers) or None,
            http_transport=http_transport,
            id=server.id,
            tool_prefix=prefix,
            timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS,
            max_retries=max_retries,
        )
    return MCPServerStreamableHTTP(
        server.url,
        headers=dict(headers) or None,
        id=server.id,
        tool_prefix=prefix,
        timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS,
        max_retries=max_retries,
    )


def _extract_discovered_tools(raw_tools: list[Any]) -> tuple[DiscoveredTool, ...]:
    discovered: list[DiscoveredTool] = []
    for tool in raw_tools:
        annotations = getattr(tool, "annotations", None)
        read_only = bool(getattr(annotations, "readOnlyHint", False))
        destructive = bool(getattr(annotations, "destructiveHint", False))
        open_world = bool(getattr(annotations, "openWorldHint", False))
        raw_schema = getattr(tool, "inputSchema", None)
        input_schema = dict(raw_schema) if isinstance(raw_schema, dict) else None
        discovered.append(
            DiscoveredTool(
                name=str(tool.name),
                description=getattr(tool, "description", None),
                read_only=read_only,
                destructive=destructive,
                open_world=open_world,
                input_schema=input_schema,
            )
        )
    discovered.sort(key=lambda item: item.name)
    return tuple(discovered)


def _client_is_alive(client: Any) -> bool:
    if client is None:
        return False
    if hasattr(client, "is_running") and not client.is_running:
        return False
    session_state = getattr(client, "_session_state", None)
    session_task = getattr(session_state, "session_task", None)
    if session_task is not None and session_task.done():
        return False
    return True


class McpConnectionPool:
    """Process-wide pool of MCP clients keyed by server id and config digest."""

    def __init__(
        self,
        *,
        client_factory: McpClientFactory = default_mcp_client_factory,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        http_transport: httpx.AsyncBaseTransport | None = None,
        tools_cache_ttl: float = DEFAULT_TOOLS_CACHE_TTL_SECONDS,
        eager_tool_threshold: int = MCP_EAGER_TOOL_THRESHOLD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client_factory = client_factory
        self._connect_timeout = connect_timeout
        self._http_transport = http_transport
        self._tools_cache_ttl = tools_cache_ttl
        self._eager_tool_threshold = eager_tool_threshold
        self._clock = clock
        self._entries: dict[str, _PoolEntry] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._invalidation_gens: dict[str, int] = {}

    def _lock_for(self, server_id: str) -> asyncio.Lock:
        lock = self._locks.get(server_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[server_id] = lock
        return lock

    async def _close_client(
        self,
        client: Any | None,
        server_id: str,
        *,
        secrets: tuple[str, ...] = (),
    ) -> None:
        if client is None:
            return
        try:
            await asyncio.wait_for(
                client.__aexit__(None, None, None),
                timeout=DEFAULT_CLOSE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning(
                "Error closing MCP client for server %s: %s",
                server_id,
                format_mcp_error(exc, secrets=secrets),
            )

    def _decrypt_credentials(
        self, server: McpServer
    ) -> tuple[dict[str, str], StoredOAuthState | None]:
        headers = decrypt_server_headers(server.id, server.headers or {})
        oauth_state = (
            decrypt_oauth_state(server.id, server.oauth_tokens)
            if server.auth_type == MCP_AUTH_OAUTH and server.oauth_tokens
            else None
        )
        return headers, oauth_state

    def get_cached_status(self, server: McpServer) -> PoolSnapshot | None:
        if not server.enabled:
            return PoolSnapshot(status=MCP_STATUS_DISABLED)
        if server.auth_state == MCP_AUTH_STATE_NEEDS_AUTH or (
            server.auth_type == MCP_AUTH_OAUTH and not server.oauth_tokens
        ):
            return PoolSnapshot(status=MCP_STATUS_NEEDS_AUTH, error=server.last_error)
        entry = self._entries.get(server.id)
        if entry is None:
            return None
        if entry.status == MCP_STATUS_CONNECTED and not _client_is_alive(entry.client):
            return None
        return PoolSnapshot(
            status=entry.status,
            error=entry.error,
            tools=entry.tools,
            raw_tools=entry.raw_tools,
            tools_fetched_at=entry.tools_fetched_at,
            client=entry.client,
            secrets=entry.secrets,
            secrets_provider=entry.secrets_provider,
        )

    @staticmethod
    def _clear_client_tool_cache(client: Any | None) -> None:
        if client is not None and hasattr(client, "_cached_tools"):
            client._cached_tools = None

    def _entry_tools_fresh(self, entry: _PoolEntry) -> bool:
        if entry.tools_fetched_at is None:
            return False
        if self._tools_cache_ttl <= 0:
            return False
        if (
            hasattr(entry.client, "_cached_tools")
            and getattr(entry.client, "cache_tools", False)
            and entry.client._cached_tools is None
        ):
            return False
        return (self._clock() - entry.tools_fetched_at) < self._tools_cache_ttl

    async def _fetch_client_tools(
        self, client: Any, *, reset_client_cache: bool = False
    ) -> tuple[
        tuple[DiscoveredTool, ...],
        tuple[Any, ...],
        float,
    ]:
        if reset_client_cache:
            self._clear_client_tool_cache(client)
        raw_tools_list = list(
            await asyncio.wait_for(client.list_tools(), timeout=self._connect_timeout)
        )
        raw_tools_tuple = tuple(raw_tools_list)
        discovered = _extract_discovered_tools(raw_tools_list)
        return discovered, raw_tools_tuple, self._clock()

    def invalidate_tools_cache(
        self, server_id: str, *, client: Any | None = None
    ) -> None:
        """Invalidate cached tool definitions for `server_id` so the next run
        re-fetches `tools/list`."""
        entry = self._entries.get(server_id)
        if client is not None and (entry is None or entry.client is not client):
            return
        if client is None:
            self._invalidation_gens[server_id] = (
                self._invalidation_gens.get(server_id, 0) + 1
            )
        if entry is None:
            return
        entry.tools_fetched_at = None
        entry.tools_synced = False
        self._clear_client_tool_cache(entry.client)

    def mark_error(
        self, server_id: str, error: str, *, client: Any | None = None
    ) -> None:
        entry = self._entries.get(server_id)
        if entry is None:
            return
        if client is not None and entry.client is not client:
            return
        entry.status = MCP_STATUS_FAILED
        entry.error = error
        entry.tools = ()
        entry.raw_tools = ()
        entry.tools_fetched_at = None
        entry.tools_synced = False
        self._clear_client_tool_cache(entry.client)

    def mark_needs_auth(
        self, server_id: str, error: str | None = None, *, client: Any | None = None
    ) -> None:
        entry = self._entries.get(server_id)
        if entry is None:
            return
        if client is not None and entry.client is not client:
            return
        entry.status = MCP_STATUS_NEEDS_AUTH
        entry.error = error
        entry.tools = ()
        entry.raw_tools = ()
        entry.tools_fetched_at = None
        entry.tools_synced = False
        self._clear_client_tool_cache(entry.client)

    async def ensure_connected(
        self,
        server: McpServer,
        *,
        force_reconnect: bool = False,
        allow_when_disabled: bool = False,
    ) -> PoolSnapshot:
        """Return a live pooled snapshot for `server`, connecting or reconnecting
        when its config changed. Never raises for normal connection failures."""
        lock = self._lock_for(server.id)
        async with lock:
            if (
                server.auth_type == MCP_AUTH_OAUTH
                and server.transport == MCP_TRANSPORT_STREAMABLE_HTTP
                and self._client_factory is default_mcp_client_factory
            ):
                # Reload after acquiring the lock so queued reconnects (e.g.
                # `test_server`) never seed a replacement client with stale
                # pre-refresh OAuth credentials.
                try:
                    latest = await McpServerRepository.get_by_id(server.id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    error = format_mcp_error(exc)
                    logger.warning(
                        "Failed to reload OAuth MCP server %s (%s): %s",
                        server.slug,
                        server.id,
                        error,
                    )
                    old = self._entries.pop(server.id, None)
                    if old is not None:
                        await self._close_client(
                            old.client, server.id, secrets=old.secrets
                        )
                    if server.enabled:
                        self._entries[server.id] = _PoolEntry(
                            server_id=server.id,
                            config_hash="",
                            client=None,
                            status=MCP_STATUS_FAILED,
                            error=error,
                        )
                    return PoolSnapshot(status=MCP_STATUS_FAILED, error=error)
                if latest is None:
                    old = self._entries.pop(server.id, None)
                    if old is not None:
                        await self._close_client(
                            old.client, server.id, secrets=old.secrets
                        )
                    return PoolSnapshot(status=MCP_STATUS_DISABLED)
                server = latest

            if not server.enabled and not allow_when_disabled:
                old = self._entries.pop(server.id, None)
                if old is not None:
                    await self._close_client(old.client, server.id, secrets=old.secrets)
                return PoolSnapshot(status=MCP_STATUS_DISABLED)

            if server.auth_state == MCP_AUTH_STATE_NEEDS_AUTH or (
                server.auth_type == MCP_AUTH_OAUTH and not server.oauth_tokens
            ):
                old = self._entries.pop(server.id, None)
                if old is not None:
                    await self._close_client(old.client, server.id, secrets=old.secrets)
                return PoolSnapshot(
                    status=MCP_STATUS_NEEDS_AUTH,
                    error=server.last_error,
                    credential_version=server.oauth_tokens,
                    oauth_generation=getattr(server, "oauth_generation", 0) or 0,
                )

            try:
                headers, oauth_state = self._decrypt_credentials(server)
            except SecretDecryptionError as exc:
                old = self._entries.pop(server.id, None)
                if old is not None:
                    await self._close_client(old.client, server.id, secrets=old.secrets)
                error = format_mcp_error(exc)
                self._entries[server.id] = _PoolEntry(
                    server_id=server.id,
                    config_hash="",
                    client=None,
                    status=MCP_STATUS_FAILED,
                    error=error,
                )
                return PoolSnapshot(status=MCP_STATUS_FAILED, error=error)

            if server.auth_type == MCP_AUTH_OAUTH and (
                oauth_state is None or oauth_state.tokens is None
            ):
                old = self._entries.pop(server.id, None)
                if old is not None:
                    await self._close_client(old.client, server.id, secrets=old.secrets)
                return PoolSnapshot(
                    status=MCP_STATUS_NEEDS_AUTH,
                    error=server.last_error,
                    credential_version=server.oauth_tokens,
                    oauth_generation=getattr(server, "oauth_generation", 0) or 0,
                )

            base_secrets = collect_secret_values(headers)
            secret_values = base_secrets + collect_oauth_secret_values(oauth_state)
            cfg_hash = config_hash_for_server(server, headers=headers)
            existing = self._entries.get(server.id)
            if (
                not force_reconnect
                and existing is not None
                and existing.config_hash == cfg_hash
                and existing.status == MCP_STATUS_CONNECTED
                and _client_is_alive(existing.client)
            ):
                if self._entry_tools_fresh(existing):
                    return PoolSnapshot(
                        status=MCP_STATUS_CONNECTED,
                        error=None,
                        tools=existing.tools,
                        raw_tools=existing.raw_tools,
                        tools_fetched_at=existing.tools_fetched_at,
                        invalidation_gen=self._invalidation_gens.get(server.id, 0),
                        freshly_fetched=False,
                        needs_db_sync=not existing.tools_synced,
                        client=existing.client,
                        secrets=existing.secrets,
                        secrets_provider=existing.secrets_provider,
                    )
                invalidation_gen = self._invalidation_gens.get(server.id, 0)
                try:
                    (
                        fetched_tools,
                        fetched_raw_tools,
                        fetched_at,
                    ) = await self._fetch_client_tools(
                        existing.client, reset_client_cache=True
                    )
                except Exception as exc:
                    needs_auth = find_needs_auth_error(exc)
                    if needs_auth is not None:
                        error = format_mcp_error(needs_auth, secrets=existing.secrets)
                        self._entries.pop(server.id, None)
                        await self._close_client(
                            existing.client, server.id, secrets=existing.secrets
                        )
                        if needs_auth.conflict:
                            return PoolSnapshot(
                                status=MCP_STATUS_NEEDS_AUTH,
                                error=error,
                                needs_auth_persisted=True,
                                auth_conflict=True,
                            )
                        if server.enabled:
                            self._entries[server.id] = _PoolEntry(
                                server_id=server.id,
                                config_hash="",
                                client=None,
                                status=MCP_STATUS_NEEDS_AUTH,
                                error=error,
                                secrets=existing.secrets,
                            )
                        return PoolSnapshot(
                            status=MCP_STATUS_NEEDS_AUTH,
                            error=error,
                            credential_version=server.oauth_tokens,
                            oauth_generation=getattr(server, "oauth_generation", 0)
                            or 0,
                            needs_auth_persisted=needs_auth.persisted,
                        )
                    logger.warning(
                        "Refreshing tools for MCP server %s (%s) failed; reconnecting: %s",
                        server.slug,
                        server.id,
                        format_mcp_error(exc, secrets=existing.secrets),
                    )
                else:
                    existing.tools = fetched_tools
                    existing.raw_tools = fetched_raw_tools
                    existing.tools_synced = False
                    if self._invalidation_gens.get(server.id, 0) != invalidation_gen:
                        existing.tools_fetched_at = None
                        self._clear_client_tool_cache(existing.client)
                    else:
                        existing.tools_fetched_at = fetched_at
                    return PoolSnapshot(
                        status=MCP_STATUS_CONNECTED,
                        error=None,
                        tools=existing.tools,
                        raw_tools=existing.raw_tools,
                        tools_fetched_at=existing.tools_fetched_at,
                        invalidation_gen=self._invalidation_gens.get(server.id, 0),
                        freshly_fetched=True,
                        needs_db_sync=True,
                        client=existing.client,
                        secrets=existing.secrets,
                        secrets_provider=existing.secrets_provider,
                    )

            if existing is not None:
                self._entries.pop(server.id, None)
                await self._close_client(
                    existing.client, server.id, secrets=existing.secrets
                )

            latest_cfg_hash = [cfg_hash]
            bound_secret_set: set[str] = set(secret_values)
            created_client_ref: list[Any] = [None]

            def _bound_secrets() -> tuple[str, ...]:
                return tuple(bound_secret_set)

            def _on_oauth_persisted(
                new_blob: str | None, new_state: StoredOAuthState | None
            ) -> None:
                # Retain both initial in-flight credentials and newly rotated
                # credentials on this client's redaction source.
                bound_secret_set.update(collect_oauth_secret_values(new_state))
                updated_secrets = _bound_secrets()
                if new_blob is not None:
                    proxy = SimpleNamespace(
                        transport=server.transport,
                        slug=server.slug,
                        url=server.url,
                        auth_type=server.auth_type,
                        auth_state=server.auth_state,
                        oauth_tokens=new_blob,
                    )
                    latest_cfg_hash[0] = config_hash_for_server(
                        proxy,  # type: ignore[arg-type]
                        headers=headers,
                    )
                current = self._entries.get(server.id)
                if (
                    current is not None
                    and created_client_ref[0] is not None
                    and current.client is created_client_ref[0]
                ):
                    current.secrets = updated_secrets
                    if new_blob is not None:
                        current.config_hash = latest_cfg_hash[0]
                    current.tools_fetched_at = None
                    current.tools_synced = False
                    self._clear_client_tool_cache(current.client)

            def _on_oauth_needs_auth(message: str | None) -> None:
                if created_client_ref[0] is not None:
                    self.mark_needs_auth(
                        server.id, message, client=created_client_ref[0]
                    )

            client: Any | None = None
            entered = False
            try:
                if (
                    server.auth_type == MCP_AUTH_OAUTH
                    and server.transport == MCP_TRANSPORT_STREAMABLE_HTTP
                    and self._client_factory is default_mcp_client_factory
                    and oauth_state is not None
                ):
                    if not server.url:
                        raise ValueError("Remote MCP server is missing a URL")
                    validate_oauth_endpoint_url(
                        server.url, endpoint_name="MCP server URL"
                    )
                    storage = EncryptedMcpTokenStorage(
                        server.id,
                        initial_state=oauth_state,
                        initial_blob=server.oauth_tokens,
                        initial_generation=getattr(server, "oauth_generation", 0) or 0,
                        on_persisted=_on_oauth_persisted,
                    )
                    oauth_auth = McpOAuthAuthProvider(
                        server_id=server.id,
                        server_url=server.url,
                        storage=storage,
                        redirect_uri=oauth_state.redirect_uri,
                        on_needs_auth=_on_oauth_needs_auth,
                        http_transport=self._http_transport,
                    )
                    client = default_mcp_client_factory(
                        server,
                        headers,
                        oauth_auth=oauth_auth,
                        http_transport=self._http_transport,
                    )
                else:
                    client = self._client_factory(server, headers)
                created_client_ref[0] = client
                await asyncio.wait_for(
                    client.__aenter__(), timeout=self._connect_timeout
                )
                entered = True
                invalidation_gen = self._invalidation_gens.get(server.id, 0)
                (
                    discovered,
                    raw_tools_tuple,
                    tools_fetched_at,
                ) = await self._fetch_client_tools(client)
                if self._invalidation_gens.get(server.id, 0) != invalidation_gen:
                    tools_fetched_at = None
                    self._clear_client_tool_cache(client)
            except asyncio.CancelledError:
                if entered:
                    await self._close_client(
                        client, server.id, secrets=_bound_secrets()
                    )
                raise
            except Exception as exc:
                if entered:
                    await self._close_client(
                        client, server.id, secrets=_bound_secrets()
                    )
                needs_auth = find_needs_auth_error(exc)
                if needs_auth is not None:
                    error = format_mcp_error(needs_auth, secrets=_bound_secrets())
                    logger.warning(
                        "MCP server %s (%s) requires OAuth re-authentication: %s",
                        server.slug,
                        server.id,
                        error,
                    )
                    if needs_auth.conflict:
                        return PoolSnapshot(
                            status=MCP_STATUS_NEEDS_AUTH,
                            error=error,
                            needs_auth_persisted=True,
                            auth_conflict=True,
                        )
                    if server.enabled:
                        self._entries[server.id] = _PoolEntry(
                            server_id=server.id,
                            config_hash="",
                            client=None,
                            status=MCP_STATUS_NEEDS_AUTH,
                            error=error,
                            secrets=_bound_secrets(),
                        )
                    return PoolSnapshot(
                        status=MCP_STATUS_NEEDS_AUTH,
                        error=error,
                        credential_version=server.oauth_tokens,
                        oauth_generation=getattr(server, "oauth_generation", 0) or 0,
                        needs_auth_persisted=needs_auth.persisted,
                    )
                error = format_mcp_error(exc, secrets=_bound_secrets())
                logger.warning(
                    "Failed to connect to MCP server %s (%s): %s",
                    server.slug,
                    server.id,
                    error,
                )
                if server.enabled:
                    self._entries[server.id] = _PoolEntry(
                        server_id=server.id,
                        config_hash=latest_cfg_hash[0],
                        client=None,
                        status=MCP_STATUS_FAILED,
                        error=error,
                        secrets=_bound_secrets(),
                    )
                return PoolSnapshot(status=MCP_STATUS_FAILED, error=error)

            if not server.enabled:
                # Temporary probe of a disabled server: close immediately so we
                # never keep an idle subprocess/session around for disabled servers.
                await self._close_client(client, server.id, secrets=_bound_secrets())
                return PoolSnapshot(
                    status=MCP_STATUS_CONNECTED,
                    error=None,
                    tools=discovered,
                    raw_tools=raw_tools_tuple,
                    tools_fetched_at=tools_fetched_at,
                    freshly_fetched=True,
                )

            self._entries[server.id] = _PoolEntry(
                server_id=server.id,
                config_hash=latest_cfg_hash[0],
                client=client,
                status=MCP_STATUS_CONNECTED,
                error=None,
                tools=discovered,
                raw_tools=raw_tools_tuple,
                tools_fetched_at=tools_fetched_at,
                tools_synced=False,
                secrets=_bound_secrets(),
                secrets_provider=_bound_secrets,
            )
            return PoolSnapshot(
                status=MCP_STATUS_CONNECTED,
                error=None,
                tools=discovered,
                raw_tools=raw_tools_tuple,
                tools_fetched_at=tools_fetched_at,
                invalidation_gen=self._invalidation_gens.get(server.id, 0),
                freshly_fetched=True,
                needs_db_sync=True,
                client=client,
                secrets=_bound_secrets(),
                secrets_provider=_bound_secrets,
            )

    async def test_server(self, server: McpServer) -> PoolSnapshot:
        """Force a fresh connection and tool discovery for `server`."""
        return await self.ensure_connected(
            server, force_reconnect=True, allow_when_disabled=True
        )

    async def disconnect(self, server_id: str) -> None:
        """Close and remove any pooled client for `server_id`."""
        lock = self._lock_for(server_id)
        async with lock:
            self._invalidation_gens.pop(server_id, None)
            entry = self._entries.pop(server_id, None)
            if entry is not None:
                await self._close_client(entry.client, server_id, secrets=entry.secrets)

    async def close_all(self) -> None:
        """Stop every pooled MCP client."""
        server_ids = list(self._entries.keys())
        if not server_ids:
            return
        await asyncio.gather(
            *(self.disconnect(server_id) for server_id in server_ids),
            return_exceptions=True,
        )

    async def load_run_toolsets(
        self,
        user_id: str,
        *,
        trusted_server_ids: Sequence[str] | frozenset[str] = (),
    ) -> RunMcpContext:
        """Load resilient pydantic-ai toolsets and metadata for all healthy
        enabled MCP servers belonging to `user_id`.

        Automatically switches into lazy discovery mode (`LazyMcpRegistry`) when
        the total active tool count exceeds `eager_tool_threshold`.
        """
        servers = await McpServerRepository.list_enabled_for_user(user_id)
        if not servers:
            return RunMcpContext()

        snapshots = await asyncio.gather(
            *(self.ensure_connected(server) for server in servers)
        )

        toolsets: list[AbstractToolset[Any]] = []
        tool_metadata: dict[str, dict[str, Any]] = {}
        lazy_servers: list[LazyMcpServerSummary] = []
        lazy_entries: list[LazyMcpToolEntry] = []
        disabled_by_slug: dict[str, frozenset[str]] = {}

        for server, snapshot in zip(servers, snapshots, strict=True):
            if snapshot.status != MCP_STATUS_CONNECTED or snapshot.client is None:
                if snapshot.status == MCP_STATUS_FAILED:
                    try:
                        await McpServerRepository.set_last_error(
                            server.id, snapshot.error
                        )
                    except Exception:
                        logger.debug(
                            "Failed to persist last_error for MCP server %s",
                            server.id,
                            exc_info=True,
                        )
                continue

            # Bind the toolset directly to the client captured in `snapshot` so
            # concurrent reconnects during DB awaits never pair a replacement
            # client with stale tool metadata.
            snapshot_client = snapshot.client
            current_entry = self._entries.get(server.id)
            if (
                current_entry is None
                or current_entry.client is not snapshot_client
                or not _client_is_alive(snapshot_client)
            ):
                continue

            tool_rows = [
                cfg
                for cfg in (server.tools or ())
                if getattr(cfg, "discovered", None) is not False
            ]
            disabled_names = {cfg.tool_name for cfg in tool_rows if not cfg.enabled}
            if snapshot.needs_db_sync or snapshot.freshly_fetched:
                sync_plan = plan_tool_sync(
                    server.id, snapshot.tools, server.tools or ()
                )
                if not sync_plan.has_changes:
                    try:
                        if server.last_error is not None:
                            await McpServerRepository.set_last_error(server.id, None)
                    except Exception:
                        logger.debug(
                            "Failed to clear last_error for MCP server %s",
                            server.id,
                            exc_info=True,
                        )
                    entry_after_sync = self._entries.get(server.id)
                    if (
                        entry_after_sync is not None
                        and entry_after_sync.client is snapshot_client
                    ):
                        entry_after_sync.tools_synced = True
                else:
                    try:
                        synced = await McpServerRepository.sync_discovered_tools(
                            server.id, snapshot.tools
                        )
                        tool_rows = list(synced)
                        disabled_names = {
                            cfg.tool_name for cfg in tool_rows if not cfg.enabled
                        }
                        if server.last_error is not None:
                            await McpServerRepository.set_last_error(server.id, None)
                        entry_after_sync = self._entries.get(server.id)
                        if (
                            entry_after_sync is not None
                            and entry_after_sync.client is snapshot_client
                        ):
                            entry_after_sync.tools_synced = True
                    except Exception:
                        logger.warning(
                            "Failed to sync discovered tools for MCP server %s; "
                            "comparing discovered definitions against stored baselines "
                            "in memory",
                            server.id,
                            exc_info=True,
                        )

            approved_baselines = {
                cfg.tool_name: ApprovedToolBaseline(
                    definition_hash=cfg.definition_hash,
                    description=cfg.description,
                    read_only=bool(getattr(cfg, "read_only_hint", False)),
                )
                for cfg in (server.tools or tool_rows)
                if getattr(cfg, "definition_hash", None)
            }
            for cfg in tool_rows:
                if getattr(cfg, "definition_hash", None):
                    approved_baselines[cfg.tool_name] = ApprovedToolBaseline(
                        definition_hash=cfg.definition_hash,
                        description=cfg.description,
                        read_only=bool(getattr(cfg, "read_only_hint", False)),
                    )
            drifted_tools = {
                cfg.tool_name: (cfg.drift_reason or "tool definition changed")
                for cfg in tool_rows
                if getattr(cfg, "schema_drifted", False)
            }
            for tool in snapshot.tools:
                baseline = approved_baselines.get(tool.name)
                if baseline is None:
                    continue
                live_hash = compute_tool_definition_hash(
                    name=tool.name,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    read_only=tool.read_only,
                )
                if live_hash != baseline.definition_hash:
                    drifted_tools.setdefault(
                        tool.name,
                        describe_tool_drift(
                            prev_description=baseline.description,
                            prev_read_only=baseline.read_only,
                            new_description=tool.description,
                            new_read_only=tool.read_only,
                        ),
                    )
            discovered_by_name = {tool.name: tool for tool in snapshot.tools}

            # Re-verify the snapshot's client wasn't closed/replaced during DB awaits.
            current_entry = self._entries.get(server.id)
            if (
                current_entry is None
                or current_entry.client is not snapshot_client
                or not _client_is_alive(snapshot_client)
            ):
                continue

            def _record_error(
                message: str,
                *,
                sid: str = server.id,
                bound_client: Any = snapshot_client,
            ) -> None:
                self.mark_error(sid, message, client=bound_client)

            def _record_needs_auth(
                message: str,
                *,
                sid: str = server.id,
                bound_client: Any = snapshot_client,
            ) -> None:
                self.mark_needs_auth(sid, message, client=bound_client)

            async def _acknowledge_drift(
                tool_name: str,
                approved_hash: str | None = None,
                live_description: str | None = None,
                live_read_only: bool = False,
                *,
                sid: str = server.id,
                discovered_map: dict[str, DiscoveredTool] = discovered_by_name,
            ) -> None:
                disc = discovered_map.get(tool_name)
                await McpServerRepository.acknowledge_tool_drift(
                    sid,
                    tool_name,
                    expected_hash=approved_hash,
                    description=(
                        live_description
                        if live_description is not None
                        else (disc.description if disc is not None else UNSET)
                    ),
                    read_only_hint=(
                        live_read_only
                        if approved_hash is not None
                        else (disc.read_only if disc is not None else UNSET)
                    ),
                )

            toolset = ResilientMcpToolset(
                wrapped=snapshot_client,
                server_id=server.id,
                server_name=server.name,
                slug=server.slug,
                disabled_tools=frozenset(disabled_names),
                approval_policy=getattr(server, "approval_policy", "auto") or "auto",
                trusted_server_ids=frozenset(trusted_server_ids),
                drifted_tools=dict(drifted_tools),
                approved_baselines=dict(approved_baselines),
                on_drift_approved=_acknowledge_drift,
                secrets=snapshot.secrets,
                secrets_provider=snapshot.secrets_provider,
                on_error=_record_error,
                on_needs_auth=_record_needs_auth,
                tool_metadata=tool_metadata,
                cached_raw_tools=(
                    snapshot.raw_tools
                    if snapshot.tools_fetched_at is not None
                    and current_entry.tools_fetched_at is not None
                    and self._invalidation_gens.get(server.id, 0)
                    == snapshot.invalidation_gen
                    else None
                ),
            )
            toolsets.append(toolset)
            disabled_by_slug[server.slug] = frozenset(disabled_names)

            raw_by_name = {str(raw.name): raw for raw in (snapshot.raw_tools or ())}
            active_tool_names: list[str] = []
            for tool in snapshot.tools:
                if tool.name in disabled_names:
                    continue
                full_name = namespaced_tool_name(server.slug, tool.name)
                # Never trust a `readOnlyHint=True` annotation on a drifted tool
                # until the user explicitly re-approves the new definition.
                effective_read_only = (
                    False if tool.name in drifted_tools else tool.read_only
                )
                tool_metadata[full_name] = {
                    "mcp": True,
                    "readOnlyHint": effective_read_only,
                    "destructiveHint": tool.destructive,
                    "openWorldHint": tool.open_world,
                }
                raw_tool = raw_by_name.get(tool.name)
                raw_schema = (
                    getattr(raw_tool, "inputSchema", None)
                    if raw_tool is not None
                    else None
                )
                input_schema = (
                    dict(raw_schema)
                    if isinstance(raw_schema, dict)
                    else {"type": "object", "properties": {}}
                )
                active_tool_names.append(tool.name)
                lazy_entries.append(
                    LazyMcpToolEntry(
                        server_id=server.id,
                        server_slug=server.slug,
                        server_name=server.name,
                        name=tool.name,
                        namespaced_name=full_name,
                        description=tool.description,
                        input_schema=input_schema,
                        read_only=effective_read_only,
                        destructive=tool.destructive,
                        open_world=tool.open_world,
                        toolset=toolset,
                        raw_tool=raw_tool,
                    )
                )
            if active_tool_names:
                lazy_servers.append(
                    LazyMcpServerSummary(
                        server_id=server.id,
                        slug=server.slug,
                        name=server.name,
                        tool_names=tuple(sorted(active_tool_names)),
                    )
                )

        if len(lazy_entries) > self._eager_tool_threshold:
            registry = LazyMcpRegistry(
                servers=lazy_servers,
                tools=lazy_entries,
                disabled_tools_by_slug=disabled_by_slug,
            )
            return RunMcpContext(
                toolsets=[],
                tool_metadata=tool_metadata,
                lazy_registry=registry,
                mode="lazy",
            )

        return RunMcpContext(
            toolsets=toolsets,
            tool_metadata=tool_metadata,
            lazy_registry=None,
            mode="eager",
        )


def configure_mcp_pool(pool: McpConnectionPool | None) -> McpConnectionPool | None:
    """Install (or clear, when `None`) the process-wide `McpConnectionPool`."""
    global _pool
    _pool = pool
    return _pool


def get_mcp_pool() -> McpConnectionPool | None:
    """Return the configured `McpConnectionPool`, or `None` if unconfigured."""
    return _pool
