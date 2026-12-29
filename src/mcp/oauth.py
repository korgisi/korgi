"""MCP OAuth 2.0 client implementation (RFC 9728, RFC 8414, RFC 7591, PKCE, RFC 7009).

Handles metadata discovery, dynamic client registration, authorization URL
construction, authorization-code exchange, automatic runtime token refresh via
a subclass of the MCP SDK's `OAuthClientProvider`, and token revocation.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import logging
import secrets
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, NoReturn
from urllib.parse import (
    parse_qsl,
    quote,
    urlencode,
    urljoin,
    urlparse,
    urlsplit,
    urlunsplit,
)

import httpx
from pydantic import AnyHttpUrl, AnyUrl, TypeAdapter, ValidationError

from mcp.client.auth import (
    OAuthClientProvider,
    OAuthRegistrationError,
    OAuthTokenError,
    PKCEParameters,
)
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_client_registration_request,
    create_oauth_metadata_request,
    extract_field_from_www_auth,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
    get_client_metadata_scopes,
    handle_auth_metadata_response,
    handle_protected_resource_response,
    handle_registration_response,
    handle_token_response_scopes,
)
from mcp.client.streamable_http import MCP_PROTOCOL_VERSION
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)
from mcp.shared.auth_utils import (
    calculate_token_expiry,
    check_resource_allowed,
    resource_url_from_server_url,
)
from mcp.types import LATEST_PROTOCOL_VERSION
from src.core.urls import (
    DEFAULT_MCP_OAUTH_CLIENT_URI,
    DEFAULT_MCP_OAUTH_LOGO_URI,
    validate_https_metadata_url,
)
from src.domain.mcp_server.models import UNSET
from src.mcp.helpers import format_mcp_error, scrub_secrets
from src.mcp.oauth_storage import (
    EncryptedMcpTokenStorage,
    OAuthTokenStorageError,
    StoredOAuthState,
    collect_oauth_secret_values,
)

logger = logging.getLogger(__name__)

APP_OAUTH_REDIRECT_SCHEME = "korgi://mcp-auth"
OAUTH_CALLBACK_PATH = "/api/v1/mcp-oauth/callback"
OAUTH_CLIENT_NAME = "Korgi"
PENDING_FLOW_TTL_SECONDS = 600.0
MAX_PENDING_FLOWS = 100
TOKEN_REFRESH_LEEWAY_SECONDS = 30.0
OAUTH_HTTP_TIMEOUT_SECONDS = 15.0
OAUTH_REVOKE_TIMEOUT_SECONDS = 5.0
_MAX_REDIRECT_ERROR_DESC_LEN = 250
_PERMANENT_REFRESH_ERRORS = frozenset(
    {"invalid_grant", "unauthorized_client", "invalid_client", "access_denied"}
)
_ANY_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)


class McpOAuthError(Exception):
    """Base error for MCP OAuth operations."""


class McpOAuthNeedsAuthError(McpOAuthError):
    """Raised when stored OAuth credentials are missing, expired, or permanently rejected."""

    def __init__(
        self,
        message: str,
        *,
        conflict: bool = False,
        persisted: bool = False,
    ) -> None:
        super().__init__(message)
        self.conflict = conflict
        self.persisted = persisted


class McpOAuthTransientError(McpOAuthError):
    """Raised when an OAuth token refresh fails transiently (credentials preserved)."""


class McpOAuthDiscoveryError(McpOAuthError):
    """Raised when OAuth protected-resource or authorization-server discovery fails."""


class McpOAuthRegistrationError(McpOAuthError):
    """Raised when dynamic client registration fails or is unsupported."""

    def __init__(self, message: str, *, unsupported_dcr: bool = False) -> None:
        super().__init__(message)
        self.unsupported_dcr = unsupported_dcr


class McpOAuthExchangeError(McpOAuthError):
    """Raised when exchanging an authorization code for tokens fails."""


@dataclass(frozen=True)
class PendingOAuthFlow:
    state: str
    server_id: str
    user_id: str
    server_url: str
    redirect_uri: str
    code_verifier: str
    client_info: OAuthClientInformationFull
    oauth_metadata: OAuthMetadata | None
    protected_resource_metadata: ProtectedResourceMetadata | None
    auth_server_url: str | None
    resource_url: str
    include_resource: bool
    created_at: float
    expires_at: float
    auth_generation: int = 0
    client_registration: Literal["dcr", "manual"] | None = None


@dataclass(frozen=True)
class StartedOAuthFlow:
    authorization_url: str
    callback_url: str
    expires_at: datetime


def find_needs_auth_error(exc: BaseException) -> McpOAuthNeedsAuthError | None:
    """Locate a `McpOAuthNeedsAuthError` inside an exception chain or `ExceptionGroup`."""
    visited: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        if isinstance(current, McpOAuthNeedsAuthError):
            return current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return None


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_oauth_endpoint_url(url: str, *, endpoint_name: str) -> str:
    """Require HTTPS for OAuth-protected and credential-bearing endpoints (HTTP only on loopback)."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname
    if not hostname:
        raise McpOAuthError(f"Invalid OAuth {endpoint_name} URL: missing hostname")
    if scheme == "https":
        return url
    if scheme == "http" and _is_loopback_host(hostname):
        return url
    raise McpOAuthError(
        f"OAuth {endpoint_name} must use https:// (http:// is allowed only for loopback hosts)"
    )


class _BorrowedAsyncTransport(httpx.AsyncBaseTransport):
    """Wraps a caller-owned `httpx.AsyncBaseTransport` without closing it on client exit."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        return None


def _is_valid_host(value: str) -> bool:
    if not value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return False
    if "/" in value or "@" in value or "\\" in value:
        return False
    try:
        parsed = urlparse(f"https://{value}")
        _ = parsed.port
    except ValueError:
        return False
    return bool(parsed.hostname)


def _normalize_issuer_url(url: object) -> str | None:
    try:
        validated = _ANY_HTTP_URL_ADAPTER.validate_python(str(url))
    except ValidationError:
        return None
    return str(validated).rstrip("/")


def _issuer_matches(discovered_issuer: object, expected_issuer: str) -> bool:
    """Compare RFC 8414 `issuer` against the discovery issuer after SDK URL normalization."""
    norm_discovered = _normalize_issuer_url(discovered_issuer)
    norm_expected = _normalize_issuer_url(expected_issuer)
    if norm_discovered is None or norm_expected is None:
        return False
    return norm_discovered == norm_expected


def _oauth_request_timeout_extensions(
    timeout: float = OAUTH_HTTP_TIMEOUT_SECONDS,
) -> dict[str, object]:
    return {"timeout": httpx.Timeout(timeout).as_dict()}


def _with_oauth_timeout(
    request: httpx.Request, timeout: float = OAUTH_HTTP_TIMEOUT_SECONDS
) -> httpx.Request:
    request.extensions["timeout"] = httpx.Timeout(timeout).as_dict()
    return request


def _parse_oauth_error_code(body: bytes) -> str | None:
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return payload["error"].strip().lower() or None
    return None


def resolve_oauth_callback_url(
    public_url: str | None,
    *,
    request_base_url: str,
    forwarded_proto: str | None = None,
    forwarded_host: str | None = None,
) -> str:
    """Build the public `/api/v1/mcp-oauth/callback` URL for an OAuth flow.

    Prefers `PUBLIC_URL` when configured; otherwise derives the origin from the
    incoming request (honoring valid `X-Forwarded-Proto` / `X-Forwarded-Host`).
    """
    if public_url:
        return f"{public_url.rstrip('/')}{OAUTH_CALLBACK_PATH}"

    parsed = urlparse(request_base_url)
    scheme = parsed.scheme if parsed.scheme in ("http", "https") else "https"
    host = parsed.netloc

    if forwarded_proto:
        candidate_proto = forwarded_proto.split(",")[0].strip().lower()
        if candidate_proto in ("http", "https"):
            scheme = candidate_proto
    if forwarded_host:
        candidate_host = forwarded_host.split(",")[0].strip()
        if _is_valid_host(candidate_host):
            host = candidate_host

    base_path = parsed.path.rstrip("/")
    return f"{scheme}://{host}{base_path}{OAUTH_CALLBACK_PATH}"


def build_app_auth_redirect_url(
    *,
    status: Literal["success", "error"],
    server_id: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
) -> str:
    """Build the `korgi://mcp-auth?...` redirect URL that closes the iOS auth sheet."""
    params: dict[str, str] = {"status": status}
    if server_id:
        params["serverId"] = server_id
    if error:
        params["error"] = error
    if error_description:
        params["errorDescription"] = error_description[:_MAX_REDIRECT_ERROR_DESC_LEN]
    return f"{APP_OAUTH_REDIRECT_SCHEME}?{urlencode(params)}"


def _append_query_params(url: str, params: Mapping[str, str]) -> str:
    parts = urlsplit(url)
    merged = list(parse_qsl(parts.query, keep_blank_values=True))
    merged.extend(params.items())
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(merged), parts.fragment)
    )


def _authorization_base_url(server_url: str) -> str:
    parsed = urlparse(server_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _prepare_client_auth(
    client_info: OAuthClientInformationFull,
    data: dict[str, str],
    headers: dict[str, str],
    *,
    preferred_methods: list[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Apply RFC 6749 client authentication to token or revocation form data."""
    auth_method = client_info.token_endpoint_auth_method
    if preferred_methods and auth_method not in preferred_methods:
        if client_info.client_secret:
            if "client_secret_basic" in preferred_methods:
                auth_method = "client_secret_basic"
            elif "client_secret_post" in preferred_methods:
                auth_method = "client_secret_post"
        elif "none" in preferred_methods:
            auth_method = "none"

    if (
        auth_method == "client_secret_basic"
        and client_info.client_id
        and client_info.client_secret
    ):
        encoded_id = quote(client_info.client_id, safe="")
        encoded_secret = quote(client_info.client_secret, safe="")
        creds = base64.b64encode(f"{encoded_id}:{encoded_secret}".encode()).decode()
        headers["Authorization"] = f"Basic {creds}"
        data = {k: v for k, v in data.items() if k != "client_secret"}
    elif auth_method == "client_secret_post" and client_info.client_secret:
        data["client_secret"] = client_info.client_secret
    return data, headers


def _select_dcr_auth_method(
    oauth_metadata: OAuthMetadata | None,
) -> Literal["none", "client_secret_post", "client_secret_basic"] | None:
    supported = (
        oauth_metadata.token_endpoint_auth_methods_supported
        if oauth_metadata is not None
        else None
    )
    if not supported:
        return "none"
    if "none" in supported:
        return "none"
    if "client_secret_post" in supported:
        return "client_secret_post"
    if "client_secret_basic" in supported:
        return "client_secret_basic"
    return None


def _normalize_metadata_url(url: object) -> str | None:
    try:
        validated = _ANY_HTTP_URL_ADAPTER.validate_python(str(url))
    except ValidationError:
        return None
    # AnyHttpUrl normalizes scheme/host casing and empty root path "" -> "/"
    # while preserving nonempty paths (e.g. /logo vs /logo/) and query strings.
    return str(validated)


def _metadata_url_matches(stored_url: object, expected_url: str | None) -> bool:
    if stored_url is None and expected_url is None:
        return True
    if stored_url is None or expected_url is None:
        return False
    norm_stored = _normalize_metadata_url(stored_url)
    norm_expected = _normalize_metadata_url(expected_url)
    if norm_stored is None or norm_expected is None:
        return str(stored_url) == expected_url
    return norm_stored == norm_expected


def _is_dynamically_registered_client(existing: StoredOAuthState) -> bool:
    if existing.client_registration == "manual":
        return False
    if existing.client_registration == "dcr":
        return True
    # Legacy states stored before `client_registration` was tracked: infer
    # provenance strictly from saved registration evidence on the state itself
    # rather than current discovery metadata, so a temporary loss of DCR
    # support cannot misclassify a legacy DCR client as manual.
    if (
        existing.oauth_metadata is not None
        and existing.oauth_metadata.registration_endpoint is None
    ):
        return False
    info = existing.client_info
    return not (
        info is not None
        and info.client_name is None
        and info.client_id_issued_at is None
        and info.logo_uri is None
        and info.client_uri is None
    )


def _can_reuse_client_info(
    existing: StoredOAuthState | None,
    *,
    server_url: str,
    redirect_uri: str,
    auth_server_url: str | None,
    oauth_metadata: OAuthMetadata | None,
    logo_uri: str | None = DEFAULT_MCP_OAUTH_LOGO_URI,
    client_uri: str | None = DEFAULT_MCP_OAUTH_CLIENT_URI,
) -> OAuthClientInformationFull | None:
    if existing is None or existing.client_info is None:
        return None
    info = existing.client_info
    if not info.client_id:
        return None
    if existing.redirect_uri and existing.redirect_uri != redirect_uri:
        return None
    if info.redirect_uris and all(str(u) != redirect_uri for u in info.redirect_uris):
        return None
    expected_issuer = auth_server_url or _authorization_base_url(server_url)
    if info.issuer is not None and not _issuer_matches(info.issuer, expected_issuer):
        return None
    if existing.auth_server_url is not None and not _issuer_matches(
        existing.auth_server_url, expected_issuer
    ):
        return None
    if existing.oauth_metadata is not None and not _issuer_matches(
        existing.oauth_metadata.issuer, expected_issuer
    ):
        return None
    if (
        existing.auth_server_url is None
        and existing.oauth_metadata is None
        and info.issuer is None
        and not _issuer_matches(_authorization_base_url(server_url), expected_issuer)
    ):
        return None
    expires_at = info.client_secret_expires_at
    if expires_at is not None and expires_at > 0 and expires_at <= time.time() + 60:
        return None
    if _is_dynamically_registered_client(existing):
        if not _metadata_url_matches(info.logo_uri, logo_uri):
            return None
        if not _metadata_url_matches(info.client_uri, client_uri):
            return None
    return info


async def _revoke_tokens_upstream(
    state: StoredOAuthState | None,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> bool:
    """Best-effort RFC 7009 token revocation when a revocation endpoint is advertised.

    Never follows redirects and requires HTTPS (or loopback HTTP).
    """
    if (
        state is None
        or state.tokens is None
        or state.oauth_metadata is None
        or state.oauth_metadata.revocation_endpoint is None
    ):
        return False

    revocation_url = str(state.oauth_metadata.revocation_endpoint)
    try:
        validate_oauth_endpoint_url(revocation_url, endpoint_name="revocation endpoint")
    except McpOAuthError as exc:
        logger.warning("Skipping OAuth token revocation: %s", exc)
        return False

    secrets_to_scrub = collect_oauth_secret_values(state)
    tokens_to_revoke: list[tuple[str, str]] = []
    if state.tokens.refresh_token:
        tokens_to_revoke.append((state.tokens.refresh_token, "refresh_token"))
    if state.tokens.access_token:
        tokens_to_revoke.append((state.tokens.access_token, "access_token"))
    if not tokens_to_revoke:
        return False

    transport = (
        _BorrowedAsyncTransport(http_transport) if http_transport is not None else None
    )
    revoked_any = False
    async with httpx.AsyncClient(
        timeout=OAUTH_REVOKE_TIMEOUT_SECONDS,
        transport=transport,
        follow_redirects=False,
    ) as client:
        for token_value, hint in tokens_to_revoke:
            data: dict[str, str] = {
                "token": token_value,
                "token_type_hint": hint,
            }
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            if state.client_info is not None:
                if state.client_info.client_id:
                    data["client_id"] = state.client_info.client_id
                data, headers = _prepare_client_auth(
                    state.client_info,
                    data,
                    headers,
                    preferred_methods=state.oauth_metadata.revocation_endpoint_auth_methods_supported,
                )
            try:
                resp = await client.post(revocation_url, data=data, headers=headers)
                if 200 <= resp.status_code < 300:
                    revoked_any = True
                else:
                    logger.warning(
                        "OAuth token revocation (%s) returned HTTP %s",
                        hint,
                        resp.status_code,
                    )
            except httpx.HTTPError as exc:
                logger.warning(
                    "OAuth token revocation (%s) failed: %s",
                    hint,
                    format_mcp_error(exc, secrets=secrets_to_scrub),
                )
    return revoked_any


class McpOAuthAuthProvider(OAuthClientProvider):
    """Runtime `httpx.Auth` built on the MCP SDK's `OAuthClientProvider`.

    Loads encrypted tokens, client registration, and discovered metadata from
    `EncryptedMcpTokenStorage`, refreshes expiring or rejected tokens
    automatically, preserves credentials on transient refresh failures (e.g.
    HTTP 503 or timeouts), and marks the server `needs_auth` when the refresh
    token is permanently rejected instead of blocking on a browser redirect.
    """

    def __init__(
        self,
        *,
        server_id: str,
        server_url: str,
        storage: EncryptedMcpTokenStorage,
        redirect_uri: str | None = None,
        on_needs_auth: Callable[[str | None], None] | None = None,
        refresh_leeway_seconds: float = TOKEN_REFRESH_LEEWAY_SECONDS,
        oauth_timeout_seconds: float = OAUTH_HTTP_TIMEOUT_SECONDS,
        http_transport: httpx.AsyncBaseTransport | None = None,
        logo_uri: str | None = DEFAULT_MCP_OAUTH_LOGO_URI,
        client_uri: str | None = DEFAULT_MCP_OAUTH_CLIENT_URI,
    ) -> None:
        self._server_id = server_id
        self._encrypted_storage = storage
        self._on_needs_auth = on_needs_auth
        self._refresh_leeway_seconds = refresh_leeway_seconds
        self._oauth_timeout_seconds = oauth_timeout_seconds
        self._http_transport = http_transport
        self._include_resource = False
        self._token_endpoint: str | None = None
        self._needs_auth_reported = False
        self._needs_auth_event = asyncio.Event()
        self._needs_auth_error: McpOAuthNeedsAuthError | None = None
        self._failure_waiters: set[asyncio.Future[BaseException]] = set()
        validated_logo_uri = (
            validate_https_metadata_url(logo_uri, field_name="MCP_OAUTH_LOGO_URI")
            if logo_uri is not None
            else None
        )
        validated_client_uri = (
            validate_https_metadata_url(client_uri, field_name="MCP_OAUTH_CLIENT_URI")
            if client_uri is not None
            else None
        )
        metadata = OAuthClientMetadata(
            client_name=OAUTH_CLIENT_NAME,
            client_uri=AnyHttpUrl(validated_client_uri)
            if validated_client_uri
            else None,
            logo_uri=AnyHttpUrl(validated_logo_uri) if validated_logo_uri else None,
            redirect_uris=[AnyUrl(redirect_uri)] if redirect_uri else None,
        )
        super().__init__(
            server_url=server_url,
            client_metadata=metadata,
            storage=storage,
        )

    def _oauth_http_client(self, *, follow_redirects: bool) -> httpx.AsyncClient:
        transport = (
            _BorrowedAsyncTransport(self._http_transport)
            if self._http_transport is not None
            else None
        )
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self._oauth_timeout_seconds),
            transport=transport,
            follow_redirects=follow_redirects,
        )

    @property
    def needs_auth_event(self) -> asyncio.Event:
        return self._needs_auth_event

    @property
    def needs_auth_error(self) -> McpOAuthNeedsAuthError | None:
        return self._needs_auth_error

    def register_failure_waiter(self, waiter: asyncio.Future[BaseException]) -> None:
        if self._needs_auth_error is not None and not waiter.done():
            waiter.set_result(self._needs_auth_error)
            return
        self._failure_waiters.add(waiter)

    def unregister_failure_waiter(self, waiter: asyncio.Future[BaseException]) -> None:
        self._failure_waiters.discard(waiter)

    def _notify_failure_waiters(self, error: BaseException) -> None:
        for waiter in list(self._failure_waiters):
            if not waiter.done():
                waiter.set_result(error)

    async def _initialize(self) -> None:
        state = await self._encrypted_storage.get_state()
        if state is not None:
            self.context.current_tokens = state.tokens
            self.context.token_expiry_time = state.token_expires_at
            self.context.client_info = state.client_info
            self.context.oauth_metadata = state.oauth_metadata
            self.context.protected_resource_metadata = state.protected_resource_metadata
            self.context.auth_server_url = state.auth_server_url
            self._token_endpoint = state.token_endpoint
            self._include_resource = state.include_resource
        else:
            self.context.current_tokens = None
            self.context.token_expiry_time = None
            self.context.client_info = None
            self.context.oauth_metadata = None
            self.context.protected_resource_metadata = None
            self.context.auth_server_url = None
            self._token_endpoint = None
            self._include_resource = False
        self._initialized = True

    def _is_token_expired(self) -> bool:
        if (
            not self.context.current_tokens
            or not self.context.current_tokens.access_token
        ):
            return True
        expiry = self.context.token_expiry_time
        if expiry is None:
            return False
        return time.time() >= expiry

    def _should_proactively_refresh(self) -> bool:
        if not self.context.can_refresh_token():
            return False
        if (
            not self.context.current_tokens
            or not self.context.current_tokens.access_token
        ):
            return True
        expiry = self.context.token_expiry_time
        if expiry is None:
            return False
        return time.time() + self._refresh_leeway_seconds >= expiry

    def _should_include_resource(self) -> bool:
        return self._include_resource or self.context.should_include_resource_param(
            self.context.protocol_version
        )

    def _build_refresh_request(self) -> httpx.Request:
        if (
            not self.context.current_tokens
            or not self.context.current_tokens.refresh_token
        ):
            raise OAuthTokenError("No refresh token available")
        if not self.context.client_info or not self.context.client_info.client_id:
            raise OAuthTokenError("No OAuth client information available")

        expected_issuer = self.context.auth_server_url or _authorization_base_url(
            self.context.server_url
        )
        if self.context.client_info.issuer is not None and not _issuer_matches(
            self.context.client_info.issuer, expected_issuer
        ):
            raise McpOAuthError(
                "OAuth client credentials are bound to a different authorization server; please sign in again"
            )

        if self.context.oauth_metadata is not None:
            if not _issuer_matches(self.context.oauth_metadata.issuer, expected_issuer):
                raise McpOAuthError(
                    "OAuth authorization server metadata issuer mismatch; please sign in again"
                )
            raw_token_url = str(self.context.oauth_metadata.token_endpoint)
        elif self._token_endpoint:
            raw_token_url = self._token_endpoint
        else:
            raise McpOAuthError("OAuth token endpoint is unknown; please sign in again")

        token_url = validate_oauth_endpoint_url(
            raw_token_url,
            endpoint_name="token endpoint",
        )
        refresh_data: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": self.context.current_tokens.refresh_token,
            "client_id": self.context.client_info.client_id,
        }
        if self._should_include_resource():
            refresh_data["resource"] = self.context.get_resource_url()

        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        preferred = (
            self.context.oauth_metadata.token_endpoint_auth_methods_supported
            if self.context.oauth_metadata is not None
            else None
        )
        refresh_data, headers = _prepare_client_auth(
            self.context.client_info,
            refresh_data,
            headers,
            preferred_methods=preferred,
        )
        return httpx.Request(
            "POST",
            token_url,
            data=refresh_data,
            headers=headers,
            extensions=_oauth_request_timeout_extensions(self._oauth_timeout_seconds),
        )

    async def _handle_refresh_response(
        self,
        response: httpx.Response,
        *,
        fence_blob: Any = UNSET,
        fence_generation: Any = UNSET,
    ) -> tuple[Literal["ok", "needs_auth", "transient", "conflict"], str | None]:
        if response.status_code != 200:
            try:
                body = await response.aread()
            except httpx.HTTPError as exc:
                return (
                    "transient",
                    f"OAuth token refresh response read failed: {format_mcp_error(exc)}",
                )
            error_code = _parse_oauth_error_code(body)
            logger.warning(
                "MCP OAuth token refresh failed for server %s with HTTP %s (error=%s)",
                self._server_id,
                response.status_code,
                error_code or "unknown",
            )
            if error_code in _PERMANENT_REFRESH_ERRORS:
                return (
                    "needs_auth",
                    "OAuth token refresh failed; please sign in again",
                )
            return (
                "transient",
                f"OAuth token refresh failed temporarily (HTTP {response.status_code})",
            )

        try:
            content = await response.aread()
        except httpx.HTTPError as exc:
            return (
                "transient",
                f"OAuth token refresh response read failed: {format_mcp_error(exc)}",
            )

        try:
            token_response = OAuthToken.model_validate_json(content)
        except ValidationError:
            logger.warning(
                "MCP OAuth token refresh returned invalid payload for server %s",
                self._server_id,
            )
            return (
                "transient",
                "OAuth token endpoint returned an invalid response",
            )

        issued_tokens = token_response
        if (
            token_response.refresh_token is None
            and self.context.current_tokens is not None
            and self.context.current_tokens.refresh_token is not None
        ):
            token_response = token_response.model_copy(
                update={"refresh_token": self.context.current_tokens.refresh_token}
            )

        try:
            await self._encrypted_storage.set_tokens(
                token_response,
                expected_blob=fence_blob,
                expected_generation=fence_generation,
            )
        except OAuthTokenStorageError as exc:
            logger.warning(
                "Discarding OAuth token refresh for server %s because stored credentials changed: %s",
                self._server_id,
                exc,
            )
            # Best-effort revoke the newly issued token(s) that could not be stored
            # so a late refresh after disconnect does not leave active tokens upstream.
            discarded_state = StoredOAuthState(
                tokens=issued_tokens,
                client_info=self.context.client_info,
                oauth_metadata=self.context.oauth_metadata,
            )
            await _revoke_tokens_upstream(
                discarded_state, http_transport=self._http_transport
            )
            return (
                "conflict",
                "OAuth credentials were revoked or updated; please reconnect",
            )

        self.context.current_tokens = token_response
        self.context.update_token_expiry(token_response)
        return "ok", None

    async def _fail_needs_auth(
        self, message: str, *, persist: bool = True, conflict: bool = False
    ) -> NoReturn:
        self.context.clear_tokens()
        self._initialized = False
        persisted = False
        is_conflict = conflict
        if not self._needs_auth_reported:
            if persist:
                try:
                    await self._encrypted_storage.mark_needs_auth(message)
                    persisted = True
                except OAuthTokenStorageError as exc:
                    is_conflict = True
                    logger.info(
                        "Skipping needs_auth persist for MCP server %s because stored credentials already changed: %s",
                        self._server_id,
                        exc,
                    )
                except Exception:
                    logger.warning(
                        "Failed to persist needs_auth state for MCP server %s",
                        self._server_id,
                        exc_info=True,
                    )
            err = McpOAuthNeedsAuthError(
                message, conflict=is_conflict, persisted=persisted
            )
            self._needs_auth_reported = True
            self._needs_auth_error = err
            if self._on_needs_auth is not None and not is_conflict:
                self._on_needs_auth(message)
            self._needs_auth_event.set()
            self._notify_failure_waiters(err)
        raise self._needs_auth_error or McpOAuthNeedsAuthError(
            message, conflict=is_conflict, persisted=persisted
        )

    def _fail_transient(self, message: str) -> NoReturn:
        err = McpOAuthTransientError(message)
        self._notify_failure_waiters(err)
        raise err

    async def _complete_refresh_outcome(
        self,
        outcome: Literal["ok", "needs_auth", "transient", "conflict"],
        detail: str | None,
    ) -> None:
        if outcome == "ok":
            return
        if outcome == "conflict":
            await self._fail_needs_auth(
                detail or "OAuth credentials were revoked or updated",
                persist=False,
                conflict=True,
            )
        if outcome == "needs_auth":
            await self._fail_needs_auth(
                detail or "OAuth token refresh failed; please sign in again"
            )
        self._fail_transient(detail or "OAuth token refresh failed temporarily")

    async def _discover_missing_metadata(self) -> None:
        """Discover OASM strictly from the grant's recorded authorization server.

        Never follows redirects or PRM to another origin during refresh: if the
        grant did not record which authorization server issued the refresh token,
        or if the discovered issuer does not match it, require sign-in again.
        """
        recorded_auth_server = self.context.auth_server_url
        if not recorded_auth_server:
            await self._fail_needs_auth(
                "OAuth authorization server is unknown; please sign in again"
            )
        try:
            validate_oauth_endpoint_url(
                recorded_auth_server, endpoint_name="authorization server"
            )
        except McpOAuthError as exc:
            await self._fail_needs_auth(str(exc))

        saw_transport_error = False
        async with self._oauth_http_client(follow_redirects=False) as client:
            for asm_url in build_oauth_authorization_server_metadata_discovery_urls(
                recorded_auth_server, self.context.server_url
            ):
                try:
                    asm_resp = await client.send(
                        _with_oauth_timeout(
                            create_oauth_metadata_request(asm_url),
                            self._oauth_timeout_seconds,
                        )
                    )
                    if 300 <= asm_resp.status_code < 400:
                        logger.warning(
                            "Ignoring redirected OAuth metadata response (%s) for %s",
                            asm_resp.status_code,
                            asm_url,
                        )
                        continue
                    ok, asm = await handle_auth_metadata_response(asm_resp)
                except httpx.HTTPError:
                    saw_transport_error = True
                    continue
                if not ok:
                    break
                if asm is not None:
                    if not _issuer_matches(asm.issuer, recorded_auth_server):
                        logger.warning(
                            "Ignoring OAuth metadata with mismatched issuer %s (expected %s)",
                            asm.issuer,
                            recorded_auth_server,
                        )
                        continue
                    self.context.oauth_metadata = asm
                    return

        if saw_transport_error:
            self._fail_transient(
                "OAuth authorization server metadata discovery failed temporarily"
            )
        await self._fail_needs_auth(
            "OAuth authorization server metadata could not be verified; please sign in again"
        )

    async def _refresh_tokens(self) -> None:
        """Send the OAuth token refresh POST directly so send/read transport errors
        are caught at the I/O boundary (httpx does not throw send errors back into
        `async_auth_flow` yields)."""
        if self.context.oauth_metadata is None and not self._token_endpoint:
            await self._discover_missing_metadata()

        fence_blob, fence_generation = self._encrypted_storage.capture_write_fence()
        try:
            refresh_request = self._build_refresh_request()
        except McpOAuthError as exc:
            await self._fail_needs_auth(str(exc))

        async with self._oauth_http_client(follow_redirects=False) as client:
            try:
                refresh_response = await client.send(refresh_request)
            except httpx.HTTPError as exc:
                self._fail_transient(
                    f"OAuth token refresh request failed: {format_mcp_error(exc)}"
                )
            outcome, detail = await self._handle_refresh_response(
                refresh_response,
                fence_blob=fence_blob,
                fence_generation=fence_generation,
            )
        await self._complete_refresh_outcome(outcome, detail)

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        async with self.context.lock:
            if self._needs_auth_reported:
                raise self._needs_auth_error or McpOAuthNeedsAuthError(
                    "OAuth authorization is required; please sign in again"
                )
            try:
                validate_oauth_endpoint_url(
                    str(request.url), endpoint_name="MCP server URL"
                )
            except McpOAuthError as exc:
                await self._fail_needs_auth(str(exc), persist=False)

            if not self._initialized:
                await self._initialize()

            self.context.protocol_version = request.headers.get(MCP_PROTOCOL_VERSION)
            refreshed = False

            if self._should_proactively_refresh():
                await self._refresh_tokens()
                refreshed = True
            elif self._is_token_expired():
                await self._fail_needs_auth(
                    "OAuth access token expired; please sign in again"
                )

            self._add_auth_header(request)
            response = yield request

            if response.status_code == 401:
                if not refreshed and self.context.can_refresh_token():
                    await self._refresh_tokens()

                    self._add_auth_header(request)
                    retry_response = yield request
                    if retry_response.status_code == 401:
                        await self._fail_needs_auth(
                            "OAuth authorization was rejected after token refresh; please sign in again"
                        )
                    if (
                        retry_response.status_code == 403
                        and extract_field_from_www_auth(retry_response, "error")
                        == "insufficient_scope"
                    ):
                        await self._fail_needs_auth(
                            "MCP server requires additional OAuth permissions; please sign in again"
                        )
                    return

                await self._fail_needs_auth(
                    "OAuth authorization expired or was revoked; please sign in again"
                )
            elif (
                response.status_code == 403
                and extract_field_from_www_auth(response, "error")
                == "insufficient_scope"
            ):
                await self._fail_needs_auth(
                    "MCP server requires additional OAuth permissions; please sign in again"
                )


class McpOAuthManager:
    """Manages MCP OAuth discovery, DCR, pending PKCE state, code exchange, and revocation."""

    def __init__(
        self,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
        flow_ttl_seconds: float = PENDING_FLOW_TTL_SECONDS,
        logo_uri: str | None = DEFAULT_MCP_OAUTH_LOGO_URI,
        client_uri: str | None = DEFAULT_MCP_OAUTH_CLIENT_URI,
    ) -> None:
        self._http_transport = http_transport
        self._flow_ttl_seconds = flow_ttl_seconds
        self._logo_uri = (
            validate_https_metadata_url(logo_uri, field_name="MCP_OAUTH_LOGO_URI")
            if logo_uri is not None
            else None
        )
        self._client_uri = (
            validate_https_metadata_url(client_uri, field_name="MCP_OAUTH_CLIENT_URI")
            if client_uri is not None
            else None
        )
        self._pending: dict[str, PendingOAuthFlow] = {}

    def _http_client(
        self,
        *,
        timeout: float = OAUTH_HTTP_TIMEOUT_SECONDS,
        follow_redirects: bool = True,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=timeout,
            transport=self._http_transport,
            follow_redirects=follow_redirects,
        )

    def _prune_expired(self, now: float | None = None) -> None:
        cutoff = time.time() if now is None else now
        expired = [
            key for key, flow in self._pending.items() if flow.expires_at <= cutoff
        ]
        for key in expired:
            self._pending.pop(key, None)

    def pop_flow(self, state: str) -> PendingOAuthFlow | None:
        """Consume and return a live pending OAuth flow for `state` (single-use)."""
        self._prune_expired()
        flow = self._pending.pop(state, None)
        if flow is None or flow.expires_at <= time.time():
            return None
        return flow

    def cancel_for_server(
        self, server_id: str, *, before_generation: int | None = None
    ) -> None:
        """Drop pending OAuth flows belonging to `server_id` (optionally only
        those from generations older than `before_generation`)."""
        to_remove = [
            key
            for key, flow in self._pending.items()
            if flow.server_id == server_id
            and (before_generation is None or flow.auth_generation < before_generation)
        ]
        for key in to_remove:
            self._pending.pop(key, None)

    async def _discover_metadata(
        self,
        client: httpx.AsyncClient,
        server_url: str,
    ) -> tuple[
        ProtectedResourceMetadata | None,
        OAuthMetadata | None,
        str | None,
        str | None,
        bool,
    ]:
        """Probe the MCP endpoint and discover PRM + OASM metadata.

        Returns `(prm, oauth_metadata, auth_server_url, www_auth_scope, probe_saw_401)`.
        """
        www_auth_prm_url: str | None = None
        www_auth_scope: str | None = None
        probe_saw_401 = False
        probe_error: Exception | None = None

        probe_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": OAUTH_CLIENT_NAME, "version": "1.0.0"},
            },
        }
        try:
            probe_resp = await client.post(
                server_url,
                json=probe_payload,
                headers={
                    "Accept": "application/json, text/event-stream",
                    MCP_PROTOCOL_VERSION: LATEST_PROTOCOL_VERSION,
                },
            )
            if probe_resp.status_code == 401:
                probe_saw_401 = True
                www_auth_prm_url = extract_resource_metadata_from_www_auth(probe_resp)
                www_auth_scope = extract_scope_from_www_auth(probe_resp)
        except httpx.HTTPError as exc:
            probe_error = exc

        prm: ProtectedResourceMetadata | None = None
        auth_server_urls: list[str] = []
        default_resource = resource_url_from_server_url(server_url)

        for prm_url in build_protected_resource_metadata_discovery_urls(
            www_auth_prm_url, server_url
        ):
            try:
                resp = await client.send(create_oauth_metadata_request(prm_url))
            except httpx.HTTPError:
                continue
            discovered = await handle_protected_resource_response(resp)
            if discovered is None:
                continue
            prm_resource = str(discovered.resource) if discovered.resource else None
            if prm_resource and not check_resource_allowed(
                requested_resource=default_resource,
                configured_resource=prm_resource,
            ):
                logger.warning(
                    "Ignoring PRM with mismatched resource %s for server %s",
                    prm_resource,
                    server_url,
                )
                continue
            prm = discovered
            auth_server_urls = [str(u) for u in discovered.authorization_servers]
            break

        oauth_metadata: OAuthMetadata | None = None
        selected_auth_server: str | None = (
            auth_server_urls[0] if auth_server_urls else None
        )
        candidate_servers: list[str | None] = (
            list(auth_server_urls) if auth_server_urls else [None]
        )
        for auth_server in candidate_servers:
            expected_issuer = auth_server or _authorization_base_url(server_url)
            for asm_url in build_oauth_authorization_server_metadata_discovery_urls(
                auth_server, server_url
            ):
                try:
                    resp = await client.send(create_oauth_metadata_request(asm_url))
                except httpx.HTTPError:
                    continue
                ok, asm = await handle_auth_metadata_response(resp)
                if not ok:
                    break
                if asm is not None:
                    if not _issuer_matches(asm.issuer, expected_issuer):
                        logger.warning(
                            "Ignoring OAuth metadata with mismatched issuer %s (expected %s)",
                            asm.issuer,
                            expected_issuer,
                        )
                        continue
                    oauth_metadata = asm
                    selected_auth_server = auth_server or str(asm.issuer)
                    break
            if oauth_metadata is not None:
                break

        if oauth_metadata is None and prm is None and not probe_saw_401:
            detail = (
                format_mcp_error(probe_error)
                if probe_error is not None
                else "server did not advertise OAuth metadata"
            )
            raise McpOAuthDiscoveryError(
                f"Failed to discover OAuth metadata for {server_url}: {detail}"
            )

        return prm, oauth_metadata, selected_auth_server, www_auth_scope, probe_saw_401

    async def start_authorization(
        self,
        *,
        server_id: str,
        user_id: str,
        server_url: str,
        callback_url: str,
        existing_state: StoredOAuthState | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
        auth_generation: int = 0,
    ) -> StartedOAuthFlow:
        """Discover metadata, register client if needed, and return an authorization URL."""
        try:
            validate_oauth_endpoint_url(server_url, endpoint_name="MCP server URL")
        except McpOAuthError as exc:
            raise McpOAuthDiscoveryError(str(exc)) from exc

        async with self._http_client(follow_redirects=True) as client:
            (
                prm,
                oauth_metadata,
                auth_server_url,
                www_auth_scope,
                _probe_saw_401,
            ) = await self._discover_metadata(client, server_url)

            selected_scope = (
                scope.strip()
                if scope and scope.strip()
                else get_client_metadata_scopes(www_auth_scope, prm, oauth_metadata)
            )

            auth_base_url = (
                _authorization_base_url(auth_server_url)
                if auth_server_url
                else _authorization_base_url(server_url)
            )

            if oauth_metadata is not None and oauth_metadata.authorization_endpoint:
                auth_endpoint = str(oauth_metadata.authorization_endpoint)
            else:
                auth_endpoint = urljoin(auth_base_url, "/authorize")

            try:
                validate_oauth_endpoint_url(
                    auth_endpoint, endpoint_name="authorization endpoint"
                )
            except McpOAuthError as exc:
                raise McpOAuthDiscoveryError(str(exc)) from exc

            expected_issuer = auth_server_url or _authorization_base_url(server_url)
            client_info: OAuthClientInformationFull | None = None
            client_registration: Literal["dcr", "manual"] | None = None
            if client_id:
                client_info = OAuthClientInformationFull(
                    client_id=client_id,
                    client_secret=client_secret,
                    redirect_uris=[AnyUrl(callback_url)],
                    token_endpoint_auth_method=(
                        "client_secret_post" if client_secret else "none"
                    ),
                    scope=selected_scope,
                    issuer=expected_issuer,
                )
                client_registration = "manual"
            else:
                client_info = _can_reuse_client_info(
                    existing_state,
                    server_url=server_url,
                    redirect_uri=callback_url,
                    auth_server_url=auth_server_url,
                    oauth_metadata=oauth_metadata,
                    logo_uri=self._logo_uri,
                    client_uri=self._client_uri,
                )
                if client_info is not None and existing_state is not None:
                    # Preserve existing provenance (`None` for legacy states) so
                    # temporary discovery changes never durably reclassify them.
                    client_registration = existing_state.client_registration

            if client_info is None:
                if (
                    oauth_metadata is not None
                    and oauth_metadata.registration_endpoint is None
                ):
                    raise McpOAuthRegistrationError(
                        "This MCP server's OAuth provider does not support dynamic client "
                        "registration; supply a pre-registered clientId to authenticate.",
                        unsupported_dcr=True,
                    )
                client_metadata = OAuthClientMetadata(
                    client_name=OAUTH_CLIENT_NAME,
                    client_uri=AnyHttpUrl(self._client_uri)
                    if self._client_uri
                    else None,
                    logo_uri=AnyHttpUrl(self._logo_uri) if self._logo_uri else None,
                    redirect_uris=[AnyUrl(callback_url)],
                    grant_types=["authorization_code", "refresh_token"],
                    response_types=["code"],
                    token_endpoint_auth_method=_select_dcr_auth_method(oauth_metadata),
                    scope=selected_scope,
                )
                reg_request = create_client_registration_request(
                    oauth_metadata, client_metadata, auth_base_url
                )
                try:
                    # Do not follow redirects on credential/registration POSTs.
                    reg_response = await client.send(
                        reg_request, follow_redirects=False
                    )
                    client_info = await handle_registration_response(reg_response)
                except (httpx.HTTPError, OAuthRegistrationError) as exc:
                    raise McpOAuthRegistrationError(
                        f"Dynamic client registration failed: {format_mcp_error(exc)}"
                    ) from exc
                client_registration = "dcr"
                # Record the metadata registered with the provider even if the server
                # omits optional fields in its 201 response, so subsequent re-auths
                # reuse this client_id until the configured metadata changes.
                metadata_updates: dict[str, Any] = {}
                if client_info.logo_uri is None and self._logo_uri is not None:
                    metadata_updates["logo_uri"] = AnyHttpUrl(self._logo_uri)
                if client_info.client_uri is None and self._client_uri is not None:
                    metadata_updates["client_uri"] = AnyHttpUrl(self._client_uri)
                if oauth_metadata is not None and (
                    oauth_metadata.registration_endpoint is not None
                    or _authorization_base_url(expected_issuer) == auth_base_url
                ):
                    metadata_updates["issuer"] = expected_issuer
                if metadata_updates:
                    client_info = client_info.model_copy(update=metadata_updates)

        if not client_info.client_id:
            raise McpOAuthRegistrationError(
                "OAuth client registration did not return a client_id"
            )

        resource_url = resource_url_from_server_url(server_url)
        if prm is not None and prm.resource:
            prm_resource = str(prm.resource)
            if check_resource_allowed(
                requested_resource=resource_url,
                configured_resource=prm_resource,
            ):
                resource_url = prm_resource
        include_resource = prm is not None or LATEST_PROTOCOL_VERSION >= "2025-06-18"

        pkce = PKCEParameters.generate()
        state = secrets.token_urlsafe(32)
        auth_params: dict[str, str] = {
            "response_type": "code",
            "client_id": client_info.client_id,
            "redirect_uri": callback_url,
            "state": state,
            "code_challenge": pkce.code_challenge,
            "code_challenge_method": "S256",
        }
        if include_resource:
            auth_params["resource"] = resource_url
        if selected_scope:
            auth_params["scope"] = selected_scope

        authorization_url = _append_query_params(auth_endpoint, auth_params)

        now = time.time()
        self._prune_expired(now)
        if len(self._pending) >= MAX_PENDING_FLOWS:
            oldest_key = min(
                self._pending, key=lambda key: self._pending[key].created_at
            )
            self._pending.pop(oldest_key, None)

        expires_ts = now + self._flow_ttl_seconds
        self._pending[state] = PendingOAuthFlow(
            state=state,
            server_id=server_id,
            user_id=user_id,
            server_url=server_url,
            redirect_uri=callback_url,
            code_verifier=pkce.code_verifier,
            client_info=client_info,
            oauth_metadata=oauth_metadata,
            protected_resource_metadata=prm,
            auth_server_url=auth_server_url,
            resource_url=resource_url,
            include_resource=include_resource,
            created_at=now,
            expires_at=expires_ts,
            auth_generation=auth_generation,
            client_registration=client_registration,
        )

        return StartedOAuthFlow(
            authorization_url=authorization_url,
            callback_url=callback_url,
            expires_at=datetime.now(UTC) + timedelta(seconds=self._flow_ttl_seconds),
        )

    async def exchange_code(
        self, flow: PendingOAuthFlow, code: str
    ) -> StoredOAuthState:
        """Exchange an OAuth authorization code + PKCE verifier for tokens.

        Does not follow HTTP redirects on the token endpoint POST so the code,
        PKCE verifier, and client secret are never forwarded to another origin.
        """
        if flow.oauth_metadata is not None and flow.oauth_metadata.token_endpoint:
            token_url = str(flow.oauth_metadata.token_endpoint)
        else:
            base = (
                _authorization_base_url(flow.auth_server_url)
                if flow.auth_server_url
                else _authorization_base_url(flow.server_url)
            )
            token_url = urljoin(base, "/token")

        try:
            validate_oauth_endpoint_url(token_url, endpoint_name="token endpoint")
        except McpOAuthError as exc:
            raise McpOAuthExchangeError(str(exc)) from exc

        if not flow.client_info.client_id:
            raise McpOAuthExchangeError("Missing OAuth client_id")

        token_data: dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": flow.redirect_uri,
            "client_id": flow.client_info.client_id,
            "code_verifier": flow.code_verifier,
        }
        if flow.include_resource:
            token_data["resource"] = flow.resource_url

        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        preferred = (
            flow.oauth_metadata.token_endpoint_auth_methods_supported
            if flow.oauth_metadata is not None
            else None
        )
        token_data, headers = _prepare_client_auth(
            flow.client_info,
            token_data,
            headers,
            preferred_methods=preferred,
        )

        secret_values = [flow.code_verifier, code]
        if flow.client_info.client_secret:
            secret_values.append(flow.client_info.client_secret)

        async with self._http_client(follow_redirects=False) as client:
            try:
                response = await client.post(
                    token_url, data=token_data, headers=headers
                )
            except httpx.HTTPError as exc:
                raise McpOAuthExchangeError(
                    f"Token exchange request failed: {format_mcp_error(exc, secrets=secret_values)}"
                ) from exc

            if response.status_code != 200:
                body = (
                    (await response.aread()).decode("utf-8", errors="replace").strip()
                )
                scrubbed = scrub_secrets(body, secret_values)[:200]
                raise McpOAuthExchangeError(
                    f"Token exchange failed ({response.status_code}): {scrubbed or 'upstream error'}"
                )

            try:
                tokens = await handle_token_response_scopes(response)
            except OAuthTokenError as exc:
                raise McpOAuthExchangeError(
                    format_mcp_error(exc, secrets=secret_values)
                ) from exc

        return StoredOAuthState(
            tokens=tokens,
            token_expires_at=calculate_token_expiry(tokens.expires_in),
            client_info=flow.client_info,
            oauth_metadata=flow.oauth_metadata,
            protected_resource_metadata=flow.protected_resource_metadata,
            auth_server_url=flow.auth_server_url,
            token_endpoint=token_url,
            redirect_uri=flow.redirect_uri,
            include_resource=flow.include_resource,
            client_registration=flow.client_registration,
        )

    async def revoke_tokens(self, state: StoredOAuthState | None) -> bool:
        """Best-effort RFC 7009 token revocation when the provider advertises a revocation endpoint.

        Does not follow HTTP redirects on the revocation POST so tokens and
        client secrets are never forwarded to another origin.
        """
        return await _revoke_tokens_upstream(state, http_transport=self._http_transport)
