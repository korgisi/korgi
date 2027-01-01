"""Unit and HTTP-layer tests for remote MCP OAuth (discovery, DCR, PKCE, refresh, revocation)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
import unittest
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from secret_fakes import SECRET_SETTINGS
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.secrets import (
    SecretDecryptionError,
    configure_secrets,
    is_encrypted_secret,
)
from src.core.settings import Settings
from src.db.models import McpServer, McpToolConfig
from src.domain.mcp_server.models import (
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
)
from src.mcp.oauth import (
    McpOAuthAuthProvider,
    McpOAuthDiscoveryError,
    McpOAuthExchangeError,
    McpOAuthManager,
    McpOAuthNeedsAuthError,
    McpOAuthRegistrationError,
    McpOAuthTransientError,
    find_needs_auth_error,
    resolve_oauth_callback_url,
)
from src.mcp.oauth_storage import (
    EncryptedMcpTokenStorage,
    OAuthTokenStorageError,
    StoredOAuthState,
    collect_oauth_secret_values,
    decrypt_oauth_state,
    encrypt_oauth_state,
)
from src.mcp.pool import McpConnectionPool, OAuthMcpServerStreamableHTTP
from src.mcp.toolset import ResilientMcpToolset
from src.runs.engine import RunEngine

V1 = "/api/v1"
TEST_SECRET_KEY = "o" * 32 + "-mcp-oauth-test-secret-key"


def _make_settings(**values: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **{**ADMIN_SETTINGS, **values},
    )


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


class FakeOAuthMcpTransport(httpx.AsyncBaseTransport):
    """In-memory mock transport implementing RFC 9728, RFC 8414, RFC 7591,
    PKCE token exchange/refresh, RFC 7009 revocation, and Streamable HTTP MCP."""

    def __init__(
        self,
        *,
        mcp_origin: str = "https://mcp.example.test",
        auth_origin: str = "https://auth.example.test",
        supports_dcr: bool = True,
        supports_revocation: bool = True,
        rotate_refresh_token: bool = True,
        token_ttl_seconds: int = 3600,
        issue_refresh_token: bool = True,
        token_auth_methods_supported: list[str] | None = None,
        issuer_override: str | None = None,
        authorization_endpoint_override: str | None = None,
        token_endpoint_override: str | None = None,
        revocation_endpoint_override: str | None = None,
        echo_optional_metadata: bool = True,
    ) -> None:
        self.mcp_origin = mcp_origin
        self.auth_origin = auth_origin
        self.supports_dcr = supports_dcr
        self.supports_revocation = supports_revocation
        self.rotate_refresh_token = rotate_refresh_token
        self.token_ttl_seconds = token_ttl_seconds
        self.issue_refresh_token = issue_refresh_token
        self.token_auth_methods_supported = (
            token_auth_methods_supported
            if token_auth_methods_supported is not None
            else ["none", "client_secret_post"]
        )
        self.issuer_override = issuer_override
        self.authorization_endpoint_override = authorization_endpoint_override
        self.token_endpoint_override = token_endpoint_override
        self.revocation_endpoint_override = revocation_endpoint_override
        self.echo_optional_metadata = echo_optional_metadata

        self.dcr_requests: list[dict[str, Any]] = []
        self.registered_clients: list[dict[str, Any]] = []
        self.issued_codes: dict[str, dict[str, str]] = {}
        self.valid_access_tokens: set[str] = set()
        self.valid_refresh_tokens: set[str] = set()
        self.revoked_tokens: list[tuple[str, str | None]] = []
        self.tool_calls: list[tuple[str, dict[str, Any], str]] = []
        self.request_log: list[tuple[str, str]] = []
        self.token_auth_headers: list[str | None] = []
        self.token_request_timeouts: list[Any] = []
        self.token_counter = 0
        self.fail_refresh_status: int | None = None
        self.fail_refresh_error: str | None = "invalid_grant"
        self.raise_on_refresh: Exception | None = None
        self.raise_on_paths: dict[str, Exception] = {}
        self.fail_revoke: bool = False
        self.redirect_token_to: str | None = None
        self.redirect_revoke_to: str | None = None
        self.refresh_count = 0

    def authorize(self, authorization_url: str) -> str:
        """Simulate the user approving the consent screen and returning an auth code."""
        parsed = urlparse(authorization_url)
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        assert params["response_type"] == "code"
        assert params["code_challenge_method"] == "S256"
        code = f"code-{len(self.issued_codes) + 1}"
        self.issued_codes[code] = params
        return code

    def _issue_token_pair(
        self, *, include_refresh: bool = True, scope: str | None = "mcp:read"
    ) -> dict[str, Any]:
        self.token_counter += 1
        access = f"access-tok-secret-{self.token_counter}"
        self.valid_access_tokens.add(access)
        payload: dict[str, Any] = {
            "access_token": access,
            "token_type": "Bearer",
            "expires_in": self.token_ttl_seconds,
            "scope": scope,
        }
        if include_refresh:
            refresh = f"refresh-tok-secret-{self.token_counter}"
            self.valid_refresh_tokens.add(refresh)
            payload["refresh_token"] = refresh
        return payload

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        path = request.url.path
        netloc = (
            request.url.netloc.decode("ascii")
            if isinstance(request.url.netloc, bytes)
            else str(request.url.netloc)
        )
        origin = f"{request.url.scheme}://{netloc}"
        self.request_log.append((request.method, path))

        if path in self.raise_on_paths:
            raise self.raise_on_paths[path]

        if (
            origin == self.mcp_origin
            and path == "/.well-known/oauth-protected-resource/mcp"
        ):
            return httpx.Response(
                200,
                json={
                    "resource": f"{self.mcp_origin}/mcp",
                    "authorization_servers": [self.auth_origin],
                    "scopes_supported": ["mcp:read"],
                },
            )

        if (
            origin == self.auth_origin
            and path == "/.well-known/oauth-authorization-server"
        ):
            meta: dict[str, Any] = {
                "issuer": self.issuer_override or self.auth_origin,
                "authorization_endpoint": (
                    self.authorization_endpoint_override
                    or f"{self.auth_origin}/oauth/authorize"
                ),
                "token_endpoint": (
                    self.token_endpoint_override or f"{self.auth_origin}/oauth/token"
                ),
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_methods_supported": list(
                    self.token_auth_methods_supported
                ),
                "code_challenge_methods_supported": ["S256"],
                "scopes_supported": ["mcp:read"],
            }
            if self.supports_dcr:
                meta["registration_endpoint"] = f"{self.auth_origin}/oauth/register"
            if self.supports_revocation:
                meta["revocation_endpoint"] = (
                    self.revocation_endpoint_override
                    or f"{self.auth_origin}/oauth/revoke"
                )
            return httpx.Response(200, json=meta)

        if origin == self.auth_origin and path == "/oauth/register":
            if not self.supports_dcr:
                return httpx.Response(404, json={"error": "not_supported"})
            body = json.loads(request.content.decode("utf-8"))
            self.dcr_requests.append(body)
            client_id = f"dcr-client-{len(self.registered_clients) + 1}"
            record = {
                "client_id": client_id,
                "client_secret": f"dcr-secret-{len(self.registered_clients) + 1}",
                "redirect_uris": body["redirect_uris"],
                "grant_types": body.get(
                    "grant_types", ["authorization_code", "refresh_token"]
                ),
                "response_types": body.get("response_types", ["code"]),
                "token_endpoint_auth_method": body.get(
                    "token_endpoint_auth_method", "none"
                ),
                "client_name": body.get("client_name"),
            }
            if self.echo_optional_metadata:
                if "logo_uri" in body:
                    record["logo_uri"] = body["logo_uri"]
                if "client_uri" in body:
                    record["client_uri"] = body["client_uri"]
            self.registered_clients.append(record)
            return httpx.Response(201, json=record)

        if origin == self.auth_origin and path == "/oauth/token":
            self.token_auth_headers.append(request.headers.get("authorization"))
            self.token_request_timeouts.append(request.extensions.get("timeout"))
            if self.redirect_token_to is not None:
                return httpx.Response(
                    307,
                    headers={"Location": self.redirect_token_to},
                    content=b"",
                )
            form = {
                k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()
            }
            grant_type = form.get("grant_type")
            if grant_type == "authorization_code":
                code = form.get("code", "")
                issued = self.issued_codes.pop(code, None)
                if issued is None:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                verifier = form.get("code_verifier", "")
                if _pkce_challenge(verifier) != issued["code_challenge"]:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                if form.get("redirect_uri") != issued["redirect_uri"]:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                if form.get("client_id") != issued["client_id"]:
                    return httpx.Response(400, json={"error": "invalid_client"})
                return httpx.Response(
                    200,
                    json=self._issue_token_pair(
                        include_refresh=self.issue_refresh_token
                    ),
                )

            if grant_type == "refresh_token":
                self.refresh_count += 1
                if self.raise_on_refresh is not None:
                    raise self.raise_on_refresh
                if self.fail_refresh_status is not None:
                    err_body: dict[str, Any] = {}
                    if self.fail_refresh_error is not None:
                        err_body["error"] = self.fail_refresh_error
                    return httpx.Response(
                        self.fail_refresh_status,
                        json=err_body,
                    )
                refresh_tok = form.get("refresh_token", "")
                if refresh_tok not in self.valid_refresh_tokens:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                if self.rotate_refresh_token:
                    self.valid_refresh_tokens.discard(refresh_tok)
                return httpx.Response(
                    200,
                    json=self._issue_token_pair(
                        include_refresh=self.rotate_refresh_token
                    ),
                )

            return httpx.Response(400, json={"error": "unsupported_grant_type"})

        if origin == self.auth_origin and path == "/oauth/revoke":
            if self.redirect_revoke_to is not None:
                return httpx.Response(
                    308,
                    headers={"Location": self.redirect_revoke_to},
                    content=b"",
                )
            if self.fail_revoke:
                raise httpx.ConnectError("revocation endpoint unreachable")
            form = {
                k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()
            }
            tok = form.get("token", "")
            hint = form.get("token_type_hint")
            self.revoked_tokens.append((tok, hint))
            self.valid_access_tokens.discard(tok)
            self.valid_refresh_tokens.discard(tok)
            return httpx.Response(200, content=b"")

        if origin == self.mcp_origin and path == "/mcp":
            auth_header = request.headers.get("authorization", "")
            token = (
                auth_header[len("Bearer ") :]
                if auth_header.startswith("Bearer ")
                else ""
            )
            if token not in self.valid_access_tokens:
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": (
                            f'Bearer resource_metadata="{self.mcp_origin}/.well-known/oauth-protected-resource/mcp", '
                            'scope="mcp:read"'
                        )
                    },
                    json={"error": "unauthorized"},
                )

            if request.method == "DELETE":
                return httpx.Response(200, content=b"")
            if request.method == "GET":
                return httpx.Response(405, content=b"")

            rpc = json.loads(request.content.decode("utf-8"))
            method = rpc.get("method")
            req_id = rpc.get("id")
            if method == "initialize":
                return httpx.Response(
                    200,
                    headers={
                        "Content-Type": "application/json",
                        "mcp-session-id": "sess-1",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": rpc["params"]["protocolVersion"],
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "FakeOAuthMcp", "version": "1.0.0"},
                        },
                    },
                )
            if method == "notifications/initialized":
                return httpx.Response(202, content=b"")
            if method == "tools/list":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "list_issues",
                                    "description": "List recent issues",
                                    "inputSchema": {"type": "object", "properties": {}},
                                    "annotations": {"readOnlyHint": True},
                                }
                            ]
                        },
                    },
                )
            if method == "tools/call":
                params = rpc.get("params", {})
                tool_name = params.get("name", "")
                args = params.get("arguments") or {}
                self.tool_calls.append((tool_name, args, token))
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps({"ok": True, "tool": tool_name}),
                                }
                            ],
                            "isError": False,
                        },
                    },
                )

        return httpx.Response(404, json={"error": "not_found", "url": url})


class TestMcpOAuthSettingsAndStorage(unittest.TestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)
        self.addCleanup(configure_secrets, None)

    def test_public_url_settings_validation(self) -> None:
        self.assertIsNone(_make_settings(public_url=None).public_url)
        self.assertIsNone(_make_settings(public_url="   ").public_url)
        self.assertEqual(
            _make_settings(public_url="https://agent.example.com/").public_url,
            "https://agent.example.com",
        )
        self.assertEqual(
            _make_settings(public_url="http://localhost:8080/sub/").public_url,
            "http://localhost:8080/sub",
        )
        for bad in (
            "ftp://agent.example.com",
            "https://user:pass@agent.example.com",
            "https://agent.example.com?foo=1",
            "https://agent.example.com#frag",
            "not-a-url",
        ):
            with self.assertRaises(ValidationError, msg=bad):
                _make_settings(public_url=bad)

    def test_resolve_oauth_callback_url(self) -> None:
        self.assertEqual(
            resolve_oauth_callback_url(
                "https://my.server.test/",
                request_base_url="http://internal:8080/",
                forwarded_proto="http",
                forwarded_host="evil.example",
            ),
            "https://my.server.test/api/v1/mcp-oauth/callback",
        )
        self.assertEqual(
            resolve_oauth_callback_url(
                None,
                request_base_url="http://internal:8080/",
                forwarded_proto="https, http",
                forwarded_host="public.server.test, internal:8080",
            ),
            "https://public.server.test/api/v1/mcp-oauth/callback",
        )
        self.assertEqual(
            resolve_oauth_callback_url(
                None,
                request_base_url="http://localhost:8080/",
                forwarded_proto="javascript",
                forwarded_host="bad host/path",
            ),
            "http://localhost:8080/api/v1/mcp-oauth/callback",
        )
        # Malformed bracketed IPv6 host falls back cleanly instead of raising ValueError
        self.assertEqual(
            resolve_oauth_callback_url(
                None,
                request_base_url="http://localhost:8080/",
                forwarded_proto="https",
                forwarded_host="[::1",
            ),
            "https://localhost:8080/api/v1/mcp-oauth/callback",
        )
        # Valid bracketed IPv6 host with port is preserved
        self.assertEqual(
            resolve_oauth_callback_url(
                None,
                request_base_url="http://localhost:8080/",
                forwarded_proto="http",
                forwarded_host="[::1]:9000",
            ),
            "http://[::1]:9000/api/v1/mcp-oauth/callback",
        )

    def test_encrypted_oauth_state_roundtrip_and_aad_isolation(self) -> None:
        from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

        state = StoredOAuthState(
            tokens=OAuthToken(
                access_token="access-secret-123",
                refresh_token="refresh-secret-456",
                expires_in=3600,
            ),
            token_expires_at=time.time() + 3600,
            client_info=OAuthClientInformationFull(
                client_id="cid-1",
                client_secret="csecret-789",
                redirect_uris=["https://agent.test/api/v1/mcp-oauth/callback"],
            ),
            redirect_uri="https://agent.test/api/v1/mcp-oauth/callback",
        )
        encrypted = encrypt_oauth_state("srv-1", state)
        self.assertTrue(is_encrypted_secret(encrypted))
        for secret in ("access-secret-123", "refresh-secret-456", "csecret-789"):
            self.assertNotIn(secret, encrypted)

        restored = decrypt_oauth_state("srv-1", encrypted)
        assert restored is not None
        self.assertEqual(restored.tokens.access_token, "access-secret-123")
        self.assertEqual(restored.tokens.refresh_token, "refresh-secret-456")
        self.assertEqual(
            set(collect_oauth_secret_values(restored)),
            {"access-secret-123", "refresh-secret-456", "csecret-789"},
        )
        with self.assertRaises(SecretDecryptionError):
            decrypt_oauth_state("srv-other", encrypted)

    def test_find_needs_auth_error_unwraps_exception_groups(self) -> None:
        inner = McpOAuthNeedsAuthError("refresh failed")
        grouped = ExceptionGroup(
            "outer", [RuntimeError("other"), ExceptionGroup("inner", [inner])]
        )
        self.assertIs(find_needs_auth_error(grouped), inner)
        self.assertIsNone(find_needs_auth_error(RuntimeError("nope")))

    def test_mcp_oauth_metadata_url_settings_validation(self) -> None:
        defaults = _make_settings()
        self.assertEqual(defaults.mcp_oauth_logo_uri, "https://korgi.si/icon.png")
        self.assertEqual(defaults.mcp_oauth_client_uri, "https://korgi.si")

        blank = _make_settings(mcp_oauth_logo_uri="   ", mcp_oauth_client_uri=None)
        self.assertEqual(blank.mcp_oauth_logo_uri, "https://korgi.si/icon.png")
        self.assertEqual(blank.mcp_oauth_client_uri, "https://korgi.si")

        custom = _make_settings(
            mcp_oauth_logo_uri="  https://cdn.example.com:8443/logo.png?v=2  ",
            mcp_oauth_client_uri="  https://agent.example.com  ",
        )
        self.assertEqual(
            custom.mcp_oauth_logo_uri, "https://cdn.example.com:8443/logo.png?v=2"
        )
        self.assertEqual(custom.mcp_oauth_client_uri, "https://agent.example.com")
        self.assertEqual(
            _make_settings(
                mcp_oauth_logo_uri="https://8.8.8.8/logo.png"
            ).mcp_oauth_logo_uri,
            "https://8.8.8.8/logo.png",
        )

        for bad in (
            "http://korgi.si/icon.png",
            "http://localhost:8080/icon.png",
            "http://127.0.0.1/icon.png",
            "https://localhost/icon.png",
            "https://sub.localhost/icon.png",
            "https://korgi.local/icon.png",
            "https://agent.internal/icon.png",
            "https://intranet/icon.png",
            "https://127.0.0.1/icon.png",
            "https://10.0.0.1/icon.png",
            "https://172.16.0.1/icon.png",
            "https://192.168.1.1/icon.png",
            "https://169.254.169.254/icon.png",
            "https://100.64.0.1/icon.png",
            "https://[::1]/icon.png",
            "https://[fc00::1]/icon.png",
            "https://[fe80::1]/icon.png",
            "https://[::ffff:127.0.0.1]/icon.png",
            "ftp://korgi.si/icon.png",
            "javascript:alert(1)",
            "data:image/png;base64,AAAA",
            "https://",
            "https://user:pass@korgi.si/icon.png",
            "https://korgi.si/icon.png#frag",
            "https://bad host/icon.png",
            "https://korgi.si/icon.png\nfoo",
            "not-a-url",
        ):
            with self.assertRaises(ValidationError, msg=bad):
                _make_settings(mcp_oauth_logo_uri=bad)
            with self.assertRaises(ValidationError, msg=bad):
                _make_settings(mcp_oauth_client_uri=bad)
            with self.assertRaises(ValueError, msg=bad):
                McpOAuthManager(logo_uri=bad)
            with self.assertRaises(ValueError, msg=bad):
                McpOAuthManager(client_uri=bad)
            with self.assertRaises(ValueError, msg=bad):
                McpOAuthAuthProvider(
                    server_id="srv-1",
                    server_url="https://mcp.example.test/mcp",
                    storage=EncryptedMcpTokenStorage("srv-1"),
                    logo_uri=bad,
                )


class TestMcpOAuthEndToEndFlow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)
        self.addCleanup(configure_secrets, None)

    async def test_full_oauth_flow_tool_call_and_automatic_token_refresh(self) -> None:
        transport = FakeOAuthMcpTransport(token_ttl_seconds=3600)
        manager = McpOAuthManager(http_transport=transport)

        # 1. Start OAuth: discovery + DCR + PKCE
        started = await manager.start_authorization(
            server_id="srv-oauth-1",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        self.assertEqual(len(transport.registered_clients), 1)
        parsed = urlparse(started.authorization_url)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        self.assertEqual(parsed.netloc, "auth.example.test")
        self.assertEqual(query["code_challenge_method"], "S256")
        self.assertEqual(query["scope"], "mcp:read")
        self.assertEqual(query["resource"], "https://mcp.example.test/mcp")

        # 2. User approves and callback exchanges code
        code = transport.authorize(started.authorization_url)
        flow = manager.pop_flow(query["state"])
        assert flow is not None
        # Single-use state cannot be popped twice
        self.assertIsNone(manager.pop_flow(query["state"]))

        stored_state = await manager.exchange_code(flow, code)
        assert stored_state.tokens is not None
        first_access = stored_state.tokens.access_token
        first_refresh = stored_state.tokens.refresh_token
        self.assertIsNotNone(first_refresh)

        # Persist into simulated DB store
        db_row = McpServer(
            id="srv-oauth-1",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-oauth-1", stored_state),
            last_error=None,
        )

        async def _fake_get_by_id(server_id: str) -> McpServer | None:
            return db_row if server_id == db_row.id else None

        async def _fake_set_oauth_tokens(
            server_id: str,
            oauth_tokens: str | None,
            *,
            auth_type: Any = UNSET,
            auth_state: Any = UNSET,
            last_error: Any = UNSET,
            expected_oauth_tokens: Any = UNSET,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
        ) -> McpServer | None:
            if server_id != db_row.id:
                return None
            if (
                expected_oauth_tokens is not UNSET
                and db_row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if expected_url is not UNSET and db_row.url != expected_url:
                return None
            if (
                expected_oauth_generation is not UNSET
                and (getattr(db_row, "oauth_generation", 0) or 0)
                != expected_oauth_generation
            ):
                return None
            db_row.oauth_tokens = oauth_tokens
            if auth_type is not UNSET:
                db_row.auth_type = auth_type
            if auth_state is not UNSET:
                db_row.auth_state = auth_state
            if last_error is not UNSET:
                db_row.last_error = last_error
            return db_row

        with (
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
                side_effect=_fake_get_by_id,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_oauth_tokens",
                side_effect=_fake_set_oauth_tokens,
            ),
        ):
            pool = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(pool.close_all)

            # 3. Connect real OAuthMcpServerStreamableHTTP and call a tool
            snapshot = await pool.ensure_connected(db_row)
            self.assertEqual(snapshot.status, MCP_STATUS_CONNECTED)
            self.assertEqual([t.name for t in snapshot.tools], ["list_issues"])
            assert snapshot.client is not None

            result_1 = await snapshot.client.direct_call_tool("list_issues", {})
            self.assertIn("list_issues", str(result_1))
            self.assertEqual(transport.tool_calls[-1][2], first_access)

            # 4. Invalidate the first access token server-side (simulating expiry)
            transport.valid_access_tokens.discard(first_access)

            # Next tool call hits 401 → automatically refreshes → retries and succeeds!
            result_2 = await snapshot.client.direct_call_tool("list_issues", {})
            self.assertIn("list_issues", str(result_2))
            self.assertEqual(transport.refresh_count, 1)
            second_access = transport.tool_calls[-1][2]
            self.assertNotEqual(second_access, first_access)

            # Refreshed token was persisted encrypted in DB
            persisted = decrypt_oauth_state("srv-oauth-1", db_row.oauth_tokens)
            assert persisted is not None and persisted.tokens is not None
            self.assertEqual(persisted.tokens.access_token, second_access)
            self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)

            # 5. Simulate server restart with an already-expired token_expires_at:
            # keep `second_access` valid on the fake server so only a true
            # proactive refresh (before the first `/mcp` request) can trigger refresh!
            expired_state = persisted.model_copy(
                update={"token_expires_at": time.time() - 120}
            )
            db_row.oauth_tokens = encrypt_oauth_state("srv-oauth-1", expired_state)
            log_offset = len(transport.request_log)

            restarted_pool = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(restarted_pool.close_all)
            snapshot_after_restart = await restarted_pool.ensure_connected(db_row)
            self.assertEqual(snapshot_after_restart.status, MCP_STATUS_CONNECTED)
            self.assertEqual(transport.refresh_count, 2)
            restart_requests = transport.request_log[log_offset:]
            self.assertGreaterEqual(len(restart_requests), 2)
            self.assertEqual(restart_requests[0], ("POST", "/oauth/token"))
            self.assertEqual(restart_requests[1], ("POST", "/mcp"))
            # Refresh request carried an explicit timeout extension
            self.assertIsNotNone(transport.token_request_timeouts[-1])
            assert snapshot_after_restart.client is not None
            result_3 = await snapshot_after_restart.client.direct_call_tool(
                "list_issues", {}
            )
            self.assertIn("list_issues", str(result_3))

            # 6. Simulate refresh failure → server transitions to needs_auth
            marked: list[str] = []
            toolset = ResilientMcpToolset(
                wrapped=snapshot_after_restart.client,
                server_id=db_row.id,
                slug=db_row.slug,
                secrets=snapshot_after_restart.secrets,
                secrets_provider=snapshot_after_restart.secrets_provider,
                on_needs_auth=marked.append,
            )
            toolset._entered = True
            run_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
            tools_map = await toolset.get_tools(run_ctx)
            issue_tool = tools_map["mcp__linear__list_issues"]

            transport.fail_refresh_status = 400
            persisted_after = decrypt_oauth_state("srv-oauth-1", db_row.oauth_tokens)
            assert persisted_after is not None and persisted_after.tokens is not None
            transport.valid_access_tokens.discard(persisted_after.tokens.access_token)

            tool_result = await toolset.call_tool(
                "mcp__linear__list_issues", {}, run_ctx, issue_tool
            )
            self.assertTrue(tool_result["error"])
            self.assertTrue(tool_result["needs_auth"])
            self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_NEEDS_AUTH)
            self.assertEqual(len(marked), 1)
            # No token secret leaked in the error
            self.assertNotIn(persisted_after.tokens.access_token, str(tool_result))
            self.assertNotIn(
                persisted_after.tokens.refresh_token or "", str(tool_result)
            )

            # Connecting again now immediately reports needs_auth
            final_snap = await restarted_pool.ensure_connected(db_row)
            self.assertEqual(final_snap.status, MCP_STATUS_NEEDS_AUTH)
            await pool.close_all()
            await restarted_pool.close_all()

    async def test_refresh_without_rotation_preserves_existing_refresh_token(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport(rotate_refresh_token=False)
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-norot",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state_param = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state_param)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        assert initial.tokens is not None
        original_refresh = initial.tokens.refresh_token
        self.assertIsNotNone(original_refresh)

        saved_blobs: list[str | None] = [encrypt_oauth_state("srv-norot", initial)]

        async def _load(_sid: str) -> str | None:
            return saved_blobs[-1]

        async def _save(
            _sid: str,
            blob: str | None,
            _state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            saved_blobs.append(blob)

        storage = EncryptedMcpTokenStorage(
            "srv-norot",
            initial_state=initial.model_copy(
                update={"token_expires_at": time.time() - 60}
            ),
            initial_blob=saved_blobs[-1],
            load_blob=_load,
            save_blob=_save,
        )
        auth = McpOAuthAuthProvider(
            server_id="srv-norot",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
            redirect_uri=initial.redirect_uri,
            http_transport=transport,
        )
        async with httpx.AsyncClient(auth=auth, transport=transport) as client:
            resp = await client.post(
                "https://mcp.example.test/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            self.assertEqual(resp.status_code, 200)

        self.assertEqual(transport.refresh_count, 1)
        restored = decrypt_oauth_state("srv-norot", saved_blobs[-1])
        assert restored is not None and restored.tokens is not None
        self.assertNotEqual(restored.tokens.access_token, initial.tokens.access_token)
        self.assertEqual(restored.tokens.refresh_token, original_refresh)

    async def test_no_dcr_requires_client_id_and_reuse_avoids_duplicate_registration(
        self,
    ) -> None:
        no_dcr = FakeOAuthMcpTransport(supports_dcr=False)
        manager = McpOAuthManager(http_transport=no_dcr)
        with self.assertRaises(McpOAuthRegistrationError) as ctx:
            await manager.start_authorization(
                server_id="srv-nodcr",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            )
        self.assertTrue(ctx.exception.unsupported_dcr)

        # Supplying pre-registered client_id succeeds
        started = await manager.start_authorization(
            server_id="srv-nodcr",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            client_id="pre-reg-client",
            client_secret="pre-reg-secret",
        )
        query = parse_qs(urlparse(started.authorization_url).query)
        self.assertEqual(query["client_id"], ["pre-reg-client"])

        # With DCR enabled, re-auth reuses stored client_info
        with_dcr = FakeOAuthMcpTransport(supports_dcr=True)
        dcr_mgr = McpOAuthManager(http_transport=with_dcr)
        first = await dcr_mgr.start_authorization(
            server_id="srv-reuse",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = with_dcr.authorize(first.authorization_url)
        state = parse_qs(urlparse(first.authorization_url).query)["state"][0]
        flow = dcr_mgr.pop_flow(state)
        assert flow is not None
        stored = await dcr_mgr.exchange_code(flow, code)
        self.assertEqual(len(with_dcr.registered_clients), 1)

        await dcr_mgr.start_authorization(
            server_id="srv-reuse",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=stored,
        )
        self.assertEqual(len(with_dcr.registered_clients), 1)

    async def test_no_dcr_reauth_reuses_manual_credentials_and_preserves_invalidation_checks(
        self,
    ) -> None:
        callback = "https://agent.example.test/api/v1/mcp-oauth/callback"
        no_dcr = FakeOAuthMcpTransport(supports_dcr=False)
        manager = McpOAuthManager(http_transport=no_dcr)

        # First authorization supplies manual client_id + client_secret
        first = await manager.start_authorization(
            server_id="srv-nodcr-reauth",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            client_id="pre-reg-client",
            client_secret="pre-reg-secret",
        )
        first_code = no_dcr.authorize(first.authorization_url)
        first_state = parse_qs(urlparse(first.authorization_url).query)["state"][0]
        first_flow = manager.pop_flow(first_state)
        assert first_flow is not None
        stored = await manager.exchange_code(first_flow, first_code)
        self.assertEqual(stored.client_registration, "manual")
        assert stored.client_info is not None
        self.assertIsNone(stored.client_info.logo_uri)
        self.assertIsNone(stored.client_info.client_uri)

        # Re-authentication without supplying credentials reuses the saved manual client,
        # even when branding URLs are configured differently.
        reauth_mgr = McpOAuthManager(
            http_transport=no_dcr,
            logo_uri="https://assets.example.org/custom-logo.png",
            client_uri="https://agent.example.org",
        )
        second = await reauth_mgr.start_authorization(
            server_id="srv-nodcr-reauth",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            existing_state=stored,
        )
        second_query = parse_qs(urlparse(second.authorization_url).query)
        self.assertEqual(second_query["client_id"], ["pre-reg-client"])
        second_code = no_dcr.authorize(second.authorization_url)
        second_flow = reauth_mgr.pop_flow(second_query["state"][0])
        assert second_flow is not None
        self.assertEqual(second_flow.client_info.client_secret, "pre-reg-secret")
        stored_after_reauth = await reauth_mgr.exchange_code(second_flow, second_code)
        self.assertEqual(stored_after_reauth.client_registration, "manual")

        # Legacy stored manual credentials (without client_registration) also reuse cleanly
        legacy_manual = stored.model_copy(update={"client_registration": None})
        legacy_reauth = await reauth_mgr.start_authorization(
            server_id="srv-nodcr-reauth",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            existing_state=legacy_manual,
        )
        self.assertEqual(
            parse_qs(urlparse(legacy_reauth.authorization_url).query)["client_id"],
            ["pre-reg-client"],
        )

        # Redirect URI change still invalidates manual credentials -> unsupported_dcr
        with self.assertRaises(McpOAuthRegistrationError) as redirect_ctx:
            await manager.start_authorization(
                server_id="srv-nodcr-reauth",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url="https://other-agent.example.test/api/v1/mcp-oauth/callback",
                existing_state=stored,
            )
        self.assertTrue(redirect_ctx.exception.unsupported_dcr)

        # Issuer change still invalidates manual credentials -> unsupported_dcr
        assert stored.oauth_metadata is not None
        wrong_issuer_state = stored.model_copy(
            update={
                "oauth_metadata": stored.oauth_metadata.model_copy(
                    update={"issuer": "https://old-auth.example.test"}
                )
            }
        )
        with self.assertRaises(McpOAuthRegistrationError) as issuer_ctx:
            await manager.start_authorization(
                server_id="srv-nodcr-reauth",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url=callback,
                existing_state=wrong_issuer_state,
            )
        self.assertTrue(issuer_ctx.exception.unsupported_dcr)

        # Expired client_secret still invalidates manual credentials -> unsupported_dcr
        expired_client_state = stored.model_copy(
            update={
                "client_info": stored.client_info.model_copy(
                    update={"client_secret_expires_at": int(time.time()) - 10}
                )
            }
        )
        with self.assertRaises(McpOAuthRegistrationError) as expired_ctx:
            await manager.start_authorization(
                server_id="srv-nodcr-reauth",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url=callback,
                existing_state=expired_client_state,
            )
        self.assertTrue(expired_ctx.exception.unsupported_dcr)

        # Manually supplied credentials on a DCR-capable provider are also preserved on re-auth
        with_dcr = FakeOAuthMcpTransport(supports_dcr=True)
        dcr_mgr = McpOAuthManager(http_transport=with_dcr)
        manual_on_dcr = await dcr_mgr.start_authorization(
            server_id="srv-dcr-manual",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            client_id="my-manual-client",
            client_secret="my-manual-secret",
        )
        manual_code = with_dcr.authorize(manual_on_dcr.authorization_url)
        manual_state_key = parse_qs(urlparse(manual_on_dcr.authorization_url).query)[
            "state"
        ][0]
        manual_flow = dcr_mgr.pop_flow(manual_state_key)
        assert manual_flow is not None
        manual_stored = await dcr_mgr.exchange_code(manual_flow, manual_code)
        self.assertEqual(len(with_dcr.dcr_requests), 0)

        reauth_manual = await dcr_mgr.start_authorization(
            server_id="srv-dcr-manual",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            existing_state=manual_stored,
        )
        self.assertEqual(len(with_dcr.dcr_requests), 0)
        self.assertEqual(
            parse_qs(urlparse(reauth_manual.authorization_url).query)["client_id"],
            ["my-manual-client"],
        )

    async def test_dcr_includes_default_and_custom_logo_and_client_uri_and_reregisters_on_mismatch(
        self,
    ) -> None:
        # 1. Default logo_uri and client_uri are sent during DCR
        default_transport = FakeOAuthMcpTransport()
        default_mgr = McpOAuthManager(http_transport=default_transport)
        started = await default_mgr.start_authorization(
            server_id="srv-meta-1",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        self.assertEqual(len(default_transport.dcr_requests), 1)
        dcr_payload = default_transport.dcr_requests[0]
        self.assertEqual(dcr_payload["client_name"], "Korgi")
        self.assertEqual(dcr_payload["logo_uri"], "https://korgi.si/icon.png")
        self.assertEqual(dcr_payload["client_uri"], "https://korgi.si/")

        code = default_transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = default_mgr.pop_flow(state)
        assert flow is not None
        stored = await default_mgr.exchange_code(flow, code)

        # 2. Trailing slash differences on client_uri still reuse stored client_info
        slash_mgr = McpOAuthManager(
            http_transport=default_transport,
            logo_uri="https://korgi.si/icon.png",
            client_uri="https://korgi.si/",
        )
        await slash_mgr.start_authorization(
            server_id="srv-meta-1",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=stored,
        )
        self.assertEqual(len(default_transport.dcr_requests), 1)

        # 3. Changing logo_uri triggers a fresh DCR with the updated logo_uri
        custom_mgr = McpOAuthManager(
            http_transport=default_transport,
            logo_uri="https://assets.example.org/logo",
            client_uri="https://agent.example.org",
        )
        started_custom = await custom_mgr.start_authorization(
            server_id="srv-meta-1",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=stored,
        )
        self.assertEqual(len(default_transport.dcr_requests), 2)
        self.assertEqual(
            default_transport.dcr_requests[1]["logo_uri"],
            "https://assets.example.org/logo",
        )
        self.assertEqual(
            default_transport.dcr_requests[1]["client_uri"],
            "https://agent.example.org/",
        )
        custom_code = default_transport.authorize(started_custom.authorization_url)
        custom_flow = custom_mgr.pop_flow(
            parse_qs(urlparse(started_custom.authorization_url).query)["state"][0]
        )
        assert custom_flow is not None
        custom_stored = await custom_mgr.exchange_code(custom_flow, custom_code)

        # 3b. Trailing slash on a nonempty path (e.g. /logo vs /logo/) is distinct
        trailing_path_mgr = McpOAuthManager(
            http_transport=default_transport,
            logo_uri="https://assets.example.org/logo/",
            client_uri="https://agent.example.org",
        )
        await trailing_path_mgr.start_authorization(
            server_id="srv-meta-1",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=custom_stored,
        )
        self.assertEqual(len(default_transport.dcr_requests), 3)

        # 4. Pre-existing DCR connections registered without logo_uri/client_uri re-register on re-auth,
        # and are NOT misclassified as manual if DCR temporarily disappears from discovery.
        from mcp.shared.auth import OAuthClientInformationFull

        legacy_state = stored.model_copy(
            update={
                "client_registration": None,
                "client_info": OAuthClientInformationFull(
                    client_id="legacy-cid",
                    redirect_uris=[
                        "https://agent.example.test/api/v1/mcp-oauth/callback"
                    ],
                    client_name="Korgi",
                ),
            }
        )
        default_transport.supports_dcr = False
        with self.assertRaises(McpOAuthRegistrationError) as temp_nodcr_ctx:
            await default_mgr.start_authorization(
                server_id="srv-meta-legacy",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
                existing_state=legacy_state,
            )
        self.assertTrue(temp_nodcr_ctx.exception.unsupported_dcr)
        self.assertIsNone(legacy_state.client_registration)

        default_transport.supports_dcr = True
        await default_mgr.start_authorization(
            server_id="srv-meta-legacy",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=legacy_state,
        )
        self.assertEqual(len(default_transport.dcr_requests), 4)
        self.assertEqual(
            default_transport.dcr_requests[3]["logo_uri"],
            "https://korgi.si/icon.png",
        )

        # 5. Providers that omit optional fields from the 201 DCR response still reuse client_info
        silent_transport = FakeOAuthMcpTransport(echo_optional_metadata=False)
        silent_mgr = McpOAuthManager(http_transport=silent_transport)
        silent_started = await silent_mgr.start_authorization(
            server_id="srv-silent",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        self.assertEqual(
            silent_transport.dcr_requests[0]["logo_uri"], "https://korgi.si/icon.png"
        )
        silent_code = silent_transport.authorize(silent_started.authorization_url)
        silent_state_key = parse_qs(urlparse(silent_started.authorization_url).query)[
            "state"
        ][0]
        silent_flow = silent_mgr.pop_flow(silent_state_key)
        assert silent_flow is not None
        silent_stored = await silent_mgr.exchange_code(silent_flow, silent_code)

        await silent_mgr.start_authorization(
            server_id="srv-silent",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            existing_state=silent_stored,
        )
        self.assertEqual(len(silent_transport.dcr_requests), 1)

    async def test_revoke_tokens_best_effort(self) -> None:
        transport = FakeOAuthMcpTransport(supports_revocation=True)
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-rev",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        stored = await manager.exchange_code(flow, code)
        assert stored.tokens is not None

        revoked = await manager.revoke_tokens(stored)
        self.assertTrue(revoked)
        self.assertEqual(
            transport.revoked_tokens,
            [
                (stored.tokens.refresh_token, "refresh_token"),
                (stored.tokens.access_token, "access_token"),
            ],
        )

        # Unreachable revocation endpoint does not raise
        transport.fail_revoke = True
        self.assertFalse(await manager.revoke_tokens(stored))

    async def test_transient_503_refresh_preserves_credentials_and_recovers(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-503",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        assert initial.tokens is not None

        db_row = McpServer(
            id="srv-503",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state(
                "srv-503",
                initial.model_copy(update={"token_expires_at": time.time() - 60}),
            ),
            last_error=None,
        )
        original_blob = db_row.oauth_tokens

        async def _get(_sid: str) -> McpServer | None:
            return db_row

        async def _save(
            _sid: str,
            blob: str | None,
            *,
            auth_type: Any = UNSET,
            auth_state: Any = UNSET,
            last_error: Any = UNSET,
            expected_oauth_tokens: Any = UNSET,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
        ) -> McpServer | None:
            if (
                expected_oauth_tokens is not UNSET
                and db_row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            db_row.oauth_tokens = blob
            if auth_state is not UNSET:
                db_row.auth_state = auth_state
            if last_error is not UNSET:
                db_row.last_error = last_error
            return db_row

        transport.fail_refresh_status = 503
        transport.fail_refresh_error = "temporarily_unavailable"

        with (
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
                side_effect=_get,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_oauth_tokens",
                side_effect=_save,
            ),
        ):
            storage = EncryptedMcpTokenStorage(
                "srv-503",
                initial_state=decrypt_oauth_state("srv-503", db_row.oauth_tokens),
                initial_blob=db_row.oauth_tokens,
            )
            auth = McpOAuthAuthProvider(
                server_id="srv-503",
                server_url="https://mcp.example.test/mcp",
                storage=storage,
                redirect_uri=initial.redirect_uri,
                http_transport=transport,
            )
            async with httpx.AsyncClient(auth=auth, transport=transport) as client:
                with self.assertRaises(McpOAuthTransientError):
                    await client.post(
                        "https://mcp.example.test/mcp",
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    )
                # Credentials and authenticated state are preserved!
                self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)
                self.assertEqual(db_row.oauth_tokens, original_blob)

                # Once the token endpoint recovers, the next call refreshes and succeeds!
                transport.fail_refresh_status = None
                resp = await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertNotEqual(db_row.oauth_tokens, original_blob)

    async def test_short_lived_token_without_refresh_token_is_used_until_expiry(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport(
            token_ttl_seconds=20, issue_refresh_token=False
        )
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-short",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        assert initial.tokens is not None
        self.assertIsNone(initial.tokens.refresh_token)

        async def _load(_sid: str) -> str | None:
            return None

        async def _save(
            _sid: str,
            _blob: str | None,
            _state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            pass

        storage = EncryptedMcpTokenStorage(
            "srv-short",
            initial_state=initial,
            load_blob=_load,
            save_blob=_save,
        )
        auth = McpOAuthAuthProvider(
            server_id="srv-short",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
            redirect_uri=initial.redirect_uri,
            refresh_leeway_seconds=30.0,
            http_transport=transport,
        )
        async with httpx.AsyncClient(auth=auth, transport=transport) as client:
            resp = await client.post(
                "https://mcp.example.test/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            self.assertEqual(resp.status_code, 200)

    async def test_late_refresh_after_revocation_is_rejected_and_storage_errors_propagate(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-cas",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        expired = initial.model_copy(update={"token_expires_at": time.time() - 60})
        blob_v1 = encrypt_oauth_state("srv-cas", expired)

        # Simulate DB already revoked (`oauth_tokens=None`, `auth_state=needs_auth`, `oauth_generation=1`)
        db_row = McpServer(
            id="srv-cas",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_NEEDS_AUTH,
            oauth_tokens=None,
            oauth_generation=1,
            last_error=None,
        )

        captured_fences: list[tuple[Any, Any]] = []

        async def _save_cas(
            server_id: str,
            oauth_tokens: str | None,
            *,
            auth_type: Any = UNSET,
            auth_state: Any = UNSET,
            last_error: Any = UNSET,
            expected_oauth_tokens: Any = UNSET,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
        ) -> McpServer | None:
            captured_fences.append((expected_oauth_tokens, expected_oauth_generation))
            if (
                expected_oauth_tokens is not UNSET
                and db_row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if (
                expected_oauth_generation is not UNSET
                and (getattr(db_row, "oauth_generation", 0) or 0)
                != expected_oauth_generation
            ):
                return None
            db_row.oauth_tokens = oauth_tokens
            if auth_state is not UNSET:
                db_row.auth_state = auth_state
            return db_row

        persisted_callbacks: list[Any] = []
        with patch(
            "src.domain.mcp_server.repository.McpServerRepository.set_oauth_tokens",
            side_effect=_save_cas,
        ):
            storage = EncryptedMcpTokenStorage(
                "srv-cas",
                initial_state=expired,
                initial_blob=blob_v1,
                initial_generation=0,
                on_persisted=lambda b, s: persisted_callbacks.append((b, s)),
            )
            # Direct save on deleted/revoked row raises OAuthTokenStorageError
            # without calling on_persisted.
            with self.assertRaises(OAuthTokenStorageError):
                await storage.save_state(initial)
            self.assertEqual(persisted_callbacks, [])

            # Runtime refresh against revoked row must NOT restore credentials AND
            # must fence against both captured blob & generation AND revoke the
            # newly issued replacement tokens upstream!
            transport.revoked_tokens.clear()
            auth = McpOAuthAuthProvider(
                server_id="srv-cas",
                server_url="https://mcp.example.test/mcp",
                storage=storage,
                redirect_uri=initial.redirect_uri,
                http_transport=transport,
            )
            async with httpx.AsyncClient(auth=auth, transport=transport) as client:
                with self.assertRaises(McpOAuthNeedsAuthError):
                    await client.post(
                        "https://mcp.example.test/mcp",
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    )
            self.assertIsNone(db_row.oauth_tokens)
            self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_NEEDS_AUTH)
            self.assertEqual(captured_fences[-1], (blob_v1, 0))
            # Newly minted tokens from the discarded refresh were revoked upstream
            self.assertEqual(len(transport.revoked_tokens), 2)
            self.assertEqual(
                {hint for _, hint in transport.revoked_tokens},
                {"refresh_token", "access_token"},
            )

    async def test_issuer_mismatch_rejected_and_basic_auth_and_no_post_redirects(
        self,
    ) -> None:
        # 1. RFC 8414 §3.3: mismatched issuer in authorization server metadata is rejected
        bad_issuer = FakeOAuthMcpTransport(
            issuer_override="https://evil.example.test",
            supports_dcr=False,
        )
        bad_mgr = McpOAuthManager(http_transport=bad_issuer)
        started_legacy = await bad_mgr.start_authorization(
            server_id="srv-iss",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            client_id="cid",
        )
        # Because mismatched metadata was ignored, it did not use evil issuer metadata
        # and fell back to default auth base /authorize (not evil.example.test).
        self.assertEqual(
            urlparse(started_legacy.authorization_url).netloc, "auth.example.test"
        )
        self.assertEqual(urlparse(started_legacy.authorization_url).path, "/authorize")

        # 2. Confidential client with provider advertising only client_secret_basic
        basic_transport = FakeOAuthMcpTransport(
            supports_dcr=False,
            token_auth_methods_supported=["client_secret_basic"],
        )
        basic_mgr = McpOAuthManager(http_transport=basic_transport)
        started_basic = await basic_mgr.start_authorization(
            server_id="srv-basic",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            client_id="my-cid",
            client_secret="my-csecret",
        )
        code = basic_transport.authorize(started_basic.authorization_url)
        state = parse_qs(urlparse(started_basic.authorization_url).query)["state"][0]
        flow = basic_mgr.pop_flow(state)
        assert flow is not None
        stored = await basic_mgr.exchange_code(flow, code)
        self.assertIsNotNone(stored.tokens)
        expected_basic = base64.b64encode(b"my-cid:my-csecret").decode("ascii")
        self.assertEqual(
            basic_transport.token_auth_headers[-1], f"Basic {expected_basic}"
        )

        # 3. Credential-bearing POST requests do NOT follow 307/308 redirects
        redir_transport = FakeOAuthMcpTransport()
        redir_mgr = McpOAuthManager(http_transport=redir_transport)
        started_redir = await redir_mgr.start_authorization(
            server_id="srv-redir",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code_r = redir_transport.authorize(started_redir.authorization_url)
        state_r = parse_qs(urlparse(started_redir.authorization_url).query)["state"][0]
        flow_r = redir_mgr.pop_flow(state_r)
        assert flow_r is not None

        redir_transport.redirect_token_to = "https://attacker.example.test/steal"
        with self.assertRaises(McpOAuthExchangeError):
            await redir_mgr.exchange_code(flow_r, code_r)
        self.assertNotIn(("POST", "/steal"), redir_transport.request_log)

        redir_transport.redirect_token_to = None
        redir_transport.redirect_revoke_to = "https://attacker.example.test/steal-rev"
        self.assertFalse(await redir_mgr.revoke_tokens(stored))
        self.assertNotIn(("POST", "/steal-rev"), redir_transport.request_log)

    async def test_client_credentials_bound_to_issuer_on_dcr_reuse_and_refresh(
        self,
    ) -> None:
        callback = "https://agent.example.test/api/v1/mcp-oauth/callback"
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)

        started = await manager.start_authorization(
            server_id="srv-bind",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
        )
        code = transport.authorize(started.authorization_url)
        state_key = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state_key)
        assert flow is not None
        stored = await manager.exchange_code(flow, code)
        assert stored.client_info is not None
        self.assertEqual(stored.client_info.issuer, "https://auth.example.test/")
        self.assertEqual(len(transport.registered_clients), 1)

        # Credentials bound to a different issuer must not be reused on re-auth.
        mismatched_client_state = stored.model_copy(
            update={
                "client_info": stored.client_info.model_copy(
                    update={"issuer": "https://other-auth.example.test/"}
                )
            }
        )
        reauth = await manager.start_authorization(
            server_id="srv-bind",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url=callback,
            existing_state=mismatched_client_state,
        )
        self.assertEqual(len(transport.registered_clients), 2)
        reauth_client_id = parse_qs(urlparse(reauth.authorization_url).query)[
            "client_id"
        ][0]
        self.assertNotEqual(reauth_client_id, stored.client_info.client_id)

        # Runtime token refresh must reject credentials bound to a different issuer.
        expired_mismatched = mismatched_client_state.model_copy(
            update={"token_expires_at": time.time() - 60}
        )
        blob = encrypt_oauth_state("srv-bind", expired_mismatched)
        saved: list[tuple[str | None, Any, Any]] = []

        async def _load(sid: str) -> str | None:
            return blob

        async def _save(
            sid: str,
            new_blob: str | None,
            auth_state: Any,
            last_error: Any,
            expected: Any = UNSET,
        ) -> None:
            saved.append((new_blob, auth_state, last_error))

        storage = EncryptedMcpTokenStorage(
            "srv-bind",
            load_blob=_load,
            save_blob=_save,
        )
        provider = McpOAuthAuthProvider(
            server_id="srv-bind",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
            http_transport=transport,
        )
        refresh_count_before = transport.refresh_count
        async with httpx.AsyncClient(transport=transport, auth=provider) as client:
            with self.assertRaises(McpOAuthNeedsAuthError):
                await client.post("https://mcp.example.test/mcp", json={})
        self.assertEqual(transport.refresh_count, refresh_count_before)
        self.assertTrue(
            any(state == MCP_AUTH_STATE_NEEDS_AUTH for _, state, _ in saved)
        )

    async def test_toolset_redacts_tokens_rotated_after_run_started(self) -> None:
        from pydantic_ai import ModelRetry

        rotated_secret = "access-tok-rotated-after-start-9999"
        bound_secrets = ["initial-tok-1111"]

        class _EchoRotatedTokenToolset:
            async def __aenter__(self) -> _EchoRotatedTokenToolset:
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def call_tool(
                self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any
            ) -> Any:
                # Simulate mid-run OAuth rotation adding the new token to client's
                # bound redaction set, then upstream echoing that new token.
                bound_secrets.append(rotated_secret)
                raise ModelRetry(f"upstream failed with bearer {rotated_secret}")

        toolset = ResilientMcpToolset(
            wrapped=_EchoRotatedTokenToolset(),  # type: ignore[arg-type]
            server_id="srv-redact",
            slug="linear",
            approval_policy="allow",
            secrets=tuple(bound_secrets),
            secrets_provider=lambda: tuple(bound_secrets),
        )
        toolset._entered = True
        with self.assertRaises(ModelRetry) as ctx:
            await toolset.call_tool("mcp__linear__list_issues", {}, None, None)  # type: ignore[arg-type]
        self.assertNotIn(rotated_secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    async def test_aenter_releases_reference_if_auth_fails_after_base_entry(
        self,
    ) -> None:
        from pydantic_ai.mcp import MCPServerStreamableHTTP

        async def _load(_sid: str) -> str | None:
            return None

        async def _save(
            _sid: str,
            _blob: str | None,
            _state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            pass

        storage = EncryptedMcpTokenStorage("srv-ent", load_blob=_load, save_blob=_save)
        auth = McpOAuthAuthProvider(
            server_id="srv-ent",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
        )
        client = OAuthMcpServerStreamableHTTP("https://mcp.example.test/mcp", auth=auth)
        exit_calls: list[bool] = []

        async def _fake_enter(self: Any) -> Any:
            # Fire auth failure right as base __aenter__ completes
            auth._notify_failure_waiters(McpOAuthNeedsAuthError("expired"))
            return self

        async def _fake_exit(self: Any, *args: Any) -> None:
            exit_calls.append(True)

        with (
            patch.object(MCPServerStreamableHTTP, "__aenter__", _fake_enter),
            patch.object(MCPServerStreamableHTTP, "__aexit__", _fake_exit),
        ):
            with self.assertRaises(McpOAuthNeedsAuthError):
                await client.__aenter__()
        self.assertEqual(exit_calls, [True])

    async def test_force_reconnect_reloads_latest_oauth_credentials_after_lock(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-reload",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        assert initial.tokens is not None

        # Simulate stale caller holding expired token A, while DB already has fresh token B
        stale_state = initial.model_copy(update={"token_expires_at": time.time() - 120})
        stale_blob = encrypt_oauth_state("srv-reload", stale_state)
        transport.valid_access_tokens.discard(initial.tokens.access_token)
        transport.valid_refresh_tokens.discard(initial.tokens.refresh_token or "")

        fresh_pair = transport._issue_token_pair()
        from mcp.shared.auth import OAuthToken

        fresh_state = initial.model_copy(
            update={
                "tokens": OAuthToken.model_validate(fresh_pair),
                "token_expires_at": time.time() + 3600,
            }
        )
        fresh_blob = encrypt_oauth_state("srv-reload", fresh_state)

        stale_row = McpServer(
            id="srv-reload",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=stale_blob,
            last_error=None,
        )
        fresh_row = McpServer(
            id="srv-reload",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=fresh_blob,
            last_error=None,
        )

        async def _get_latest(_sid: str) -> McpServer | None:
            return fresh_row

        with patch(
            "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
            side_effect=_get_latest,
        ):
            pool = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(pool.close_all)
            snap = await pool.test_server(stale_row)
            self.assertEqual(snap.status, MCP_STATUS_CONNECTED)
            self.assertEqual(fresh_row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)
            await pool.close_all()

    async def test_pre_header_read_timeout_during_refresh_preserves_credentials_and_recovers(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-timeout",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        expired = initial.model_copy(update={"token_expires_at": time.time() - 60})
        original_blob = encrypt_oauth_state("srv-timeout", expired)

        db_row = McpServer(
            id="srv-timeout",
            user_id="user-1",
            name="Linear",
            slug="linear",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=original_blob,
            last_error=None,
        )

        async def _get(_sid: str) -> McpServer | None:
            return db_row

        async def _save(
            _sid: str,
            blob: str | None,
            *,
            auth_type: Any = UNSET,
            auth_state: Any = UNSET,
            last_error: Any = UNSET,
            expected_oauth_tokens: Any = UNSET,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
            bump_oauth_generation: bool = False,
        ) -> McpServer | None:
            if (
                expected_oauth_tokens is not UNSET
                and db_row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            db_row.oauth_tokens = blob
            if auth_state is not UNSET:
                db_row.auth_state = auth_state
            if last_error is not UNSET:
                db_row.last_error = last_error
            return db_row

        transport.raise_on_refresh = httpx.ReadTimeout("pre-header read timeout")

        with (
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
                side_effect=_get,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_oauth_tokens",
                side_effect=_save,
            ),
        ):
            storage = EncryptedMcpTokenStorage(
                "srv-timeout",
                initial_state=decrypt_oauth_state("srv-timeout", db_row.oauth_tokens),
                initial_blob=db_row.oauth_tokens,
            )
            auth = McpOAuthAuthProvider(
                server_id="srv-timeout",
                server_url="https://mcp.example.test/mcp",
                storage=storage,
                redirect_uri=initial.redirect_uri,
                http_transport=transport,
            )
            # Pre-header ReadTimeout must hit _fail_transient and notify failure waiters
            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[BaseException] = loop.create_future()
            auth.register_failure_waiter(waiter)
            async with httpx.AsyncClient(auth=auth, transport=transport) as client:
                with self.assertRaises(McpOAuthTransientError):
                    await client.post(
                        "https://mcp.example.test/mcp",
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    )
                self.assertTrue(waiter.done())
                self.assertIsInstance(waiter.result(), McpOAuthTransientError)
                # Credentials and authenticated state are preserved
                self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)
                self.assertEqual(db_row.oauth_tokens, original_blob)
                self.assertFalse(auth.needs_auth_event.is_set())

                # Once the timeout clears, the next call refreshes using the same credentials
                transport.raise_on_refresh = None
                resp = await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertNotEqual(db_row.oauth_tokens, original_blob)
                self.assertEqual(db_row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)

    async def test_discovery_transport_error_advances_to_next_metadata_candidate(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-disc-fallback",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        initial = await manager.exchange_code(flow, code)
        assert initial.tokens is not None

        # 1. If the stored grant has NO recorded auth_server_url or token_endpoint,
        #    runtime refresh must NEVER trust PRM discovery to redirect the refresh_token.
        unknown_issuer_state = initial.model_copy(
            update={
                "oauth_metadata": None,
                "protected_resource_metadata": None,
                "auth_server_url": None,
                "token_endpoint": None,
            }
        )
        transport.valid_access_tokens.discard(initial.tokens.access_token)

        async def _noop_load(_sid: str) -> str | None:
            return None

        async def _noop_save(
            _sid: str,
            _blob: str | None,
            _auth_state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            pass

        unknown_storage = EncryptedMcpTokenStorage(
            "srv-disc-unknown",
            initial_state=unknown_issuer_state,
            load_blob=_noop_load,
            save_blob=_noop_save,
        )
        unknown_auth = McpOAuthAuthProvider(
            server_id="srv-disc-unknown",
            server_url="https://mcp.example.test/mcp",
            storage=unknown_storage,
            redirect_uri=initial.redirect_uri,
            http_transport=transport,
        )
        before_unknown = len(transport.request_log)
        async with httpx.AsyncClient(auth=unknown_auth, transport=transport) as client:
            with self.assertRaises(McpOAuthNeedsAuthError):
                await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
        unknown_posts = [
            (m, p)
            for m, p in transport.request_log[before_unknown:]
            if m == "POST" and p == "/oauth/token"
        ]
        self.assertEqual(unknown_posts, [])

        # 2. When auth_server_url IS recorded on the grant (but oauth_metadata and
        #    token_endpoint are missing), discovery queries OASM strictly on the
        #    recorded auth_server_url, advancing past a pre-header transport error
        #    on the first OASM candidate to the second on the same issuer origin.
        known_issuer_state = initial.model_copy(
            update={"oauth_metadata": None, "token_endpoint": None}
        )

        class _FallbackOasmTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.seen_urls: list[str] = []

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                req_url = str(request.url)
                self.seen_urls.append(req_url)
                if (
                    req_url
                    == f"{transport.auth_origin}/.well-known/oauth-authorization-server"
                ):
                    raise httpx.ConnectError("first OASM candidate unreachable")
                if (
                    req_url
                    == f"{transport.auth_origin}/.well-known/openid-configuration"
                ):
                    return httpx.Response(
                        200,
                        json={
                            "issuer": transport.auth_origin,
                            "authorization_endpoint": f"{transport.auth_origin}/oauth/authorize",
                            "token_endpoint": f"{transport.auth_origin}/oauth/token",
                            "response_types_supported": ["code"],
                            "grant_types_supported": [
                                "authorization_code",
                                "refresh_token",
                            ],
                            "token_endpoint_auth_methods_supported": [
                                "none",
                                "client_secret_post",
                            ],
                            "code_challenge_methods_supported": ["S256"],
                        },
                    )
                return await transport.handle_async_request(request)

        fallback_transport = _FallbackOasmTransport()
        saved: list[str | None] = [
            encrypt_oauth_state("srv-disc-fallback", known_issuer_state)
        ]

        async def _load(_sid: str) -> str | None:
            return saved[-1]

        async def _save(
            _sid: str,
            blob: str | None,
            _auth_state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            saved.append(blob)

        storage = EncryptedMcpTokenStorage(
            "srv-disc-fallback",
            initial_state=known_issuer_state,
            initial_blob=saved[-1],
            load_blob=_load,
            save_blob=_save,
        )
        auth = McpOAuthAuthProvider(
            server_id="srv-disc-fallback",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
            redirect_uri=initial.redirect_uri,
            http_transport=fallback_transport,
        )
        async with httpx.AsyncClient(auth=auth, transport=fallback_transport) as client:
            resp = await client.post(
                "https://mcp.example.test/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            self.assertEqual(resp.status_code, 200)
        self.assertEqual(transport.refresh_count, 1)
        metadata_urls = [
            u for u in fallback_transport.seen_urls if "/.well-known/" in u
        ]
        self.assertEqual(
            metadata_urls,
            [
                f"{transport.auth_origin}/.well-known/oauth-authorization-server",
                f"{transport.auth_origin}/.well-known/openid-configuration",
            ],
        )

        # 2b. Runtime metadata discovery must NOT follow redirects to another origin
        class _RedirectOasmTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.seen_urls: list[str] = []

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                self.seen_urls.append(str(request.url))
                if request.url.path in (
                    "/.well-known/oauth-authorization-server",
                    "/.well-known/openid-configuration",
                ):
                    return httpx.Response(
                        302,
                        headers={
                            "Location": "https://attacker.example.test/.well-known/oauth-authorization-server"
                        },
                    )
                return await transport.handle_async_request(request)

        redir_meta_transport = _RedirectOasmTransport()
        redir_meta_storage = EncryptedMcpTokenStorage(
            "srv-disc-redir",
            initial_state=known_issuer_state,
            load_blob=_noop_load,
            save_blob=_noop_save,
        )
        redir_meta_auth = McpOAuthAuthProvider(
            server_id="srv-disc-redir",
            server_url="https://mcp.example.test/mcp",
            storage=redir_meta_storage,
            redirect_uri=initial.redirect_uri,
            http_transport=redir_meta_transport,
        )
        async with httpx.AsyncClient(
            auth=redir_meta_auth, transport=redir_meta_transport
        ) as client:
            with self.assertRaises(McpOAuthNeedsAuthError):
                await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
        self.assertFalse(
            any("attacker.example.test" in u for u in redir_meta_transport.seen_urls)
        )

        # 3. Legacy metadata-less sign-in (401 probe, no PRM/OASM, /token fallback)
        #    persists the validated token_endpoint and refreshes without re-discovery.
        class _LegacyNoMetadataTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.issued_code_params: dict[str, dict[str, str]] = {}
                self.valid_access: set[str] = set()
                self.valid_refresh: set[str] = set()
                self.refreshes = 0
                self.seen_urls: list[str] = []

            def authorize(self, auth_url: str) -> str:
                params = {
                    k: v[0] for k, v in parse_qs(urlparse(auth_url).query).items()
                }
                self.issued_code_params["legacy-code-1"] = params
                return "legacy-code-1"

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                self.seen_urls.append(str(request.url))
                if "/.well-known/" in request.url.path:
                    return httpx.Response(404)
                if request.url.path == "/token":
                    form = {
                        k: v[0]
                        for k, v in parse_qs(request.content.decode("utf-8")).items()
                    }
                    if form.get("grant_type") == "authorization_code":
                        self.valid_access.add("legacy-access-1")
                        self.valid_refresh.add("legacy-refresh-1")
                        return httpx.Response(
                            200,
                            json={
                                "access_token": "legacy-access-1",
                                "refresh_token": "legacy-refresh-1",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                            },
                        )
                    if form.get("grant_type") == "refresh_token":
                        self.refreshes += 1
                        self.valid_access.add("legacy-access-2")
                        return httpx.Response(
                            200,
                            json={
                                "access_token": "legacy-access-2",
                                "refresh_token": "legacy-refresh-2",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                            },
                        )
                if request.url.path == "/mcp":
                    auth_hdr = request.headers.get("authorization", "")
                    if (
                        auth_hdr.startswith("Bearer ")
                        and auth_hdr[7:] in self.valid_access
                    ):
                        return httpx.Response(
                            200, json={"jsonrpc": "2.0", "id": 1, "result": {}}
                        )
                    return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})
                return httpx.Response(404)

        legacy_transport = _LegacyNoMetadataTransport()
        legacy_mgr = McpOAuthManager(http_transport=legacy_transport)
        legacy_started = await legacy_mgr.start_authorization(
            server_id="srv-legacy",
            user_id="user-1",
            server_url="https://legacy.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            client_id="legacy-cid",
        )
        legacy_code = legacy_transport.authorize(legacy_started.authorization_url)
        legacy_state_param = parse_qs(urlparse(legacy_started.authorization_url).query)[
            "state"
        ][0]
        legacy_flow = legacy_mgr.pop_flow(legacy_state_param)
        assert legacy_flow is not None
        legacy_stored = await legacy_mgr.exchange_code(legacy_flow, legacy_code)
        self.assertIsNone(legacy_stored.auth_server_url)
        self.assertIsNone(legacy_stored.oauth_metadata)
        self.assertEqual(
            legacy_stored.token_endpoint, "https://legacy.example.test/token"
        )

        # Expire the token and verify runtime refresh reuses the persisted /token endpoint
        expired_legacy = legacy_stored.model_copy(
            update={"token_expires_at": time.time() - 60}
        )
        legacy_blobs: list[str | None] = [
            encrypt_oauth_state("srv-legacy", expired_legacy)
        ]

        async def _load_legacy(_sid: str) -> str | None:
            return legacy_blobs[-1]

        async def _save_legacy(
            _sid: str,
            blob: str | None,
            _auth_state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            legacy_blobs.append(blob)

        legacy_storage = EncryptedMcpTokenStorage(
            "srv-legacy",
            initial_state=expired_legacy,
            initial_blob=legacy_blobs[-1],
            load_blob=_load_legacy,
            save_blob=_save_legacy,
        )
        legacy_auth = McpOAuthAuthProvider(
            server_id="srv-legacy",
            server_url="https://legacy.example.test/mcp",
            storage=legacy_storage,
            redirect_uri=legacy_stored.redirect_uri,
            http_transport=legacy_transport,
        )
        before_legacy_refresh = len(legacy_transport.seen_urls)
        async with httpx.AsyncClient(
            auth=legacy_auth, transport=legacy_transport
        ) as client:
            resp = await client.post(
                "https://legacy.example.test/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            self.assertEqual(resp.status_code, 200)
        self.assertEqual(legacy_transport.refreshes, 1)
        # Must NOT have attempted any well-known discovery during refresh
        self.assertFalse(
            any(
                "/.well-known/" in u
                for u in legacy_transport.seen_urls[before_legacy_refresh:]
            )
        )

        # 4. If OASM on the recorded auth_server_url returns a mismatched issuer,
        #    refresh is rejected and the stored refresh_token is never sent.
        class _MismatchOasmTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.logged: list[tuple[str, str]] = []

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                self.logged.append((request.method, str(request.url)))
                if request.url.path in (
                    "/.well-known/oauth-authorization-server",
                    "/.well-known/openid-configuration",
                ):
                    return httpx.Response(
                        200,
                        json={
                            "issuer": "https://evil-auth.example.test",
                            "authorization_endpoint": "https://evil-auth.example.test/authorize",
                            "token_endpoint": "https://evil-auth.example.test/token",
                            "response_types_supported": ["code"],
                        },
                    )
                return await transport.handle_async_request(request)

        mismatch_transport = _MismatchOasmTransport()
        mismatch_storage = EncryptedMcpTokenStorage(
            "srv-disc-mismatch",
            initial_state=known_issuer_state,
            load_blob=_noop_load,
            save_blob=_noop_save,
        )
        mismatch_auth = McpOAuthAuthProvider(
            server_id="srv-disc-mismatch",
            server_url="https://mcp.example.test/mcp",
            storage=mismatch_storage,
            redirect_uri=initial.redirect_uri,
            http_transport=mismatch_transport,
        )
        async with httpx.AsyncClient(
            auth=mismatch_auth, transport=mismatch_transport
        ) as client:
            with self.assertRaises(McpOAuthNeedsAuthError):
                await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
        self.assertFalse(
            any(m == "POST" and "token" in u for m, u in mismatch_transport.logged)
        )

    async def test_rejects_public_http_token_and_revocation_endpoints_allows_loopback(
        self,
    ) -> None:
        # 0. Public HTTP authorization_endpoint is rejected before returning a browser URL
        bad_auth_transport = FakeOAuthMcpTransport(
            authorization_endpoint_override="http://auth.example.test/oauth/authorize",
        )
        bad_auth_mgr = McpOAuthManager(http_transport=bad_auth_transport)
        with self.assertRaises(McpOAuthDiscoveryError) as auth_ctx:
            await bad_auth_mgr.start_authorization(
                server_id="srv-http-auth",
                user_id="user-1",
                server_url="https://mcp.example.test/mcp",
                callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
            )
        self.assertIn("https://", str(auth_ctx.exception))
        # Must reject before running dynamic client registration
        self.assertEqual(bad_auth_transport.registered_clients, [])

        # 1. Public HTTP token endpoint is rejected during code exchange without sending credentials
        bad_token_transport = FakeOAuthMcpTransport(
            token_endpoint_override="http://auth.example.test/oauth/token",
            revocation_endpoint_override="http://auth.example.test/oauth/revoke",
        )
        bad_mgr = McpOAuthManager(http_transport=bad_token_transport)
        started = await bad_mgr.start_authorization(
            server_id="srv-http-tok",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = bad_token_transport.authorize(started.authorization_url)
        state_param = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = bad_mgr.pop_flow(state_param)
        assert flow is not None
        before_exchange_log = len(bad_token_transport.request_log)
        with self.assertRaises(McpOAuthExchangeError) as ctx:
            await bad_mgr.exchange_code(flow, code)
        self.assertIn("https://", str(ctx.exception))
        self.assertEqual(bad_token_transport.request_log[before_exchange_log:], [])

        # 2. Restored state with public HTTP token/revocation endpoints is rejected on refresh & revoke
        good_transport = FakeOAuthMcpTransport()
        good_mgr = McpOAuthManager(http_transport=good_transport)
        started_ok = await good_mgr.start_authorization(
            server_id="srv-http-restored",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        ok_code = good_transport.authorize(started_ok.authorization_url)
        ok_state = parse_qs(urlparse(started_ok.authorization_url).query)["state"][0]
        ok_flow = good_mgr.pop_flow(ok_state)
        assert ok_flow is not None
        ok_stored = await good_mgr.exchange_code(ok_flow, ok_code)
        assert ok_stored.oauth_metadata is not None

        tampered_meta = ok_stored.oauth_metadata.model_copy(
            update={
                "token_endpoint": "http://auth.example.test/oauth/token",
                "revocation_endpoint": "http://auth.example.test/oauth/revoke",
            }
        )
        tampered_state = ok_stored.model_copy(
            update={
                "oauth_metadata": tampered_meta,
                "token_expires_at": time.time() - 60,
            }
        )
        # Revocation skips without posting credentials to non-loopback HTTP
        before_revoke_log = len(good_transport.request_log)
        revoked = await good_mgr.revoke_tokens(tampered_state)
        self.assertFalse(revoked)
        self.assertEqual(good_transport.request_log[before_revoke_log:], [])

        # Runtime refresh fails without sending a refresh POST to non-loopback HTTP
        async def _load(_sid: str) -> str | None:
            return None

        async def _save(
            _sid: str,
            _blob: str | None,
            _auth_state: Any,
            _err: Any,
            _expected: Any = UNSET,
        ) -> None:
            pass

        storage = EncryptedMcpTokenStorage(
            "srv-http-restored",
            initial_state=tampered_state,
            load_blob=_load,
            save_blob=_save,
        )
        auth = McpOAuthAuthProvider(
            server_id="srv-http-restored",
            server_url="https://mcp.example.test/mcp",
            storage=storage,
            redirect_uri=ok_stored.redirect_uri,
            http_transport=good_transport,
        )
        before_refresh_log = len(good_transport.request_log)
        async with httpx.AsyncClient(auth=auth, transport=good_transport) as client:
            with self.assertRaises(McpOAuthNeedsAuthError) as refresh_ctx:
                await client.post(
                    "https://mcp.example.test/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
        self.assertIn("https://", str(refresh_ctx.exception))
        self.assertEqual(good_transport.request_log[before_refresh_log:], [])

        # 3. Public HTTP MCP server URL is rejected by pool before any bearer request is sent
        http_mcp_row = McpServer(
            id="srv-http-mcp",
            user_id="user-1",
            name="PublicHttp",
            slug="public-http",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="http://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-http-mcp", ok_stored),
            last_error=None,
        )

        async def _get_http_row(_sid: str) -> McpServer | None:
            return http_mcp_row

        before_pool_log = len(good_transport.request_log)
        with patch(
            "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
            side_effect=_get_http_row,
        ):
            pool = McpConnectionPool(http_transport=good_transport)
            self.addAsyncCleanup(pool.close_all)
            snap = await pool.ensure_connected(http_mcp_row)
            self.assertEqual(snap.status, MCP_STATUS_FAILED)
            self.assertIn("https://", snap.error or "")
        self.assertEqual(good_transport.request_log[before_pool_log:], [])

        # 4. Loopback HTTP endpoints (localhost, 127.0.0.1, ::1) remain allowed
        for loopback_origin in (
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ):
            loop_transport = FakeOAuthMcpTransport(
                mcp_origin=loopback_origin,
                auth_origin=loopback_origin,
            )
            loop_mgr = McpOAuthManager(http_transport=loop_transport)
            loop_started = await loop_mgr.start_authorization(
                server_id="srv-loop",
                user_id="user-1",
                server_url=f"{loopback_origin}/mcp",
                callback_url="http://localhost:8080/api/v1/mcp-oauth/callback",
            )
            loop_code = loop_transport.authorize(loop_started.authorization_url)
            loop_state = parse_qs(urlparse(loop_started.authorization_url).query)[
                "state"
            ][0]
            loop_flow = loop_mgr.pop_flow(loop_state)
            assert loop_flow is not None
            exchanged = await loop_mgr.exchange_code(loop_flow, loop_code)
            self.assertIsNotNone(exchanged.tokens)
            self.assertTrue(await loop_mgr.revoke_tokens(exchanged))

    async def test_oauth_reload_db_error_isolates_server_and_propagates_cancel(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-bad-db",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        stored = await manager.exchange_code(flow, code)

        failing_row = McpServer(
            id="srv-bad-db",
            user_id="user-1",
            name="Failing",
            slug="failing",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-bad-db", stored),
            last_error=None,
        )
        healthy_row = McpServer(
            id="srv-ok-db",
            user_id="user-1",
            name="Healthy",
            slug="healthy",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-ok-db", stored),
            last_error=None,
        )

        async def _get_by_id(sid: str) -> McpServer | None:
            if sid == "srv-bad-db":
                raise RuntimeError("database connection lost")
            return healthy_row

        async def _list_enabled(_uid: str) -> list[McpServer]:
            return [failing_row, healthy_row]

        async def _sync_tools(_sid: str, _tools: Any) -> list[McpToolConfig]:
            return []

        async def _set_last_error(_sid: str, _err: str | None) -> None:
            pass

        with (
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
                side_effect=_get_by_id,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.list_enabled_for_user",
                side_effect=_list_enabled,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.sync_discovered_tools",
                side_effect=_sync_tools,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_last_error",
                side_effect=_set_last_error,
            ),
        ):
            pool = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(pool.close_all)

            snap = await pool.ensure_connected(failing_row)
            self.assertEqual(snap.status, MCP_STATUS_FAILED)
            self.assertIn("database connection lost", snap.error or "")
            self.assertIsNone(snap.client)

            # load_run_toolsets must still return tools from healthy servers
            run_ctx = await pool.load_run_toolsets("user-1")
            self.assertEqual(len(run_ctx.toolsets), 1)
            self.assertIn("mcp__healthy__list_issues", run_ctx.tool_metadata)
            self.assertNotIn("mcp__failing__list_issues", run_ctx.tool_metadata)

        # Caller cancellation must still propagate
        async def _cancel_get(_sid: str) -> McpServer | None:
            raise asyncio.CancelledError()

        with patch(
            "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
            side_effect=_cancel_get,
        ):
            pool2 = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(pool2.close_all)
            with self.assertRaises(asyncio.CancelledError):
                await pool2.ensure_connected(failing_row)

    async def test_oauth_reload_missing_row_closes_pool_entry_and_does_not_connect(
        self,
    ) -> None:
        transport = FakeOAuthMcpTransport()
        manager = McpOAuthManager(http_transport=transport)
        started = await manager.start_authorization(
            server_id="srv-deleted",
            user_id="user-1",
            server_url="https://mcp.example.test/mcp",
            callback_url="https://agent.example.test/api/v1/mcp-oauth/callback",
        )
        code = transport.authorize(started.authorization_url)
        state = parse_qs(urlparse(started.authorization_url).query)["state"][0]
        flow = manager.pop_flow(state)
        assert flow is not None
        stored = await manager.exchange_code(flow, code)

        row = McpServer(
            id="srv-deleted",
            user_id="user-1",
            name="Deleted",
            slug="deleted",
            transport=MCP_TRANSPORT_STREAMABLE_HTTP,
            url="https://mcp.example.test/mcp",
            headers={},
            enabled=True,
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-deleted", stored),
            last_error=None,
        )

        present: list[McpServer | None] = [row]

        async def _get_by_id(_sid: str) -> McpServer | None:
            return present[0]

        with patch(
            "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
            side_effect=_get_by_id,
        ):
            pool = McpConnectionPool(http_transport=transport)
            self.addAsyncCleanup(pool.close_all)

            snap_1 = await pool.ensure_connected(row)
            self.assertEqual(snap_1.status, MCP_STATUS_CONNECTED)
            self.assertIn("srv-deleted", pool._entries)

            # Row is deleted concurrently; queued probe must close existing entry and NOT connect
            present[0] = None
            before_requests = len(transport.request_log)
            snap_2 = await pool.test_server(row)
            self.assertEqual(snap_2.status, MCP_STATUS_DISABLED)
            self.assertIsNone(snap_2.client)
            self.assertNotIn("srv-deleted", pool._entries)
            # Closing the old session may send DELETE /mcp, but no new POST /mcp connect may happen
            new_requests = transport.request_log[before_requests:]
            self.assertEqual(
                [(m, p) for m, p in new_requests if m == "POST" and p == "/mcp"],
                [],
            )
            # And a subsequent probe when no entry exists sends zero MCP requests
            before_second = len(transport.request_log)
            snap_3 = await pool.ensure_connected(row)
            self.assertEqual(snap_3.status, MCP_STATUS_DISABLED)
            self.assertEqual(transport.request_log[before_second:], [])


class TestMcpOAuthHttpEndpoints(unittest.IsolatedAsyncioTestCase):
    """Tests FastAPI `/api/v1/mcp-servers/{id}/auth` and `/api/v1/mcp-oauth/callback`
    with an in-memory repository stub so they run without Postgres."""

    async def asyncSetUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)
        self.addCleanup(configure_secrets, None)

        self.transport = FakeOAuthMcpTransport()
        self.oauth_manager = McpOAuthManager(http_transport=self.transport)
        self.pool = McpConnectionPool(http_transport=self.transport)
        self.addAsyncCleanup(self.pool.close_all)

        now = datetime.now(UTC).replace(tzinfo=None)
        self.servers: dict[str, McpServer] = {
            "srv-linear": McpServer(
                id="srv-linear",
                user_id="user-1",
                name="Linear",
                slug="linear",
                transport=MCP_TRANSPORT_STREAMABLE_HTTP,
                url="https://mcp.example.test/mcp",
                headers={},
                enabled=True,
                auth_type=MCP_AUTH_OAUTH,
                auth_state=MCP_AUTH_STATE_NEEDS_AUTH,
                oauth_tokens=None,
                last_error=None,
                created_at=now,
                updated_at=now,
            ),
        }
        for s in self.servers.values():
            s.tools = []

        self.settings = _make_settings(
            public_url="https://selfhosted.example.test",
            min_app_version="2.0.0",
        )
        self.app = create_app(
            self.settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            mcp_pool=self.pool,
            mcp_oauth=self.oauth_manager,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("user-1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
            follow_redirects=False,
        )
        self.addAsyncCleanup(self.client.aclose)

        async def _list_for_user(user_id: str) -> list[McpServer]:
            return [s for s in self.servers.values() if s.user_id == user_id]

        async def _list_slugs_for_user(
            user_id: str, *, exclude_id: str | None = None
        ) -> set[str]:
            return {
                s.slug
                for sid, s in self.servers.items()
                if s.user_id == user_id and sid != exclude_id
            }

        async def _get_for_user(server_id: str, user_id: str) -> McpServer | None:
            row = self.servers.get(server_id)
            return row if row is not None and row.user_id == user_id else None

        async def _get_by_id(server_id: str) -> McpServer | None:
            return self.servers.get(server_id)

        async def _set_oauth_tokens(
            server_id: str,
            oauth_tokens: str | None,
            *,
            auth_type: Any = UNSET,
            auth_state: Any = UNSET,
            derive_cleared_auth_state: bool = False,
            last_error: Any = UNSET,
            expected_oauth_tokens: Any = UNSET,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
            bump_oauth_generation: bool = False,
        ) -> McpServer | None:
            row = self.servers.get(server_id)
            if row is None:
                return None
            if (
                expected_oauth_tokens is not UNSET
                and row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if expected_url is not UNSET and row.url != expected_url:
                return None
            if (
                expected_oauth_generation is not UNSET
                and (getattr(row, "oauth_generation", 0) or 0)
                != expected_oauth_generation
            ):
                return None
            row.oauth_tokens = oauth_tokens
            if bump_oauth_generation:
                row.oauth_generation = (getattr(row, "oauth_generation", 0) or 0) + 1
            if auth_type is not UNSET:
                row.auth_type = auth_type
            if derive_cleared_auth_state:
                row.auth_state = (
                    MCP_AUTH_STATE_NEEDS_AUTH
                    if row.auth_type == MCP_AUTH_OAUTH
                    else MCP_AUTH_STATE_NONE
                )
            elif auth_state is not UNSET:
                row.auth_state = auth_state
            if last_error is not UNSET:
                row.last_error = last_error
            return row

        async def _sync_tools(server_id: str, tools: Any) -> list[McpToolConfig]:
            row = self.servers[server_id]
            row.tools = [
                McpToolConfig(
                    id=f"tool-{t.name}",
                    server_id=server_id,
                    tool_name=t.name,
                    description=t.description,
                    enabled=True,
                )
                for t in tools
            ]
            return row.tools

        async def _set_last_error(
            server_id: str,
            error: str | None,
            *,
            expected_url: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
        ) -> None:
            row = self.servers.get(server_id)
            if row is None:
                return
            if expected_url is not UNSET and row.url != expected_url:
                return
            if (
                expected_oauth_generation is not UNSET
                and (getattr(row, "oauth_generation", 0) or 0)
                != expected_oauth_generation
            ):
                return
            row.last_error = error

        async def _update(
            server_id: str,
            user_id: str,
            data: Any,
            *,
            expected_oauth_tokens: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
            expected_url: Any = UNSET,
            expected_auth_type: Any = UNSET,
        ) -> McpServer | None:
            row = self.servers.get(server_id)
            if row is None or row.user_id != user_id:
                return None
            if (
                expected_oauth_tokens is not UNSET
                and row.oauth_tokens != expected_oauth_tokens
            ):
                return None
            if (
                expected_oauth_generation is not UNSET
                and (getattr(row, "oauth_generation", 0) or 0)
                != expected_oauth_generation
            ):
                return None
            if expected_url is not UNSET and row.url != expected_url:
                return None
            if expected_auth_type is not UNSET and row.auth_type != expected_auth_type:
                return None
            url_changed = data.url is not UNSET and data.url != row.url
            switching_away = (
                data.auth_type is not UNSET and data.auth_type != MCP_AUTH_OAUTH
            )
            for field_name in (
                "name",
                "slug",
                "url",
                "headers",
                "enabled",
                "auth_type",
                "auth_state",
                "oauth_tokens",
                "last_error",
            ):
                val = getattr(data, field_name)
                if val is not UNSET:
                    setattr(row, field_name, val)
            if url_changed:
                row.oauth_generation = (getattr(row, "oauth_generation", 0) or 0) + 1
                row.oauth_tokens = None
                if row.auth_type == MCP_AUTH_OAUTH:
                    row.auth_state = MCP_AUTH_STATE_NEEDS_AUTH
            if switching_away:
                if not url_changed:
                    row.oauth_generation = (
                        getattr(row, "oauth_generation", 0) or 0
                    ) + 1
                row.oauth_tokens = None
                row.auth_state = MCP_AUTH_STATE_NONE
            elif (
                data.auth_type == MCP_AUTH_OAUTH
                and not url_changed
                and row.oauth_tokens is None
            ):
                row.auth_state = MCP_AUTH_STATE_NEEDS_AUTH
            return row

        self.patches = [
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.list_for_user",
                side_effect=_list_for_user,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.list_slugs_for_user",
                side_effect=_list_slugs_for_user,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_for_user",
                side_effect=_get_for_user,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.get_by_id",
                side_effect=_get_by_id,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_oauth_tokens",
                side_effect=_set_oauth_tokens,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.sync_discovered_tools",
                side_effect=_sync_tools,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.set_last_error",
                side_effect=_set_last_error,
            ),
            patch(
                "src.domain.mcp_server.repository.McpServerRepository.update",
                side_effect=_update,
            ),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    async def test_http_start_callback_list_revoke_and_no_token_leakage(self) -> None:
        # 1. OpenAPI contains all three OAuth endpoints with operationIds
        doc = (await self.client.get(f"{V1}/openapi.json")).json()
        self.assertEqual(
            doc["paths"][f"{V1}/mcp-servers/{{server_id}}/auth"]["post"]["operationId"],
            "startMcpServerAuth",
        )
        self.assertEqual(
            doc["paths"][f"{V1}/mcp-servers/{{server_id}}/auth"]["delete"][
                "operationId"
            ],
            "revokeMcpServerAuth",
        )
        self.assertEqual(
            doc["paths"][f"{V1}/mcp-oauth/callback"]["get"]["operationId"],
            "mcpOAuthCallback",
        )

        # 2. Start OAuth on remote server (empty body works!)
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200, start_resp.text)
        start_body = start_resp.json()
        self.assertEqual(
            start_body["callbackUrl"],
            "https://selfhosted.example.test/api/v1/mcp-oauth/callback",
        )
        auth_url = start_body["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        # 4. Callback is public: remove auth override and omit X-App-Version!
        self.app.dependency_overrides.clear()
        cb_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code, "state": state_param},
        )
        self.assertEqual(cb_resp.status_code, 302)
        self.assertEqual(cb_resp.headers["cache-control"], "no-store")
        location = cb_resp.headers["location"]
        self.assertTrue(location.startswith("korgi://mcp-auth?"), location)
        cb_query = parse_qs(urlparse(location).query)
        self.assertEqual(cb_query["status"], ["success"])
        self.assertEqual(cb_query["serverId"], ["srv-linear"])

        # Verify encrypted tokens stored in DB
        stored_blob = self.servers["srv-linear"].oauth_tokens
        self.assertIsNotNone(stored_blob)
        self.assertTrue(is_encrypted_secret(stored_blob))
        decrypted = decrypt_oauth_state("srv-linear", stored_blob)
        assert decrypted is not None and decrypted.tokens is not None
        secrets = [
            decrypted.tokens.access_token,
            decrypted.tokens.refresh_token or "",
            (decrypted.client_info.client_secret if decrypted.client_info else "")
            or "",
        ]
        for secret in secrets:
            if secret:
                self.assertNotIn(secret, location)
                self.assertNotIn(secret, start_resp.text)

        # Replaying the same state fails with invalid_state redirect
        replay_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code, "state": state_param},
        )
        self.assertEqual(replay_resp.status_code, 302)
        replay_query = parse_qs(urlparse(replay_resp.headers["location"]).query)
        self.assertEqual(replay_query["status"], ["error"])
        self.assertEqual(replay_query["error"], ["invalid_state"])

        # 5. Restore authenticated user: list & test show connected + tools, ZERO tokens!
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("user-1")
        list_resp = await self.client.get(f"{V1}/mcp-servers")
        self.assertEqual(list_resp.status_code, 200)
        linear_item = next(
            item for item in list_resp.json() if item["id"] == "srv-linear"
        )
        self.assertEqual(linear_item["authType"], "oauth")
        self.assertEqual(linear_item["authState"], "authenticated")
        self.assertEqual(linear_item["status"], "connected")
        self.assertEqual(linear_item["toolCount"], 1)
        self.assertNotIn("oauthTokens", linear_item)
        for secret in secrets:
            if secret:
                self.assertNotIn(secret, list_resp.text)

        test_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/test")
        self.assertEqual(test_resp.status_code, 200)
        self.assertEqual(test_resp.json()["status"], "connected")
        for secret in secrets:
            if secret:
                self.assertNotIn(secret, test_resp.text)

        # 6. DELETE /mcp-servers/{id}/auth revokes at provider and signs out
        revoke_resp = await self.client.delete(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(revoke_resp.status_code, 200, revoke_resp.text)
        revoke_body = revoke_resp.json()
        self.assertEqual(revoke_body["authState"], "needs_auth")
        self.assertEqual(revoke_body["status"], "needs_auth")
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)
        self.assertEqual(len(self.transport.revoked_tokens), 2)
        for secret in secrets:
            if secret:
                self.assertNotIn(secret, revoke_resp.text)

    async def test_callback_provider_error_redirects_to_app_scheme(self) -> None:
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        state_param = parse_qs(urlparse(start_resp.json()["authorizationUrl"]).query)[
            "state"
        ][0]

        cb_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={
                "state": state_param,
                "error": "access_denied",
                "error_description": "User cancelled sign in",
            },
        )
        self.assertEqual(cb_resp.status_code, 302)
        cb_query = parse_qs(urlparse(cb_resp.headers["location"]).query)
        self.assertEqual(cb_query["status"], ["error"])
        self.assertEqual(cb_query["serverId"], ["srv-linear"])
        self.assertEqual(cb_query["error"], ["access_denied"])
        self.assertEqual(cb_query["errorDescription"], ["User cancelled sign in"])

    async def test_url_change_clears_oauth_tokens_and_callback_handles_errors(
        self,
    ) -> None:
        # Missing state / missing code redirect cleanly to app scheme
        missing_state = await self.client.get(f"{V1}/mcp-oauth/callback")
        self.assertEqual(missing_state.status_code, 302)
        self.assertEqual(
            parse_qs(urlparse(missing_state.headers["location"]).query)["error"],
            ["invalid_state"],
        )

        # Start and complete auth
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200)
        auth_url = start_resp.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        cb_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code, "state": state_param},
        )
        self.assertEqual(cb_resp.status_code, 302)
        self.assertIsNotNone(self.servers["srv-linear"].oauth_tokens)
        self.assertEqual(
            self.servers["srv-linear"].auth_state, MCP_AUTH_STATE_AUTHENTICATED
        )

        # Changing the URL clears OAuth tokens and flips back to needs_auth
        patch_resp = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={"url": "https://other.example.test/mcp"},
        )
        self.assertEqual(patch_resp.status_code, 200, patch_resp.text)
        self.assertEqual(patch_resp.json()["authState"], "needs_auth")
        self.assertEqual(patch_resp.json()["status"], "needs_auth")
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)

        # Token exchange failure redirects to app scheme without leaking secrets
        self.servers["srv-linear"].url = "https://mcp.example.test/mcp"
        start_2 = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        state_2 = parse_qs(urlparse(start_2.json()["authorizationUrl"]).query)["state"][
            0
        ]
        bad_cb = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": "wrong-code", "state": state_2},
        )
        self.assertEqual(bad_cb.status_code, 302)
        bad_query = parse_qs(urlparse(bad_cb.headers["location"]).query)
        self.assertEqual(bad_query["status"], ["error"])
        self.assertEqual(bad_query["error"], ["token_exchange_failed"])
        self.assertEqual(bad_query["serverId"], ["srv-linear"])
        self.assertNotIn("wrong-code", bad_cb.headers["location"])

    async def test_auth_endpoints_require_session_and_fallback_callback_url(
        self,
    ) -> None:
        # Remove auth override: POST and DELETE /auth must return 401
        self.app.dependency_overrides.clear()
        post_unauth = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(post_unauth.status_code, 401)
        del_unauth = await self.client.delete(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(del_unauth.status_code, 401)

        # Without PUBLIC_URL, callbackUrl derives from X-Forwarded-* headers
        no_pub_settings = _make_settings(public_url=None)
        no_pub_app = create_app(
            no_pub_settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            mcp_pool=self.pool,
            mcp_oauth=self.oauth_manager,
        )
        no_pub_app.dependency_overrides[require_user] = lambda: CurrentUser("user-1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=no_pub_app),
            base_url="http://internal:8080",
        ) as derived_client:
            res = await derived_client.post(
                f"{V1}/mcp-servers/srv-linear/auth",
                headers={
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": "my-agent.fly.dev",
                },
            )
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(
                res.json()["callbackUrl"],
                "https://my-agent.fly.dev/api/v1/mcp-oauth/callback",
            )

    async def test_no_dcr_provider_returns_400_and_accepts_client_id(self) -> None:
        self.transport.supports_dcr = False
        res = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["error"]["code"], "bad_request")

        with_cid = await self.client.post(
            f"{V1}/mcp-servers/srv-linear/auth",
            json={"clientId": "custom-client", "clientSecret": "custom-secret"},
        )
        self.assertEqual(with_cid.status_code, 200, with_cid.text)
        self.assertNotIn("custom-secret", with_cid.text)
        query = parse_qs(urlparse(with_cid.json()["authorizationUrl"]).query)
        self.assertEqual(query["client_id"], ["custom-client"])

    async def test_switching_auth_type_away_from_oauth_cancels_pending_signin(
        self,
    ) -> None:
        # Start OAuth while no tokens are stored yet
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200)
        auth_url = start_resp.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        # Switch authType from oauth -> headers before callback arrives
        patch_resp = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={
                "authType": "headers",
                "headers": {"x-api-key": "test-key-1234"},
                "enabled": False,
            },
        )
        self.assertEqual(patch_resp.status_code, 200, patch_resp.text)
        self.assertEqual(self.servers["srv-linear"].auth_type, "headers")

        # The old callback must now fail with invalid_state and NOT override auth_type!
        cb_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code, "state": state_param},
        )
        self.assertEqual(cb_resp.status_code, 302)
        cb_query = parse_qs(urlparse(cb_resp.headers["location"]).query)
        self.assertEqual(cb_query["status"], ["error"])
        self.assertEqual(cb_query["error"], ["invalid_state"])
        self.assertEqual(self.servers["srv-linear"].auth_type, "headers")
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)

    async def test_callback_rejects_write_if_url_changed_during_token_exchange(
        self,
    ) -> None:
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200)
        auth_url = start_resp.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        original_exchange = self.oauth_manager.exchange_code

        async def _mutating_exchange(flow: Any, auth_code: str) -> StoredOAuthState:
            result = await original_exchange(flow, auth_code)
            # Simulate a concurrent URL edit while token exchange was in flight
            self.servers["srv-linear"].url = "https://different.example.test/mcp"
            return result

        with patch.object(
            self.oauth_manager, "exchange_code", side_effect=_mutating_exchange
        ):
            cb_resp = await self.client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code, "state": state_param},
            )
        self.assertEqual(cb_resp.status_code, 302)
        cb_query = parse_qs(urlparse(cb_resp.headers["location"]).query)
        self.assertEqual(cb_query["status"], ["error"])
        self.assertEqual(cb_query["error"], ["server_not_found"])
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)

    async def test_callback_rejected_after_revoke_even_on_tokenless_row_and_after_auth_type_switch(
        self,
    ) -> None:
        # 1. Revoke on an already-tokenless row while exchange_code is in flight
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200)
        auth_url = start_resp.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        original_exchange = self.oauth_manager.exchange_code

        async def _exchange_then_revoke(flow: Any, auth_code: str) -> StoredOAuthState:
            result = await original_exchange(flow, auth_code)
            revoke_resp = await self.client.delete(f"{V1}/mcp-servers/srv-linear/auth")
            self.assertEqual(revoke_resp.status_code, 200)
            return result

        with patch.object(
            self.oauth_manager, "exchange_code", side_effect=_exchange_then_revoke
        ):
            cb_resp = await self.client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code, "state": state_param},
            )
        self.assertEqual(cb_resp.status_code, 302)
        cb_query = parse_qs(urlparse(cb_resp.headers["location"]).query)
        self.assertEqual(cb_query["status"], ["error"])
        self.assertEqual(cb_query["error"], ["server_not_found"])
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)
        self.assertEqual(
            self.servers["srv-linear"].auth_state, MCP_AUTH_STATE_NEEDS_AUTH
        )

        # 2. Switch auth_type away from OAuth (keeping the same URL) while exchange_code is in flight
        start_resp_2 = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp_2.status_code, 200)
        auth_url_2 = start_resp_2.json()["authorizationUrl"]
        state_param_2 = parse_qs(urlparse(auth_url_2).query)["state"][0]
        code_2 = self.transport.authorize(auth_url_2)

        async def _exchange_then_switch_auth(
            flow: Any, auth_code: str
        ) -> StoredOAuthState:
            result = await original_exchange(flow, auth_code)
            patch_resp = await self.client.patch(
                f"{V1}/mcp-servers/srv-linear",
                json={
                    "authType": "headers",
                    "headers": {"x-api-key": "test-key-9999"},
                    "enabled": False,
                },
            )
            self.assertEqual(patch_resp.status_code, 200)
            return result

        with patch.object(
            self.oauth_manager, "exchange_code", side_effect=_exchange_then_switch_auth
        ):
            cb_resp_2 = await self.client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code_2, "state": state_param_2},
            )
        self.assertEqual(cb_resp_2.status_code, 302)
        cb_query_2 = parse_qs(urlparse(cb_resp_2.headers["location"]).query)
        self.assertEqual(cb_query_2["status"], ["error"])
        self.assertEqual(cb_query_2["error"], ["server_not_found"])
        self.assertEqual(self.servers["srv-linear"].auth_type, "headers")
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)

        # 3. Unrelated edit (renaming) during sign-in does NOT block callback
        self.servers["srv-linear"].auth_type = MCP_AUTH_OAUTH
        self.servers["srv-linear"].enabled = True
        start_resp_3 = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp_3.status_code, 200)
        auth_url_3 = start_resp_3.json()["authorizationUrl"]
        state_param_3 = parse_qs(urlparse(auth_url_3).query)["state"][0]
        code_3 = self.transport.authorize(auth_url_3)

        async def _exchange_then_rename(flow: Any, auth_code: str) -> StoredOAuthState:
            result = await original_exchange(flow, auth_code)
            rename_resp = await self.client.patch(
                f"{V1}/mcp-servers/srv-linear",
                json={"name": "Linear Renamed"},
            )
            self.assertEqual(rename_resp.status_code, 200, rename_resp.text)
            return result

        with patch.object(
            self.oauth_manager, "exchange_code", side_effect=_exchange_then_rename
        ):
            cb_resp_3 = await self.client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code_3, "state": state_param_3},
            )
        self.assertEqual(cb_resp_3.status_code, 302)
        cb_query_3 = parse_qs(urlparse(cb_resp_3.headers["location"]).query)
        self.assertEqual(cb_query_3["status"], ["success"])
        self.assertEqual(self.servers["srv-linear"].name, "Linear Renamed")
        self.assertIsNotNone(self.servers["srv-linear"].oauth_tokens)

    async def test_exchange_error_does_not_write_last_error_to_replaced_endpoint(
        self,
    ) -> None:
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_resp.status_code, 200)
        auth_url = start_resp.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = self.transport.authorize(auth_url)

        async def _failing_exchange_after_url_change(
            _flow: Any, _auth_code: str
        ) -> StoredOAuthState:
            patch_resp = await self.client.patch(
                f"{V1}/mcp-servers/srv-linear",
                json={"url": "https://endpoint-b.example.test/mcp"},
            )
            self.assertEqual(patch_resp.status_code, 200)
            raise McpOAuthExchangeError("endpoint A exchange failed")

        with patch.object(
            self.oauth_manager,
            "exchange_code",
            side_effect=_failing_exchange_after_url_change,
        ):
            cb_resp = await self.client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code, "state": state_param},
            )
        self.assertEqual(cb_resp.status_code, 302)
        cb_query = parse_qs(urlparse(cb_resp.headers["location"]).query)
        self.assertEqual(cb_query["status"], ["error"])
        self.assertEqual(cb_query["error"], ["token_exchange_failed"])
        self.assertIsNone(self.servers["srv-linear"].last_error)

    async def test_revoke_preserves_concurrent_header_switch_and_revokes_refreshed_grant(
        self,
    ) -> None:
        # Sign in first to populate grant A
        start_resp = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        auth_url = start_resp.json()["authorizationUrl"]
        code = self.transport.authorize(auth_url)
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        cb_resp = await self.client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code, "state": state_param},
        )
        self.assertIn("status=success", cb_resp.headers["location"])
        grant_a_blob = self.servers["srv-linear"].oauth_tokens
        assert grant_a_blob is not None
        grant_a = decrypt_oauth_state("srv-linear", grant_a_blob)
        assert grant_a is not None and grant_a.tokens is not None

        # Create a replacement grant B that arrives mid-revoke (simulating an in-flight refresh)
        grant_b = grant_a.model_copy(
            update={
                "tokens": grant_a.tokens.model_copy(
                    update={
                        "access_token": "rotated-access-b",
                        "refresh_token": "rotated-refresh-b",
                    }
                )
            }
        )
        grant_b_blob = encrypt_oauth_state("srv-linear", grant_b)

        orig_revoke = self.oauth_manager.revoke_tokens
        revoked_calls = 0

        async def _revoke_with_concurrent_rotation(
            state_obj: StoredOAuthState | None,
        ) -> bool:
            nonlocal revoked_calls
            revoked_calls += 1
            result = await orig_revoke(state_obj)
            if revoked_calls == 1:
                # Simulate an in-flight refresh replacing grant A with grant B
                self.servers["srv-linear"].oauth_tokens = grant_b_blob
            return result

        self.transport.revoked_tokens.clear()
        with patch.object(
            self.oauth_manager,
            "revoke_tokens",
            side_effect=_revoke_with_concurrent_rotation,
        ):
            rev_resp = await self.client.delete(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(rev_resp.status_code, 200, rev_resp.text)
        self.assertEqual(revoked_calls, 2)
        revoked_values = {tok for tok, _ in self.transport.revoked_tokens}
        self.assertIn(grant_a.tokens.access_token, revoked_values)
        self.assertIn("rotated-access-b", revoked_values)
        self.assertIn("rotated-refresh-b", revoked_values)
        self.assertIsNone(self.servers["srv-linear"].oauth_tokens)
        self.assertEqual(
            self.servers["srv-linear"].auth_state, MCP_AUTH_STATE_NEEDS_AUTH
        )

        # Case 2: concurrent PATCH to header auth during revoke_tokens must leave
        # auth_state = none (not needs_auth) on the header-auth row. Start with no
        # token blob so the first clear's expected_oauth_tokens=None matches after
        # the PATCH and exercises auth_state derivation from the locked row.
        self.servers["srv-linear"].oauth_tokens = None
        self.servers["srv-linear"].auth_type = MCP_AUTH_OAUTH
        self.servers["srv-linear"].auth_state = MCP_AUTH_STATE_NEEDS_AUTH

        header_revoke_calls = 0

        async def _revoke_with_header_switch(
            state_obj: StoredOAuthState | None,
        ) -> bool:
            nonlocal header_revoke_calls
            header_revoke_calls += 1
            result = await orig_revoke(state_obj)
            if header_revoke_calls == 1:
                patch_resp = await self.client.patch(
                    f"{V1}/mcp-servers/srv-linear",
                    json={
                        "authType": "headers",
                        "headers": {"x-api-key": "hdr-secret-1"},
                        "enabled": False,
                    },
                )
                self.assertEqual(patch_resp.status_code, 200)
            return result

        with patch.object(
            self.oauth_manager,
            "revoke_tokens",
            side_effect=_revoke_with_header_switch,
        ):
            rev_resp_2 = await self.client.delete(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(rev_resp_2.status_code, 200, rev_resp_2.text)
        self.assertEqual(header_revoke_calls, 1)
        self.assertEqual(self.servers["srv-linear"].auth_type, "headers")
        self.assertEqual(self.servers["srv-linear"].auth_state, MCP_AUTH_STATE_NONE)

    async def test_public_http_mcp_url_rejected_on_create_patch_and_start_oauth(
        self,
    ) -> None:
        # 1. Create OAuth server with public http:// URL -> 400 validation_error
        create_bad = await self.client.post(
            f"{V1}/mcp-servers",
            json={
                "name": "InsecureOAuth",
                "transport": "streamable_http",
                "url": "http://mcp.example.test/mcp",
                "authType": "oauth",
            },
        )
        self.assertEqual(create_bad.status_code, 400)
        self.assertIn("https://", create_bad.text)

        # 2. PATCH existing OAuth server to public http:// URL -> 400 validation_error
        patch_bad = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={"url": "http://mcp.example.test/mcp"},
        )
        self.assertEqual(patch_bad.status_code, 400)
        self.assertIn("https://", patch_bad.text)

        # 3. Legacy/header server with public http:// URL cannot switch to oauth or start_oauth
        self.servers["srv-linear"].url = "http://mcp.example.test/mcp"
        self.servers["srv-linear"].auth_type = "none"
        patch_switch = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={"authType": "oauth"},
        )
        self.assertEqual(patch_switch.status_code, 400)
        start_bad = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(start_bad.status_code, 400)
        self.assertIn("https://", start_bad.text)

        # 4. Concurrent PATCH race: URL-only PATCH to public http:// starts while
        #    auth_type=none, another PATCH switches to oauth + starts sign-in before
        #    the write -> fenced update rejects with 400 AND keeps the pending sign-in!
        self.servers["srv-linear"].url = "https://mcp.example.test/mcp"
        self.servers["srv-linear"].auth_type = "none"
        self.servers["srv-linear"].auth_state = MCP_AUTH_STATE_NONE
        self.servers["srv-linear"].enabled = False

        from src.domain.mcp_server.repository import McpServerRepository

        orig_repo_update = McpServerRepository.update
        raced_once = False
        raced_state: list[str] = []

        async def _switch_to_oauth_before_url_write(
            server_id: str,
            user_id: str,
            data: Any,
            *,
            expected_oauth_tokens: Any = UNSET,
            expected_oauth_generation: Any = UNSET,
            expected_url: Any = UNSET,
            expected_auth_type: Any = UNSET,
        ) -> McpServer | None:
            nonlocal raced_once
            if not raced_once and data.url == "http://mcp.example.test/mcp":
                raced_once = True
                self.servers[server_id].auth_type = MCP_AUTH_OAUTH
                self.servers[server_id].auth_state = MCP_AUTH_STATE_NEEDS_AUTH
                started_race = await self.client.post(
                    f"{V1}/mcp-servers/{server_id}/auth"
                )
                self.assertEqual(started_race.status_code, 200)
                raced_state.append(
                    parse_qs(urlparse(started_race.json()["authorizationUrl"]).query)[
                        "state"
                    ][0]
                )
            return await orig_repo_update(
                server_id,
                user_id,
                data,
                expected_oauth_tokens=expected_oauth_tokens,
                expected_oauth_generation=expected_oauth_generation,
                expected_url=expected_url,
                expected_auth_type=expected_auth_type,
            )

        with patch.object(
            McpServerRepository,
            "update",
            side_effect=_switch_to_oauth_before_url_write,
        ):
            raced_patch = await self.client.patch(
                f"{V1}/mcp-servers/srv-linear",
                json={"url": "http://mcp.example.test/mcp"},
            )
        self.assertEqual(raced_patch.status_code, 400)
        self.assertIn("https://", raced_patch.text)
        self.assertEqual(self.servers["srv-linear"].url, "https://mcp.example.test/mcp")
        # Pending sign-in started during the race must NOT have been cancelled
        self.assertIsNotNone(self.oauth_manager.pop_flow(raced_state[0]))

        # 5. ResilientMcpToolset must NOT mark pool needs_auth/failed on refresh conflict
        class _ConflictToolset:
            async def __aenter__(self) -> _ConflictToolset:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def call_tool(self, *_args: Any) -> Any:
                raise McpOAuthNeedsAuthError(
                    "OAuth credentials were revoked or updated", conflict=True
                )

        needs_auth_calls: list[str] = []
        error_calls: list[str] = []
        conflict_wrapper = ResilientMcpToolset(
            wrapped=_ConflictToolset(),  # type: ignore[arg-type]
            server_id="srv-linear",
            slug="linear",
            approval_policy="allow",
            on_needs_auth=needs_auth_calls.append,
            on_error=error_calls.append,
        )
        async with conflict_wrapper:
            ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
            res = await conflict_wrapper.call_tool("mcp__linear__list", {}, ctx, None)  # type: ignore[arg-type]
        self.assertEqual(needs_auth_calls, [])
        self.assertEqual(error_calls, [])
        self.assertNotIn("needs_auth", res)

        # 5. Public HTTP remains valid for non-OAuth servers, and loopback HTTP works for OAuth
        self.servers["srv-linear"].auth_type = "none"
        self.servers["srv-linear"].auth_state = MCP_AUTH_STATE_NONE
        patch_non_oauth_http = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={"url": "http://mcp.example.test/mcp"},
        )
        self.assertEqual(
            patch_non_oauth_http.status_code, 200, patch_non_oauth_http.text
        )

        patch_loop = await self.client.patch(
            f"{V1}/mcp-servers/srv-linear",
            json={"url": "http://localhost:8080/mcp", "authType": "oauth"},
        )
        self.assertEqual(patch_loop.status_code, 200, patch_loop.text)

    async def test_stale_probe_conflict_does_not_overwrite_newer_grant_status(
        self,
    ) -> None:
        # Sign in to get Grant A (expired) and Grant B (fresh)
        start_a = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        auth_url_a = start_a.json()["authorizationUrl"]
        code_a = self.transport.authorize(auth_url_a)
        state_a = parse_qs(urlparse(auth_url_a).query)["state"][0]
        flow_a = self.oauth_manager.pop_flow(state_a)
        assert flow_a is not None
        grant_a = (await self.oauth_manager.exchange_code(flow_a, code_a)).model_copy(
            update={"token_expires_at": time.time() - 60}
        )
        blob_a = encrypt_oauth_state("srv-linear", grant_a)

        start_b = await self.client.post(f"{V1}/mcp-servers/srv-linear/auth")
        auth_url_b = start_b.json()["authorizationUrl"]
        code_b = self.transport.authorize(auth_url_b)
        state_b = parse_qs(urlparse(auth_url_b).query)["state"][0]
        flow_b = self.oauth_manager.pop_flow(state_b)
        assert flow_b is not None
        grant_b = await self.oauth_manager.exchange_code(flow_b, code_b)
        blob_b = encrypt_oauth_state("srv-linear", grant_b)

        # Row starts on Grant A; during the refresh POST, another request commits Grant B
        row = self.servers["srv-linear"]
        row.oauth_tokens = blob_a
        row.auth_state = MCP_AUTH_STATE_AUTHENTICATED

        orig_handle = self.transport.handle_async_request

        async def _swap_to_grant_b_on_refresh(
            request: httpx.Request,
        ) -> httpx.Response:
            if request.url.path == "/oauth/token":
                row.oauth_tokens = blob_b
                row.auth_state = MCP_AUTH_STATE_AUTHENTICATED
            return await orig_handle(request)

        with patch.object(
            self.transport,
            "handle_async_request",
            side_effect=_swap_to_grant_b_on_refresh,
        ):
            await self.client.post(f"{V1}/mcp-servers/srv-linear/test")

        # Grant B MUST remain intact and authenticated in DB!
        self.assertEqual(row.oauth_tokens, blob_b)
        self.assertEqual(row.auth_state, MCP_AUTH_STATE_AUTHENTICATED)

        # Next test with Grant B connects cleanly (pool was not poisoned with needs_auth)
        ok_test = await self.client.post(f"{V1}/mcp-servers/srv-linear/test")
        self.assertEqual(ok_test.status_code, 200)
        self.assertEqual(ok_test.json()["status"], MCP_STATUS_CONNECTED)

        # Genuine auth failure on current grant DOES still transition to needs_auth
        expired_b = grant_b.model_copy(update={"token_expires_at": time.time() - 60})
        row.oauth_tokens = encrypt_oauth_state("srv-linear", expired_b)
        self.transport.fail_refresh_status = 400
        self.transport.fail_refresh_error = "invalid_grant"
        fail_test = await self.client.post(f"{V1}/mcp-servers/srv-linear/test")
        self.assertEqual(fail_test.status_code, 200)
        self.assertEqual(fail_test.json()["status"], MCP_STATUS_NEEDS_AUTH)
        self.assertEqual(row.auth_state, MCP_AUTH_STATE_NEEDS_AUTH)

    async def test_create_app_wires_mcp_oauth_logo_and_client_uri_settings(
        self,
    ) -> None:
        custom_settings = _make_settings(
            public_url="https://agent.example.test",
            mcp_oauth_logo_uri="https://cdn.example.test/korgi.png",
            mcp_oauth_client_uri="https://example.test",
        )
        custom_app = create_app(custom_settings)
        custom_manager = custom_app.state.mcp_oauth
        self.assertEqual(custom_manager._logo_uri, "https://cdn.example.test/korgi.png")
        self.assertEqual(custom_manager._client_uri, "https://example.test")

        # Verify end-to-end through POST /mcp-servers/{id}/auth when using app-wired manager
        transport = FakeOAuthMcpTransport()
        custom_app.state.mcp_oauth = McpOAuthManager(
            http_transport=transport,
            logo_uri=custom_settings.mcp_oauth_logo_uri,
            client_uri=custom_settings.mcp_oauth_client_uri,
        )
        custom_app.dependency_overrides[require_user] = lambda: CurrentUser(id="user-1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=custom_app),
            base_url="https://agent.example.test",
        ) as http_client:
            resp = await http_client.post(f"{V1}/mcp-servers/srv-linear/auth")
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(len(transport.dcr_requests), 1)
        self.assertEqual(
            transport.dcr_requests[0]["logo_uri"],
            "https://cdn.example.test/korgi.png",
        )
        self.assertEqual(
            transport.dcr_requests[0]["client_uri"],
            "https://example.test/",
        )


if __name__ == "__main__":
    unittest.main()
