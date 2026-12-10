from __future__ import annotations

import json
import unittest
from typing import Any

import httpx
from pydantic import ValidationError

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.mcp.catalog import McpCatalogClient
from src.mcp.oauth import McpOAuthManager
from src.mcp.probe import probe_remote_mcp

SAMPLE_CATALOG_PAYLOAD: dict[str, Any] = {
    "schemaVersion": 1,
    "generatedAt": "2026-12-10T00:00:00Z",
    "categories": [
        {"id": "web-search", "label": "Web Search"},
        {"id": "productivity", "label": "Productivity"},
    ],
    "servers": [
        {
            "id": "app.linear/linear",
            "name": "Linear",
            "description": "Manage issues and projects in Linear.",
            "publisher": "Linear",
            "verified": True,
            "featured": True,
            "category": "productivity",
            "iconUrl": None,
            "websiteUrl": "https://linear.app",
            "repositoryUrl": None,
            "stars": None,
            "transport": "streamable_http",
            "url": "https://mcp.linear.app/mcp",
            "urlVariables": {},
            "authType": "oauth",
            "headers": [],
            "source": "curated",
        },
        {
            "id": "com.tavily/tavily",
            "name": "Tavily",
            "description": "Real-time web search for AI agents.",
            "publisher": "Tavily",
            "verified": True,
            "featured": True,
            "category": "web-search",
            "iconUrl": None,
            "websiteUrl": "https://tavily.com",
            "repositoryUrl": "https://github.com/tavily-ai/tavily-mcp",
            "stars": 1200,
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "urlVariables": {},
            "authType": "headers",
            "headers": [
                {
                    "name": "Authorization",
                    "description": "Tavily API key",
                    "placeholder": "Bearer tvly-...",
                    "required": True,
                    "secret": True,
                }
            ],
            "source": "curated",
        },
    ],
}


def _test_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://korgi:secret@localhost:5434/korgi",
        "s3_bucket": "korgi",
        "s3_access_key_id": "korgi",
        "s3_secret_access_key": "secret-access-key",
        "openrouter_api_key": "sk-or-test-key",
        "secret_key": "a" * 32,
        "admin_username": "admin",
        "admin_password": "password123",
    }
    base.update(overrides)
    return Settings(**base)


class McpCatalogClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_catalog_makes_no_network_calls(self) -> None:
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=SAMPLE_CATALOG_PAYLOAD)

        client = McpCatalogClient(None, transport=httpx.MockTransport(handler))
        try:
            snapshot = await client.get_catalog()
            self.assertFalse(snapshot.enabled)
            self.assertFalse(snapshot.stale)
            self.assertEqual(snapshot.servers, ())
            self.assertEqual(calls, 0)
        finally:
            await client.aclose()

    async def test_caches_uses_etag_304_and_falls_back_when_offline(self) -> None:
        now = 1000.0
        calls: list[dict[str, str]] = []
        mode = "ok"

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(dict(request.headers))
            if mode == "ok":
                return httpx.Response(
                    200,
                    json=SAMPLE_CATALOG_PAYLOAD,
                    headers={"ETag": '"v1"'},
                )
            if mode == "not_modified":
                self.assertEqual(request.headers.get("if-none-match"), '"v1"')
                return httpx.Response(304)
            raise httpx.ConnectError("offline")

        client = McpCatalogClient(
            "https://korgi.si/catalog/mcps.json",
            ttl_seconds=300,
            transport=httpx.MockTransport(handler),
            clock=lambda: now,
        )
        try:
            first = await client.get_catalog()
            self.assertTrue(first.enabled)
            self.assertFalse(first.stale)
            self.assertEqual(len(first.servers), 2)
            self.assertEqual(len(calls), 1)

            # Fresh cache hit: no additional request.
            now += 100.0
            second = await client.get_catalog()
            self.assertEqual(len(calls), 1)
            self.assertFalse(second.stale)

            # After TTL: sends If-None-Match and handles 304.
            now += 250.0
            mode = "not_modified"
            third = await client.get_catalog()
            self.assertEqual(len(calls), 2)
            self.assertFalse(third.stale)
            self.assertEqual(len(third.servers), 2)

            # After TTL when offline: serves stale cache gracefully and keeps stale=True during backoff.
            now += 350.0
            mode = "offline"
            fourth = await client.get_catalog()
            self.assertEqual(len(calls), 3)
            self.assertTrue(fourth.stale)
            self.assertEqual(len(fourth.servers), 2)

            now += 10.0
            fifth = await client.get_catalog()
            self.assertEqual(len(calls), 3)
            self.assertTrue(fifth.stale)
            self.assertEqual(len(fifth.servers), 2)
        finally:
            await client.aclose()

    async def test_clears_etag_when_replacement_response_omits_etag(self) -> None:
        now = 1000.0
        seen_if_none_match: list[str | None] = []
        step = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal step
            step += 1
            seen_if_none_match.append(request.headers.get("if-none-match"))
            if step == 1:
                return httpx.Response(
                    200,
                    json=SAMPLE_CATALOG_PAYLOAD,
                    headers={"ETag": '"v1"'},
                )
            return httpx.Response(200, json=SAMPLE_CATALOG_PAYLOAD)

        client = McpCatalogClient(
            "https://korgi.si/catalog/mcps.json",
            ttl_seconds=300,
            transport=httpx.MockTransport(handler),
            clock=lambda: now,
        )
        try:
            await client.get_catalog()
            now += 350.0
            await client.get_catalog()
            now += 350.0
            await client.get_catalog()
            self.assertEqual(seen_if_none_match, [None, '"v1"', None])
        finally:
            await client.aclose()

    async def test_cold_offline_returns_empty_stale_snapshot_and_backs_off(self) -> None:
        now = 1000.0
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("unreachable")

        client = McpCatalogClient(
            "https://korgi.si/catalog/mcps.json",
            ttl_seconds=300,
            transport=httpx.MockTransport(handler),
            clock=lambda: now,
        )
        try:
            snapshot = await client.get_catalog()
            self.assertTrue(snapshot.enabled)
            self.assertTrue(snapshot.stale)
            self.assertEqual(snapshot.servers, ())
            self.assertEqual(calls, 1)

            # Within retry backoff window: suppressed without hitting network.
            now += 20.0
            second = await client.get_catalog()
            self.assertTrue(second.stale)
            self.assertEqual(calls, 1)

            # After retry backoff expires: retries network fetch.
            now += 50.0
            third = await client.get_catalog()
            self.assertTrue(third.stale)
            self.assertEqual(calls, 2)
        finally:
            await client.aclose()


class McpProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_probe_detects_open_server(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})

        result = await probe_remote_mcp(
            "https://open.example.com/mcp",
            http_transport=httpx.MockTransport(handler),
        )
        self.assertTrue(result.reachable)
        self.assertEqual(result.detected_auth_type, "none")
        self.assertFalse(result.oauth_supported)

    async def test_probe_detects_oauth_via_rfc9728_and_rfc8414(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/mcp":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": 'Bearer resource_metadata="https://oauth.example.com/.well-known/oauth-protected-resource"'
                    },
                )
            if request.url.path == "/.well-known/oauth-protected-resource":
                return httpx.Response(
                    200,
                    json={
                        "resource": "https://oauth.example.com/mcp",
                        "authorization_servers": ["https://auth.example.com"],
                    },
                )
            if (
                request.url.host == "auth.example.com"
                and request.url.path == "/.well-known/oauth-authorization-server"
            ):
                return httpx.Response(
                    200,
                    json={
                        "issuer": "https://auth.example.com",
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                        "registration_endpoint": "https://auth.example.com/register",
                    },
                )
            return httpx.Response(404)

        result = await probe_remote_mcp(
            "https://oauth.example.com/mcp",
            http_transport=httpx.MockTransport(handler),
        )
        self.assertTrue(result.reachable)
        self.assertEqual(result.detected_auth_type, "oauth")
        self.assertTrue(result.oauth_supported)
        self.assertTrue(result.supports_dcr)

    async def test_probe_detects_headers_when_401_without_oauth_metadata(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/mcp":
                return httpx.Response(401, json={"error": "missing api key"})
            return httpx.Response(404)

        result = await probe_remote_mcp(
            "https://apikey.example.com/mcp",
            http_transport=httpx.MockTransport(handler),
        )
        self.assertTrue(result.reachable)
        self.assertEqual(result.detected_auth_type, "headers")
        self.assertFalse(result.oauth_supported)

    async def test_probe_detects_open_sse_server_without_reading_full_stream(self) -> None:
        class _NeverEndingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                raise httpx.ReadTimeout("stream stays open")
                yield b""  # pragma: no cover

            async def aclose(self) -> None:
                return None

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_NeverEndingStream(),
            )

        result = await probe_remote_mcp(
            "https://sse.example.com/mcp",
            http_transport=httpx.MockTransport(handler),
        )
        self.assertTrue(result.reachable)
        self.assertEqual(result.detected_auth_type, "none")
        self.assertFalse(result.oauth_supported)

    async def test_probe_handles_unreachable_endpoint(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        result = await probe_remote_mcp(
            "https://down.example.com/mcp",
            http_transport=httpx.MockTransport(handler),
        )
        self.assertFalse(result.reachable)
        self.assertIsNone(result.detected_auth_type)
        self.assertIsNotNone(result.error)


class McpCatalogSettingsAndApiTests(unittest.IsolatedAsyncioTestCase):
    def test_settings_mcp_catalog_url_default_and_disable(self) -> None:
        default_settings = _test_settings()
        self.assertEqual(
            default_settings.mcp_catalog_url, "https://korgi.si/catalog/mcps.json"
        )

        disabled = _test_settings(mcp_catalog_url="")
        self.assertIsNone(disabled.mcp_catalog_url)

        custom = _test_settings(mcp_catalog_url="http://catalog.internal/mcps.json")
        self.assertEqual(custom.mcp_catalog_url, "http://catalog.internal/mcps.json")

        with self.assertRaises(ValidationError):
            _test_settings(mcp_catalog_url="http://catalog.internal:bad/mcps.json")

    async def test_catalog_and_probe_endpoints(self) -> None:
        def catalog_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=json.dumps(SAMPLE_CATALOG_PAYLOAD).encode(),
                headers={"Content-Type": "application/json"},
            )

        def probe_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/mcp":
                return httpx.Response(401)
            return httpx.Response(404)

        settings = _test_settings()
        catalog_client = McpCatalogClient(
            settings.mcp_catalog_url,
            transport=httpx.MockTransport(catalog_handler),
        )
        oauth_manager = McpOAuthManager(
            http_transport=httpx.MockTransport(probe_handler)
        )
        app = create_app(
            settings,
            mcp_catalog=catalog_client,
            mcp_oauth=oauth_manager,
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser(id="user-1")

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                cat_resp = await client.get("/api/v1/mcp-catalog")
                self.assertEqual(cat_resp.status_code, 200)
                body = cat_resp.json()
                self.assertTrue(body["enabled"])
                self.assertFalse(body["stale"])
                self.assertEqual(body["schemaVersion"], 1)
                self.assertEqual(len(body["servers"]), 2)
                self.assertEqual(body["servers"][0]["id"], "app.linear/linear")

                probe_resp = await client.post(
                    "/api/v1/mcp-servers/probe",
                    json={"url": "https://apikey.example.com/mcp"},
                )
                self.assertEqual(probe_resp.status_code, 200)
                probe_body = probe_resp.json()
                self.assertTrue(probe_body["reachable"])
                self.assertEqual(probe_body["detectedAuthType"], "headers")
                self.assertFalse(probe_body["oauthSupported"])

                bad_port_resp = await client.post(
                    "/api/v1/mcp-servers/probe",
                    json={"url": "http://example.com:bad/mcp"},
                )
                self.assertEqual(bad_port_resp.status_code, 400)
                self.assertEqual(bad_port_resp.json()["error"]["code"], "validation_error")
        finally:
            await catalog_client.aclose()
