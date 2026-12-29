"""Tests for TTL-cached MCP tool definitions and immediate cache invalidation."""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.schemas.mcp import UpdateMcpServerRequest
from src.api.services.mcp import McpServersService
from src.core.secrets import configure_secrets
from src.db.models import McpServer
from src.deps import RunDeps
from src.domain.mcp_server.models import (
    MCP_AUTH_OAUTH,
    MCP_AUTH_STATE_AUTHENTICATED,
    MCP_STATUS_CONNECTED,
    MCP_TRANSPORT_STREAMABLE_HTTP,
)
from src.mcp.helpers import encrypt_server_headers
from src.mcp.oauth_storage import StoredOAuthState, encrypt_oauth_state
from src.mcp.pool import McpConnectionPool
from src.workflow.loop import run_step_loop
from src.workflow.state import WorkflowDeps

TEST_SECRET_KEY = "t" * 32 + "-mcp-tool-cache-secret"


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class _StreamableHttpMcpTransport(httpx.AsyncBaseTransport):
    """In-memory MCP Streamable HTTP + OAuth 2.1 transport recording every RPC."""

    def __init__(self, *, require_oauth: bool = False) -> None:
        self.require_oauth = require_oauth
        self.valid_tokens: set[str] = {"tok-initial"}
        self.refreshed_tokens = 0
        self.tools: list[dict[str, Any]] = [
            {
                "name": "list_issues",
                "description": "List tracker issues",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
                "annotations": {"readOnlyHint": True},
            }
        ]
        self.fail_next_tool_call_status: int | None = None
        self.rpc_methods: list[str] = []
        self.tools_list_http_calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/.well-known/oauth-protected-resource":
            return httpx.Response(
                200,
                json={
                    "resource": "https://mcp.example.test/mcp",
                    "authorization_servers": ["https://auth.example.test"],
                },
            )
        if path == "/.well-known/oauth-authorization-server":
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.example.test",
                    "authorization_endpoint": "https://auth.example.test/authorize",
                    "token_endpoint": "https://auth.example.test/oauth/token",
                },
            )
        if path == "/oauth/token":
            self.refreshed_tokens += 1
            new_tok = f"tok-refreshed-{self.refreshed_tokens}"
            self.valid_tokens.add(new_tok)
            return httpx.Response(
                200,
                json={
                    "access_token": new_tok,
                    "token_type": "Bearer",
                    "expires_in": 3600,
                    "refresh_token": f"rt-{self.refreshed_tokens}",
                },
            )

        if request.method == "DELETE":
            return httpx.Response(200)
        if request.method == "GET":
            return httpx.Response(405)

        if self.require_oauth:
            auth_header = request.headers.get("authorization", "")
            token = auth_header.removeprefix("Bearer ").strip()
            if token not in self.valid_tokens:
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": (
                            "Bearer resource_metadata="
                            '"https://mcp.example.test/.well-known/oauth-protected-resource"'
                        )
                    },
                    json={"error": "invalid_token"},
                )

        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method", "")
        rpc_id = body.get("id")
        self.rpc_methods.append(method)

        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "sess-1"},
                json={
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {"listChanged": True}},
                        "serverInfo": {"name": "fake-mcp", "version": "1.0.0"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            self.tools_list_http_calls += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {"tools": list(self.tools)},
                },
            )
        if method == "tools/call":
            if self.fail_next_tool_call_status is not None:
                status = self.fail_next_tool_call_status
                self.fail_next_tool_call_status = None
                return httpx.Response(status, text="Upstream gateway error")
            params = body.get("params") or {}
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "tool": params.get("name"),
                                        "args": params.get("arguments"),
                                    }
                                ),
                            }
                        ]
                    },
                },
            )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": rpc_id, "result": {}},
        )


def _make_http_server(**overrides: Any) -> McpServer:
    defaults: dict[str, Any] = {
        "id": "srv-http-1",
        "user_id": "user-1",
        "name": "Linear",
        "slug": "linear",
        "transport": MCP_TRANSPORT_STREAMABLE_HTTP,
        "url": "https://mcp.example.test/mcp",
        "headers": encrypt_server_headers(
            "srv-http-1", {"Authorization": "Bearer api-key-123456"}
        ),
        "enabled": True,
        "auth_type": "headers",
        "auth_state": "none",
        "oauth_tokens": None,
        "oauth_generation": 0,
        "last_error": None,
        "tools": [],
    }
    defaults.update(overrides)
    return McpServer(**defaults)


class TestMcpToolSchemaTtlCache(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    def tearDown(self) -> None:
        configure_secrets(None)

    async def _run_turn_with_pool(
        self, pool: McpConnectionPool, server: McpServer, *, query: str
    ) -> str:
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.set_last_error",
                new=AsyncMock(),
            ),
        ):
            mcp_ctx = await pool.load_run_toolsets("user-1")

        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__linear__list_issues",
                            args={"query": query},
                            tool_call_id=f"tc-{query}",
                        )
                    ]
                ),
                ScriptedTurn(text=f"Done {query}"),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="chat-1",
            resource_id="user-1",
            prompt=query,
            context_instructions="",
            final_text_collector=[],
            toolsets=mcp_ctx.toolsets,
            tool_metadata=mcp_ctx.tool_metadata,
        )
        result = await run_step_loop(
            deps,
            agent_factory=lambda: agent,
            prompt=query,
            usage_agent_name="chat",
            usage_model_name="",
        )
        return result.output

    async def test_consecutive_warm_turns_make_zero_outbound_tools_list_http_requests(
        self,
    ) -> None:
        transport = _StreamableHttpMcpTransport()
        clock = _FakeClock()

        def http_factory(server: McpServer, headers: Any) -> Any:
            from pydantic_ai.mcp import MCPServerStreamableHTTP

            from src.mcp.helpers import tool_prefix_for_slug

            http_client = httpx.AsyncClient(
                headers=dict(headers) or None,
                transport=transport,
            )
            return MCPServerStreamableHTTP(
                server.url,
                http_client=http_client,
                id=server.id,
                tool_prefix=tool_prefix_for_slug(server.slug),
            )

        pool = McpConnectionPool(
            client_factory=http_factory,
            tools_cache_ttl=900.0,
            clock=clock,
        )
        self.addAsyncCleanup(pool.close_all)
        server = _make_http_server()

        # Turn 1 (cold): connects once and fetches `tools/list` once across 2 steps.
        out1 = await self._run_turn_with_pool(pool, server, query="turn-1")
        self.assertEqual(out1, "Done turn-1")
        self.assertEqual(transport.tools_list_http_calls, 1)

        # Turns 2 and 3 within the 15-minute TTL make ZERO outbound `tools/list` calls.
        clock.now += 120.0
        out2 = await self._run_turn_with_pool(pool, server, query="turn-2")
        clock.now += 300.0
        out3 = await self._run_turn_with_pool(pool, server, query="turn-3")
        self.assertEqual(out2, "Done turn-2")
        self.assertEqual(out3, "Done turn-3")
        self.assertEqual(transport.tools_list_http_calls, 1)

        # Once the 15-minute TTL expires, the next turn refreshes `tools/list` once.
        transport.tools.append(
            {
                "name": "get_issue",
                "description": "Get issue details",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True},
            }
        )
        clock.now += 500.0  # total +920s > 900s TTL
        snap_refreshed = await pool.ensure_connected(server)
        self.assertEqual(transport.tools_list_http_calls, 2)
        self.assertEqual(
            [t.name for t in snap_refreshed.tools], ["get_issue", "list_issues"]
        )

        # Subsequent call within the new TTL window makes 0 outbound `tools/list` calls.
        clock.now += 10.0
        await pool.ensure_connected(server)
        self.assertEqual(transport.tools_list_http_calls, 2)

    async def test_invalidates_immediately_on_config_edit_test_server_and_mid_run_error(
        self,
    ) -> None:
        transport = _StreamableHttpMcpTransport()
        clock = _FakeClock()

        def http_factory(server: McpServer, headers: Any) -> Any:
            from pydantic_ai.mcp import MCPServerStreamableHTTP

            from src.mcp.helpers import tool_prefix_for_slug

            return MCPServerStreamableHTTP(
                server.url,
                http_client=httpx.AsyncClient(
                    headers=dict(headers) or None,
                    transport=transport,
                ),
                id=server.id,
                tool_prefix=tool_prefix_for_slug(server.slug),
                read_timeout=0.2,
            )

        pool = McpConnectionPool(
            client_factory=http_factory,
            tools_cache_ttl=900.0,
            clock=clock,
        )
        self.addAsyncCleanup(pool.close_all)
        now = datetime.now(UTC).replace(tzinfo=None)
        server = _make_http_server(created_at=now, updated_at=now)

        await pool.ensure_connected(server)
        self.assertEqual(transport.tools_list_http_calls, 1)

        # 1. `test_server` forces immediate reconnect + fresh `tools/list`.
        snap_test = await pool.test_server(server)
        self.assertEqual(snap_test.status, MCP_STATUS_CONNECTED)
        self.assertEqual(transport.tools_list_http_calls, 2)

        # 2. Server config edit via `McpServersService.update` invalidates immediately
        # even when URL/headers/slug stay identical.
        service = McpServersService(pool=pool)
        with (
            patch(
                "src.api.services.mcp.McpServerRepository.get_for_user",
                new=AsyncMock(return_value=server),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.update",
                new=AsyncMock(return_value=server),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
        ):
            await service.update(
                server.id, server.user_id, UpdateMcpServerRequest(enabled=True)
            )
        self.assertEqual(transport.tools_list_http_calls, 3)

        # 3. Mid-run transport error during `tools/call` invalidates the cached entry
        # so the very next turn reconnects and fetches `tools/list` fresh.
        transport.fail_next_tool_call_status = 502
        out_err = await self._run_turn_with_pool(pool, server, query="flaky")
        self.assertEqual(out_err, "Done flaky")
        # Turn `flaky` used the warm cache before calling the tool (still 3).
        self.assertEqual(transport.tools_list_http_calls, 3)

        # Next turn after the mid-run transport error reconnects and refreshes `tools/list`.
        out_recovered = await self._run_turn_with_pool(pool, server, query="recovered")
        self.assertEqual(out_recovered, "Done recovered")
        self.assertEqual(transport.tools_list_http_calls, 4)

    async def test_oauth_token_refresh_invalidates_cached_tools_for_next_turn(
        self,
    ) -> None:
        transport = _StreamableHttpMcpTransport(require_oauth=True)
        clock = _FakeClock()
        pool = McpConnectionPool(
            http_transport=transport,
            tools_cache_ttl=900.0,
            clock=clock,
        )
        self.addAsyncCleanup(pool.close_all)

        oauth_state = StoredOAuthState(
            redirect_uri="https://korgi.example.test/api/v1/mcp-oauth/callback",
            auth_server_url="https://auth.example.test",
            token_endpoint="https://auth.example.test/oauth/token",
            tokens=OAuthToken(
                access_token="tok-initial",
                token_type="Bearer",
                expires_in=3600,
                refresh_token="rt-initial",
            ),
            client_info=OAuthClientInformationFull(
                client_id="client-1",
                redirect_uris=["https://korgi.example.test/api/v1/mcp-oauth/callback"],
            ),
            token_expires_at=9_999_999_999.0,
        )
        db_row = _make_http_server(
            id="srv-oauth-cache",
            headers={},
            auth_type=MCP_AUTH_OAUTH,
            auth_state=MCP_AUTH_STATE_AUTHENTICATED,
            oauth_tokens=encrypt_oauth_state("srv-oauth-cache", oauth_state),
        )

        async def _persist_tokens(
            server_id: str,
            encrypted_blob: str | None,
            **kwargs: Any,
        ) -> McpServer:
            db_row.oauth_tokens = encrypted_blob
            return db_row

        with (
            patch(
                "src.mcp.pool.McpServerRepository.get_by_id",
                new=AsyncMock(side_effect=lambda _sid: db_row),
            ),
            patch(
                "src.mcp.oauth_storage.McpServerRepository.set_oauth_tokens",
                new=AsyncMock(side_effect=_persist_tokens),
            ),
        ):
            out1 = await self._run_turn_with_pool(pool, db_row, query="oauth-1")
            self.assertEqual(out1, "Done oauth-1")
            self.assertEqual(transport.tools_list_http_calls, 1)

            # Warm turn before token expiry: 0 extra `tools/list` HTTP requests.
            out2 = await self._run_turn_with_pool(pool, db_row, query="oauth-2")
            self.assertEqual(out2, "Done oauth-2")
            self.assertEqual(transport.tools_list_http_calls, 1)

            # Expire token mid-run so `tools/call` triggers 401 -> OAuth refresh.
            transport.valid_tokens.discard("tok-initial")
            out3 = await self._run_turn_with_pool(pool, db_row, query="oauth-refresh")
            self.assertEqual(out3, "Done oauth-refresh")
            self.assertEqual(transport.refreshed_tokens, 1)
            # Next turn immediately re-fetches `tools/list` even within the 15m TTL.
            transport.tools.append(
                {
                    "name": "create_issue",
                    "description": "Create issue after scope refresh",
                    "inputSchema": {"type": "object", "properties": {}},
                    "annotations": {"readOnlyHint": False},
                }
            )
            snap_after = await pool.ensure_connected(db_row)
            self.assertEqual(transport.tools_list_http_calls, 2)
            self.assertEqual(
                [t.name for t in snap_after.tools],
                ["create_issue", "list_issues"],
            )

    async def test_mid_turn_tool_error_keeps_prepared_tools_for_remaining_steps(
        self,
    ) -> None:
        from test_mcp import FakeMcpClient

        flaky_client = FakeMcpClient(
            slug="linear",
            tools=[("list_issues", "List issues", True)],
            fail_call_tool=ConnectionError("upstream timed out"),
            fail_get_tools=AssertionError(
                "Step 2 must reuse _prepared_tools instead of calling wrapped.get_tools()"
            ),
        )
        pool = McpConnectionPool(
            client_factory=lambda _srv, _hdrs: flaky_client,
            tools_cache_ttl=900.0,
            clock=_FakeClock(),
        )
        self.addAsyncCleanup(pool.close_all)
        server = _make_http_server()

        out = await self._run_turn_with_pool(pool, server, query="timeout-turn")
        self.assertEqual(out, "Done timeout-turn")
        # Pool entry was still marked failed so the next turn reconnects.
        cached = pool.get_cached_status(server)
        assert cached is not None
        self.assertEqual(cached.status, "failed")

    async def test_concurrent_invalidation_during_inflight_refresh_forces_refetch(
        self,
    ) -> None:
        from test_mcp import FakeMcpClient

        class SnapshotGatedClient(FakeMcpClient):
            list_calls = 0

            async def list_tools(self) -> list[Any]:
                self.list_calls += 1
                saved = list(self.tools)
                if self.list_started is not None:
                    self.list_started.set()
                if self.list_gate is not None:
                    await self.list_gate.wait()
                current, self.tools = self.tools, saved
                try:
                    return await FakeMcpClient(slug=self.slug, tools=saved).list_tools()
                finally:
                    self.tools = current

        clock = _FakeClock()
        client = SnapshotGatedClient(
            slug="linear", tools=[("list_issues", "List issues", True)]
        )
        pool = McpConnectionPool(
            client_factory=lambda _srv, _hdrs: client,
            tools_cache_ttl=900.0,
            clock=clock,
        )
        self.addAsyncCleanup(pool.close_all)
        server = _make_http_server()

        first = await pool.ensure_connected(server)
        self.assertEqual([t.name for t in first.tools], ["list_issues"])
        self.assertEqual(client.list_calls, 1)

        # Expire TTL so caller 1 enters `_fetch_client_tools` under the server lock.
        clock.now += 950.0
        client.list_started = asyncio.Event()
        client.list_gate = asyncio.Event()
        refresh_task = asyncio.create_task(pool.ensure_connected(server))
        await asyncio.wait_for(client.list_started.wait(), timeout=1.0)

        # Mutate upstream tools and invalidate while caller 1's stale fetch is in flight.
        client.tools = [
            ("create_issue", "Create issue", False),
            ("list_issues", "List issues", True),
        ]
        pool.invalidate_tools_cache(server.id)
        queued_caller = asyncio.create_task(pool.ensure_connected(server))
        await asyncio.sleep(0)

        gate = client.list_gate
        client.list_gate = None
        client.list_started = None
        gate.set()
        stale_res = await refresh_task
        post_update = await queued_caller

        self.assertEqual([t.name for t in stale_res.tools], ["list_issues"])
        self.assertEqual(client.list_calls, 3)
        self.assertEqual(
            [t.name for t in post_update.tools], ["create_issue", "list_issues"]
        )
        self.assertIsNotNone(post_update.tools_fetched_at)


if __name__ == "__main__":
    unittest.main()
