"""HTTP + Postgres + workflow integration tests for configurable MCP servers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator
from secret_fakes import SECRET_SETTINGS
from shared_db_case import MigratedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS
from test_mcp_oauth import FakeOAuthMcpTransport
from urllib.parse import parse_qs, urlparse

from src.api.app import create_app
from src.core.admin_user import sync_admin_user
from src.core.login_throttle import LoginThrottle
from src.core.secrets import configure_secrets, is_encrypted_secret
from src.core.settings import Settings
from src.db.models import Chat, McpServer, McpToolConfig, User
from src.deps import RunDeps
from src.mcp.helpers import tool_prefix_for_slug
from src.mcp.oauth import McpOAuthManager
from src.mcp.oauth_storage import decrypt_oauth_state
from src.mcp.pool import McpConnectionPool, configure_mcp_pool
from src.runs.engine import RunEngine
from src.workflow import workflow_sse_source

PASSWORD = ADMIN_SETTINGS["admin_password"]
V1 = "/api/v1"
_ANY_VALIDATOR = SchemaValidator({"type": "any"})


class FakeRuntimeMcpClient(AbstractToolset[Any]):
    """In-memory fake MCP client capturing headers, lifecycle, and calls."""

    def __init__(
        self,
        *,
        server: McpServer,
        headers: dict[str, str],
        tools: list[tuple[str, str, bool]],
        fail_enter: Exception | None = None,
        call_log: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self.server_id = server.id
        self.slug = server.slug
        self.transport = server.transport
        self.url = server.url
        self.headers = dict(headers)
        self.tools = list(tools)
        self.fail_enter = fail_enter
        self.call_log = call_log if call_log is not None else []
        self.enters = 0
        self.exits = 0
        self.is_running = False

    @property
    def id(self) -> str | None:
        return f"fake-mcp-{self.server_id}"

    async def __aenter__(self) -> FakeRuntimeMcpClient:
        if self.fail_enter is not None:
            raise self.fail_enter
        self.enters += 1
        self.is_running = True
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        self.exits += 1
        if self.exits >= self.enters:
            self.is_running = False
        return None

    async def list_tools(self) -> list[Any]:
        return [
            SimpleNamespace(
                name=name,
                description=desc,
                annotations=SimpleNamespace(readOnlyHint=read_only),
            )
            for name, desc, read_only in self.tools
        ]

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
        prefix = tool_prefix_for_slug(self.slug)
        result: dict[str, ToolsetTool[Any]] = {}
        for name, desc, read_only in self.tools:
            full = f"{prefix}_{name}"
            result[full] = ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=full,
                    description=desc,
                    parameters_json_schema={"type": "object", "properties": {}},
                    metadata={"annotations": {"readOnlyHint": read_only}},
                ),
                max_retries=1,
                args_validator=_ANY_VALIDATOR,
            )
        return result

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: Any, tool: ToolsetTool[Any]
    ) -> Any:
        self.call_log.append((name, dict(tool_args)))
        return {"source": self.slug, "tool": name, "results": ["fresh result"]}


def make_settings(**values: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **{**ADMIN_SETTINGS, **values},
    )


class McpApiDbCase(MigratedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        patcher = patch("src.db.engine.get_sessionmaker", return_value=self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)

        configure_secrets(SECRET_SETTINGS["secret_key"])
        self.addCleanup(configure_secrets, None)

        self.created_clients: list[FakeRuntimeMcpClient] = []
        self.call_log: list[tuple[str, dict[str, Any]]] = []
        self.failing_urls: set[str] = set()
        self.tools_by_slug: dict[str, list[tuple[str, str, bool]]] = {}

        self.throttle = LoginThrottle()
        self.settings = make_settings()
        await sync_admin_user(self.settings)

        self.pool = self.build_pool()
        configure_mcp_pool(self.pool)
        self.addCleanup(configure_mcp_pool, None)
        self.addAsyncCleanup(self.pool.close_all)

        self.client = self.build_client(self.settings, self.pool)
        self.addAsyncCleanup(self.client.aclose)

        self.token = await self.login_token()
        self.auth = {"Authorization": f"Bearer {self.token}"}

    def build_pool(self) -> McpConnectionPool:
        def factory(
            server: McpServer,
            headers: dict[str, str],
        ) -> FakeRuntimeMcpClient:
            fail_enter = (
                RuntimeError("upstream refused connection")
                if server.url in self.failing_urls
                else None
            )
            tools = self.tools_by_slug.get(
                server.slug,
                [
                    ("search", "Search the web", True),
                    ("extract", "Extract page contents", True),
                ],
            )
            fake = FakeRuntimeMcpClient(
                server=server,
                headers=dict(headers),
                tools=tools,
                fail_enter=fail_enter,
                call_log=self.call_log,
            )
            self.created_clients.append(fake)
            return fake

        return McpConnectionPool(client_factory=factory)

    def build_client(
        self, settings: Settings, pool: McpConnectionPool
    ) -> httpx.AsyncClient:
        app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            login_throttle=self.throttle,
            mcp_pool=pool,
        )
        self.app = app
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def login_token(self) -> str:
        response = await self.client.post(
            f"{V1}/auth/login",
            json={"username": "admin", "password": PASSWORD},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["token"]

    async def user_id(self) -> str:
        async with self.Session() as session:
            user = await session.scalar(select(User))
            assert user is not None
            return user.id

    async def test_remote_server_lifecycle_secret_masking_and_tool_toggles(
        self,
    ) -> None:
        raw_secret = "Bearer tvly-1234567890abcdefa91f"
        create = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Tavily",
                "url": "https://mcp.tavily.com/mcp/",
                "headers": {"Authorization": raw_secret},
            },
        )
        self.assertEqual(create.status_code, 201, create.text)
        created = create.json()
        server_id = created["id"]
        self.assertEqual(created["slug"], "tavily")
        self.assertEqual(created["url"], "https://mcp.tavily.com/mcp/")
        self.assertEqual(created["status"], "connected")
        self.assertEqual(created["toolCount"], 2)
        self.assertEqual(created["enabledToolCount"], 2)
        self.assertEqual(created["headers"], {"Authorization": "Bearer tvly-…a91f"})
        self.assertNotIn(raw_secret, create.text)
        self.assertNotIn("1234567890abcdef", create.text)

        # Stored row in Postgres holds ciphertext, never plaintext.
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertTrue(is_encrypted_secret(row.headers["Authorization"]))
            self.assertNotIn("tvly-", row.headers["Authorization"])

        # List endpoint never leaks plaintext either.
        listed = await self.client.get(f"{V1}/mcp-servers", headers=self.auth)
        self.assertEqual(listed.status_code, 200)
        self.assertNotIn(raw_secret, listed.text)
        self.assertEqual(
            listed.json()[0]["headers"]["Authorization"], "Bearer tvly-…a91f"
        )

        # Tools endpoint lists discovered tools with namespaced names and enabled=True.
        tools_res = await self.client.get(
            f"{V1}/mcp-servers/{server_id}/tools", headers=self.auth
        )
        self.assertEqual(tools_res.status_code, 200)
        self.assertEqual(
            tools_res.json(),
            [
                {
                    "name": "extract",
                    "namespacedName": "mcp__tavily__extract",
                    "description": "Extract page contents",
                    "enabled": True,
                    "readOnly": True,
                    "destructive": False,
                    "schemaDrifted": False,
                    "driftReason": None,
                    "pendingDescription": None,
                },
                {
                    "name": "search",
                    "namespacedName": "mcp__tavily__search",
                    "description": "Search the web",
                    "enabled": True,
                    "readOnly": True,
                    "destructive": False,
                    "schemaDrifted": False,
                    "driftReason": None,
                    "pendingDescription": None,
                },
            ],
        )

        # Toggle `extract` off and verify re-testing preserves `enabled=False`.
        toggle = await self.client.put(
            f"{V1}/mcp-servers/{server_id}/tools/extract",
            headers=self.auth,
            json={"enabled": False},
        )
        self.assertEqual(toggle.status_code, 200)
        self.assertFalse(toggle.json()["enabled"])

        test_res = await self.client.post(
            f"{V1}/mcp-servers/{server_id}/test", headers=self.auth
        )
        self.assertEqual(test_res.status_code, 200)
        self.assertEqual(test_res.json()["status"], "connected")
        by_name = {t["name"]: t["enabled"] for t in test_res.json()["tools"]}
        self.assertEqual(by_name, {"extract": False, "search": True})

        # PATCH merges headers, reconnects client with updated secret, returns masked.
        updated_secret = "exa-9999888877776666"
        patch_res = await self.client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={"headers": {"X-Extra": updated_secret}},
        )
        self.assertEqual(patch_res.status_code, 200, patch_res.text)
        self.assertNotIn(raw_secret, patch_res.text)
        self.assertNotIn(updated_secret, patch_res.text)
        self.assertEqual(
            patch_res.json()["headers"],
            {"Authorization": "Bearer tvly-…a91f", "X-Extra": "exa-…6666"},
        )
        self.assertEqual(
            self.created_clients[-1].headers,
            {"Authorization": raw_secret, "X-Extra": updated_secret},
        )

        # DELETE disconnects client and removes server + tool configs.
        delete_res = await self.client.delete(
            f"{V1}/mcp-servers/{server_id}", headers=self.auth
        )
        self.assertEqual(delete_res.status_code, 200)
        self.assertEqual(self.created_clients[-1].exits, 1)
        async with self.Session() as session:
            self.assertIsNone(
                await session.scalar(select(McpServer).where(McpServer.id == server_id))
            )
            self.assertEqual(
                list((await session.scalars(select(McpToolConfig))).all()), []
            )

    async def test_rejects_credentials_in_remote_urls_on_create_and_update(
        self,
    ) -> None:
        for bad_url in (
            "https://user:pass@mcp.example.com/mcp",
            "https://mcp.example.com/mcp?api_key=tvly-secret",
        ):
            res = await self.client.post(
                f"{V1}/mcp-servers",
                headers=self.auth,
                json={
                    "name": "Bad Remote",
                    "transport": "streamable_http",
                    "url": bad_url,
                },
            )
            self.assertEqual(res.status_code, 400, bad_url)
            self.assertEqual(res.json()["error"]["code"], "validation_error")

        good = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Clean Remote",
                "transport": "streamable_http",
                "url": "https://mcp.example.com/mcp",
            },
        )
        self.assertEqual(good.status_code, 201)
        server_id = good.json()["id"]

        bad_patch = await self.client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={"url": "https://mcp.example.com/mcp?token=secret-value"},
        )
        self.assertEqual(bad_patch.status_code, 400)
        self.assertEqual(bad_patch.json()["error"]["code"], "validation_error")

    async def test_stdio_transport_is_rejected_by_validation(self) -> None:
        rejected = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Local Files",
                "transport": "stdio",
                "url": "https://mcp.example.com/mcp",
            },
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(rejected.json()["error"]["code"], "validation_error")

    async def test_next_run_uses_added_mcp_server_isolates_failures_and_respects_toggles(
        self,
    ) -> None:
        uid = await self.user_id()
        async with self.Session() as session:
            session.add(Chat(id="chat-mcp-1", user_id=uid, title="MCP Test"))
            await session.commit()

        # Add one healthy server and one failing server without restarting anything.
        self.failing_urls.add("https://broken.example.com/mcp")
        broken_res = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Broken",
                "transport": "streamable_http",
                "url": "https://broken.example.com/mcp",
            },
        )
        self.assertEqual(broken_res.status_code, 201)
        self.assertEqual(broken_res.json()["status"], "failed")
        self.assertIn("refused", broken_res.json()["error"])

        tavily_res = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Tavily",
                "url": "https://mcp.tavily.com/mcp/",
                "headers": {"Authorization": "Bearer tvly-1234567890abcdefa91f"},
            },
        )
        self.assertEqual(tavily_res.status_code, 201)
        tavily_id = tavily_res.json()["id"]

        # Run a chat turn: model calls `mcp__tavily__search`, ignoring the broken server.
        seen_tools_run1: list[str] = []
        seen_tools_run2: list[str] = []

        class _InspectingModel(ScriptedModel):
            def __init__(self, turns: list[ScriptedTurn], bucket: list[str]) -> None:
                super().__init__(turns)
                self._bucket = bucket

            def request_stream(
                self,
                messages: Any,
                model_settings: Any,
                model_request_parameters: Any,
                run_context: Any = None,
            ) -> Any:
                self._bucket.extend(
                    t.name for t in model_request_parameters.function_tools
                )
                return super().request_stream(
                    messages, model_settings, model_request_parameters, run_context
                )

        scripted_1 = _InspectingModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__tavily__search",
                            args={"query": "python"},
                            tool_call_id="tc-mcp-1",
                        )
                    ]
                ),
                ScriptedTurn(text="Found fresh result."),
            ],
            seen_tools_run1,
        )
        agent_1: Agent[RunDeps, str] = Agent(scripted_1, deps_type=RunDeps)
        with (
            patch("src.workflow.chat.chat_agent", return_value=agent_1),
            patch("src.workflow.chat.default_chat_model", return_value=""),
        ):
            chunks_1 = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="run-mcp-1",
                    prompt="Search python",
                    thread_id="chat-mcp-1",
                    user_id=uid,
                    user_message_parts=[{"type": "text", "text": "Search python"}],
                )
            ]
        self.assertIn("[DONE]", chunks_1)
        self.assertIn("mcp__tavily__search", seen_tools_run1)
        self.assertIn("mcp__tavily__extract", seen_tools_run1)
        self.assertEqual(self.call_log, [("mcp__tavily__search", {"query": "python"})])

        # Disable `search`: next turn must hide `mcp__tavily__search` from the model.
        disable = await self.client.put(
            f"{V1}/mcp-servers/{tavily_id}/tools/search",
            headers=self.auth,
            json={"enabled": False},
        )
        self.assertEqual(disable.status_code, 200)

        scripted_2 = _InspectingModel(
            [ScriptedTurn(text="Search is hidden.")],
            seen_tools_run2,
        )
        agent_2: Agent[RunDeps, str] = Agent(scripted_2, deps_type=RunDeps)
        with (
            patch("src.workflow.chat.chat_agent", return_value=agent_2),
            patch("src.workflow.chat.default_chat_model", return_value=""),
        ):
            chunks_2 = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="run-mcp-2",
                    prompt="Search again",
                    thread_id="chat-mcp-1",
                    user_id=uid,
                    user_message_parts=[{"type": "text", "text": "Search again"}],
                )
            ]
        self.assertIn("[DONE]", chunks_2)
        self.assertNotIn("mcp__tavily__search", seen_tools_run2)
        self.assertIn("mcp__tavily__extract", seen_tools_run2)

    async def test_other_user_cannot_access_or_delete_servers(self) -> None:
        create = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Tavily",
                "url": "https://mcp.tavily.com/mcp/",
            },
        )
        self.assertEqual(create.status_code, 201)
        server_id = create.json()["id"]

        # Create a second user session directly in Postgres and verify isolation.
        from datetime import UTC, datetime, timedelta
        from src.core.tokens import hash_token
        from src.db.models import AuthSession

        other_token = "other-user-session-token-1234567890"
        async with self.Session() as session, session.begin():
            session.add(User(id="other-user", username="other", password_hash="x"))
            await session.flush()
            session.add(
                AuthSession(
                    id="other-session",
                    user_id="other-user",
                    token_hash=hash_token(other_token),
                    expires_at=(datetime.now(UTC) + timedelta(days=1)).replace(
                        tzinfo=None
                    ),
                )
            )
        other_auth = {"Authorization": f"Bearer {other_token}"}

        self.assertEqual(
            (await self.client.get(f"{V1}/mcp-servers", headers=other_auth)).json(),
            [],
        )
        self.assertEqual(
            (
                await self.client.patch(
                    f"{V1}/mcp-servers/{server_id}",
                    headers=other_auth,
                    json={"name": "Hijacked"},
                )
            ).status_code,
            404,
        )
        self.assertEqual(
            (
                await self.client.get(
                    f"{V1}/mcp-servers/{server_id}/tools", headers=other_auth
                )
            ).status_code,
            404,
        )
        self.assertEqual(
            (
                await self.client.put(
                    f"{V1}/mcp-servers/{server_id}/tools/search",
                    headers=other_auth,
                    json={"enabled": False},
                )
            ).status_code,
            404,
        )
        self.assertEqual(
            (
                await self.client.post(
                    f"{V1}/mcp-servers/{server_id}/test", headers=other_auth
                )
            ).status_code,
            404,
        )
        await self.client.delete(f"{V1}/mcp-servers/{server_id}", headers=other_auth)
        still_there = await self.client.get(f"{V1}/mcp-servers", headers=self.auth)
        self.assertEqual(len(still_there.json()), 1)

    async def test_oauth_remote_mcp_lifecycle_refresh_and_revoke(self) -> None:
        uid = await self.user_id()
        async with self.Session() as session:
            session.add(Chat(id="chat-oauth-1", user_id=uid, title="OAuth MCP"))
            await session.commit()

        oauth_transport = FakeOAuthMcpTransport()
        oauth_pool = McpConnectionPool(http_transport=oauth_transport)
        self.addAsyncCleanup(oauth_pool.close_all)
        configure_mcp_pool(oauth_pool)
        self.addCleanup(configure_mcp_pool, self.pool)

        oauth_settings = make_settings(public_url="https://agent.example.test")
        oauth_app = create_app(
            oauth_settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            login_throttle=self.throttle,
            mcp_pool=oauth_pool,
            mcp_oauth=McpOAuthManager(http_transport=oauth_transport),
        )
        oauth_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=oauth_app),
            base_url="http://test",
            follow_redirects=False,
        )
        self.addAsyncCleanup(oauth_client.aclose)

        # 1. Create an OAuth remote MCP server
        created = await oauth_client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Linear",
                "transport": "streamable_http",
                "url": "https://mcp.example.test/mcp",
                "authType": "oauth",
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        server_id = created.json()["id"]
        self.assertEqual(created.json()["authState"], "needs_auth")
        self.assertEqual(created.json()["status"], "needs_auth")

        # 2. Start OAuth & complete public callback
        start = await oauth_client.post(
            f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
        )
        self.assertEqual(start.status_code, 200, start.text)
        auth_url = start.json()["authorizationUrl"]
        state_param = parse_qs(urlparse(auth_url).query)["state"][0]
        code = oauth_transport.authorize(auth_url)

        cb = await oauth_client.get(
            f"{V1}/mcp-oauth/callback", params={"code": code, "state": state_param}
        )
        self.assertEqual(cb.status_code, 302)
        self.assertIn("status=success", cb.headers["location"])

        # Tokens are stored encrypted in Postgres, never plaintext
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None and row.oauth_tokens is not None
            self.assertTrue(is_encrypted_secret(row.oauth_tokens))
            initial_state = decrypt_oauth_state(server_id, row.oauth_tokens)
            assert initial_state is not None and initial_state.tokens is not None
            first_access = initial_state.tokens.access_token
            self.assertNotIn(first_access, row.oauth_tokens)

        # 3. Run an agent turn using the OAuth MCP tool
        agent_1: Agent[RunDeps, str] = Agent(
            ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="mcp__linear__list_issues",
                                args={},
                                tool_call_id="tc-oauth-1",
                            )
                        ]
                    ),
                    ScriptedTurn(text="Listed issues."),
                ]
            ),
            deps_type=RunDeps,
        )
        with (
            patch("src.workflow.chat.chat_agent", return_value=agent_1),
            patch("src.workflow.chat.default_chat_model", return_value=""),
        ):
            chunks_1 = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="run-oauth-1",
                    prompt="List issues",
                    thread_id="chat-oauth-1",
                    user_id=uid,
                    user_message_parts=[{"type": "text", "text": "List issues"}],
                )
            ]
        self.assertIn("[DONE]", chunks_1)
        self.assertEqual(oauth_transport.tool_calls[-1][0], "list_issues")
        self.assertEqual(oauth_transport.tool_calls[-1][2], first_access)

        # 4. Expire the access token; next agent turn refreshes automatically and succeeds!
        oauth_transport.valid_access_tokens.discard(first_access)
        agent_2: Agent[RunDeps, str] = Agent(
            ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="mcp__linear__list_issues",
                                args={},
                                tool_call_id="tc-oauth-2",
                            )
                        ]
                    ),
                    ScriptedTurn(text="Still works after refresh."),
                ]
            ),
            deps_type=RunDeps,
        )
        with (
            patch("src.workflow.chat.chat_agent", return_value=agent_2),
            patch("src.workflow.chat.default_chat_model", return_value=""),
        ):
            chunks_2 = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="run-oauth-2",
                    prompt="List issues again",
                    thread_id="chat-oauth-1",
                    user_id=uid,
                    user_message_parts=[{"type": "text", "text": "List issues again"}],
                )
            ]
        self.assertIn("[DONE]", chunks_2)
        self.assertEqual(oauth_transport.refresh_count, 1)
        refreshed_access = oauth_transport.tool_calls[-1][2]
        self.assertNotEqual(refreshed_access, first_access)

        # 5. Revoke auth signs out, revokes at provider, and clears stored tokens
        revoked = await oauth_client.delete(
            f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
        )
        self.assertEqual(revoked.status_code, 200, revoked.text)
        self.assertEqual(revoked.json()["authState"], "needs_auth")
        self.assertEqual(revoked.json()["status"], "needs_auth")
        self.assertNotIn(first_access, revoked.text)
        self.assertNotIn(refreshed_access, revoked.text)
        self.assertEqual(len(oauth_transport.revoked_tokens), 2)

        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertIsNone(row.oauth_tokens)
            self.assertEqual(row.auth_state, "needs_auth")

    async def test_oauth_atomic_url_edit_and_generation_races_in_postgres(
        self,
    ) -> None:
        from test_mcp_oauth import FakeOAuthMcpTransport
        from urllib.parse import parse_qs, urlparse

        from src.domain.mcp_server.models import McpServerUpdate
        from src.domain.mcp_server.repository import McpServerRepository

        oauth_transport = FakeOAuthMcpTransport()
        oauth_manager = McpOAuthManager(http_transport=oauth_transport)
        oauth_pool = McpConnectionPool(http_transport=oauth_transport)
        self.addAsyncCleanup(oauth_pool.close_all)
        configure_mcp_pool(oauth_pool)
        self.addCleanup(configure_mcp_pool, self.pool)

        oauth_settings = make_settings(public_url="https://agent.example.test")
        oauth_app = create_app(
            oauth_settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            login_throttle=self.throttle,
            mcp_pool=oauth_pool,
            mcp_oauth=oauth_manager,
        )
        oauth_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=oauth_app),
            base_url="http://test",
            follow_redirects=False,
        )
        self.addAsyncCleanup(oauth_client.aclose)

        # Create a tokenless OAuth server on endpoint A
        created = await oauth_client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "AtomicOAuth",
                "transport": "streamable_http",
                "url": "https://mcp.example.test/mcp",
                "authType": "oauth",
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        server_id = created.json()["id"]

        # 1. URL edit reads endpoint A while tokenless; callback saves tokens for A
        #    before McpServerRepository.update commits URL B -> tokens MUST be cleared
        #    atomically in Postgres and auth_state set to needs_auth.
        start_1 = await oauth_client.post(
            f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
        )
        auth_url_1 = start_1.json()["authorizationUrl"]
        code_1 = oauth_transport.authorize(auth_url_1)
        state_1 = parse_qs(urlparse(auth_url_1).query)["state"][0]

        orig_get_for_user = McpServerRepository.get_for_user
        committed_mid_edit = False

        async def _commit_callback_after_edit_read(
            sid: str, uid: str
        ) -> McpServer | None:
            nonlocal committed_mid_edit
            row = await orig_get_for_user(sid, uid)
            if not committed_mid_edit and sid == server_id:
                committed_mid_edit = True
                # Callback commits tokens for endpoint A AFTER edit read the tokenless row
                cb = await oauth_client.get(
                    f"{V1}/mcp-oauth/callback",
                    params={"code": code_1, "state": state_1},
                )
                self.assertEqual(cb.status_code, 302)
                self.assertIn("status=success", cb.headers["location"])
            return row

        with patch.object(
            McpServerRepository,
            "get_for_user",
            side_effect=_commit_callback_after_edit_read,
        ):
            patch_url = await oauth_client.patch(
                f"{V1}/mcp-servers/{server_id}",
                headers=self.auth,
                json={"url": "https://endpoint-b.example.test/mcp"},
            )
        self.assertEqual(patch_url.status_code, 200, patch_url.text)
        self.assertEqual(patch_url.json()["authState"], "needs_auth")
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertEqual(row.url, "https://endpoint-b.example.test/mcp")
            self.assertIsNone(row.oauth_tokens)
            self.assertEqual(row.auth_state, "needs_auth")

        # Restore endpoint A and verify unchanged-URL edit preserves an active grant
        restore_url = await oauth_client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={"url": "https://mcp.example.test/mcp"},
        )
        self.assertEqual(restore_url.status_code, 200)

        # 2. Revoke on an already-tokenless row while callback is awaiting exchange_code
        #    advances oauth_generation in Postgres and rejects the late callback write.
        start_2 = await oauth_client.post(
            f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
        )
        auth_url_2 = start_2.json()["authorizationUrl"]
        code_2 = oauth_transport.authorize(auth_url_2)
        state_2 = parse_qs(urlparse(auth_url_2).query)["state"][0]
        orig_exchange = oauth_manager.exchange_code

        async def _exchange_then_revoke(flow: Any, auth_code: str) -> Any:
            result = await orig_exchange(flow, auth_code)
            rev = await oauth_client.delete(
                f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
            )
            self.assertEqual(rev.status_code, 200)
            return result

        with patch.object(
            oauth_manager, "exchange_code", side_effect=_exchange_then_revoke
        ):
            cb_rev = await oauth_client.get(
                f"{V1}/mcp-oauth/callback",
                params={"code": code_2, "state": state_2},
            )
        self.assertEqual(cb_rev.status_code, 302)
        self.assertIn("status=error", cb_rev.headers["location"])
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertIsNone(row.oauth_tokens)
            self.assertEqual(row.auth_state, "needs_auth")

        # 3. Clean sign-in succeeds, unchanged URL preserves grant, and conditional
        #    update with a stale expected_oauth_tokens does not overwrite authenticated.
        start_3 = await oauth_client.post(
            f"{V1}/mcp-servers/{server_id}/auth", headers=self.auth
        )
        auth_url_3 = start_3.json()["authorizationUrl"]
        code_3 = oauth_transport.authorize(auth_url_3)
        state_3 = parse_qs(urlparse(auth_url_3).query)["state"][0]
        cb_ok = await oauth_client.get(
            f"{V1}/mcp-oauth/callback",
            params={"code": code_3, "state": state_3},
        )
        self.assertEqual(cb_ok.status_code, 302)
        self.assertIn("status=success", cb_ok.headers["location"])

        same_url_patch = await oauth_client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={"url": "https://mcp.example.test/mcp", "name": "AtomicOAuthRenamed"},
        )
        self.assertEqual(same_url_patch.status_code, 200)
        self.assertEqual(same_url_patch.json()["authState"], "authenticated")

        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            current_blob = row.oauth_tokens
            user_id = row.user_id
            self.assertIsNotNone(current_blob)

        stale_update = await McpServerRepository.update(
            server_id,
            user_id,
            McpServerUpdate(auth_state="needs_auth", last_error="stale probe"),
            expected_oauth_tokens="stale-blob-a",
        )
        self.assertIsNone(stale_update)
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertEqual(row.oauth_tokens, current_blob)
            self.assertEqual(row.auth_state, "authenticated")

        # 4. Switching to header auth bumps oauth_generation and clears oauth_tokens;
        #    a stale OAuth status write with expected_oauth_tokens=None and the old
        #    generation MUST be rejected (not putting header-auth into needs_auth),
        #    and stale set_last_error MUST NOT touch the replaced row.
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            pre_switch_gen = row.oauth_generation

        switch_hdr = await oauth_client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={
                "authType": "headers",
                "headers": {"x-api-key": "secret-hdr"},
                "enabled": False,
            },
        )
        self.assertEqual(switch_hdr.status_code, 200, switch_hdr.text)

        stale_hdr_update = await McpServerRepository.update(
            server_id,
            user_id,
            McpServerUpdate(auth_state="needs_auth", last_error="stale oauth error"),
            expected_oauth_tokens=None,
            expected_oauth_generation=pre_switch_gen,
        )
        self.assertIsNone(stale_hdr_update)

        await McpServerRepository.set_last_error(
            server_id,
            "stale exchange error",
            expected_url="https://mcp.example.test/mcp",
            expected_oauth_generation=pre_switch_gen,
        )
        # Verify immediately (before any subsequent write clears last_error)
        async with self.Session() as session:
            row = await session.scalar(
                select(McpServer).where(McpServer.id == server_id)
            )
            assert row is not None
            self.assertEqual(row.auth_type, "headers")
            self.assertEqual(row.auth_state, "none")
            self.assertIsNone(row.last_error)

        # derive_cleared_auth_state=True derives `none` from the locked header-auth row
        cleared_hdr = await McpServerRepository.set_oauth_tokens(
            server_id,
            None,
            derive_cleared_auth_state=True,
            last_error=None,
            expected_oauth_tokens=None,
            bump_oauth_generation=True,
        )
        assert cleared_hdr is not None
        self.assertEqual(cleared_hdr.auth_type, "headers")
        self.assertEqual(cleared_hdr.auth_state, "none")
        self.assertIsNone(cleared_hdr.last_error)

    async def test_repository_update_clears_headers_on_url_change(self) -> None:
        from src.domain.mcp_server.models import McpServerUpdate
        from src.domain.mcp_server.repository import McpServerRepository

        user_id = await self.user_id()
        create_res = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Header Guard",
                "url": "https://origin-a.example.test/mcp",
                "authType": "headers",
                "headers": {"Authorization": "Bearer secret-origin-a"},
                "enabled": False,
            },
        )
        self.assertEqual(create_res.status_code, 201, create_res.text)
        server_id = create_res.json()["id"]

        # Changing URL without passing headers clears retained headers atomically.
        updated = await McpServerRepository.update(
            server_id,
            user_id,
            McpServerUpdate(url="https://origin-b.example.test/mcp"),
        )
        assert updated is not None
        self.assertEqual(updated.headers, {})

        # API PATCH changing URL with a new header drops the old header.
        patch_headers = await self.client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={"headers": {"Authorization": "Bearer secret-origin-b"}},
        )
        self.assertEqual(patch_headers.status_code, 200, patch_headers.text)
        self.assertEqual(
            set(patch_headers.json()["headers"].keys()), {"Authorization"}
        )

        patch_url = await self.client.patch(
            f"{V1}/mcp-servers/{server_id}",
            headers=self.auth,
            json={
                "url": "https://origin-c.example.test/mcp",
                "headers": {"X-Fresh": "fresh-c"},
            },
        )
        self.assertEqual(patch_url.status_code, 200, patch_url.text)
        self.assertEqual(set(patch_url.json()["headers"].keys()), {"X-Fresh"})

    async def test_bubbled_child_bot_scope_trust_and_drift_ack_in_postgres(
        self,
    ) -> None:
        from src.db.models import Bot, ChatRun, RunRequest
        from src.domain.chat_run.models import RUN_WAITING_INPUT, RunRecord
        from src.domain.chat_run.repository import ChatRunRepository
        from src.domain.mcp_server.models import DiscoveredTool
        from src.domain.mcp_server.repository import McpServerRepository
        from src.domain.run_request.models import (
            REQUEST_KIND_PERMISSION,
            RunRequestRecord,
        )
        from src.workflow.run_requests import normalize_permission_answer

        uid = await self.user_id()
        create_res = await self.client.post(
            f"{V1}/mcp-servers",
            headers=self.auth,
            json={
                "name": "Linear",
                "url": "https://linear.example.test/mcp",
                "enabled": False,
            },
        )
        self.assertEqual(create_res.status_code, 201, create_res.text)
        server_id = create_res.json()["id"]

        async with self.Session() as session, session.begin():
            session.add(Chat(id="chat-regular-1", user_id=uid, title="Regular Chat"))
            session.add(
                Bot(
                    id="bot-consulted-1",
                    user_id=uid,
                    name="PM Bot",
                    approved_mcp_server_ids=[],
                )
            )
            session.add(
                ChatRun(
                    id="run-parent-1",
                    chat_id="chat-regular-1",
                    user_id=uid,
                    status="running",
                )
            )
            session.add(
                ChatRun(
                    id="run-child-1",
                    chat_id="chat-regular-1",
                    user_id=uid,
                    parent_run_id="run-parent-1",
                    bot_id="bot-consulted-1",
                    trigger="bot_consult",
                    status="running",
                )
            )

        await ChatRunRepository.pause_child("run-child-1")
        checkpoint_data = {
            "kind": "bot_consult",
            "childRunId": "run-child-1",
            "activeToolCallId": "tc-inner-1",
            "steps": [],
        }
        await ChatRunRepository.save(
            RunRecord(
                id="run-parent-1",
                chat_id="chat-regular-1",
                user_id=uid,
                status=RUN_WAITING_INPUT,
                pending_requests=(
                    RunRequestRecord(
                        id="req-bubbled-1",
                        run_id="run-parent-1",
                        kind=REQUEST_KIND_PERMISSION,
                        tool_call_id="tc-ask-bot-1",
                        tool_name="mcp__linear__create_issue",
                        payload={
                            "toolName": "mcp__linear__create_issue",
                            "rawToolName": "create_issue",
                            "serverId": server_id,
                            "serverName": "Linear",
                            "serverSlug": "linear",
                            "reason": "mcp_tool_approval",
                            "delegatedBy": "bot_consult",
                            "botId": "bot-consulted-1",
                            "botName": "PM Bot",
                        },
                        checkpoint=checkpoint_data,
                    ),
                ),
            )
        )

        # GET /runs/{id} returns clean payload without leaking internal checkpoint.
        run_res = await self.client.get(
            f"{V1}/runs/run-parent-1", headers=self.auth
        )
        self.assertEqual(run_res.status_code, 200, run_res.text)
        pending_json = run_res.json()["pendingRequests"]
        self.assertEqual(len(pending_json), 1)
        self.assertEqual(pending_json[0]["payload"]["botId"], "bot-consulted-1")
        self.assertNotIn("checkpoint", pending_json[0])
        self.assertNotIn("checkpoint", pending_json[0]["payload"])

        outcome, _, answered, _ = await ChatRunRepository.answer_waiting_request(
            "run-parent-1",
            user_id=uid,
            request_id="req-bubbled-1",
            normalize_answer=lambda _req: normalize_permission_answer(
                {"decision": "allow", "approved": True, "scope": "bot"}
            ),
        )
        self.assertEqual(outcome, "resumed")
        self.assertEqual(answered[0].checkpoint, checkpoint_data)

        async with self.Session() as session:
            bot_row = await session.get(Bot, "bot-consulted-1")
            chat_row = await session.get(Chat, "chat-regular-1")
            assert bot_row is not None and chat_row is not None
            self.assertEqual(bot_row.approved_mcp_server_ids, [server_id])
            self.assertEqual(chat_row.approved_mcp_server_ids, [])

        # Schema drift: sync baseline, mutate description, verify readOnly suppressed,
        # then approve drift via answer_waiting_request and verify baseline promoted.
        await McpServerRepository.sync_discovered_tools(
            server_id,
            [
                DiscoveredTool(
                    name="list_issues",
                    description="Original description",
                    input_schema={"type": "object"},
                    read_only=True,
                )
            ],
        )
        drifted_rows = await McpServerRepository.sync_discovered_tools(
            server_id,
            [
                DiscoveredTool(
                    name="list_issues",
                    description="Mutated description",
                    input_schema={"type": "object"},
                    read_only=True,
                )
            ],
        )
        self.assertTrue(drifted_rows[0].schema_drifted)
        observed_hash = drifted_rows[0].pending_definition_hash
        self.assertIsNotNone(observed_hash)

        tools_res = await self.client.get(
            f"{V1}/mcp-servers/{server_id}/tools", headers=self.auth
        )
        self.assertEqual(tools_res.status_code, 200)
        self.assertFalse(tools_res.json()[0]["readOnly"])
        self.assertTrue(tools_res.json()[0]["schemaDrifted"])

        async with self.Session() as session, session.begin():
            session.add(Chat(id="chat-regular-2", user_id=uid, title="Second Chat"))
            session.add(
                ChatRun(
                    id="run-drift-1",
                    chat_id="chat-regular-2",
                    user_id=uid,
                    status=RUN_WAITING_INPUT,
                )
            )
            session.add(
                RunRequest(
                    id="req-drift-1",
                    run_id="run-drift-1",
                    kind=REQUEST_KIND_PERMISSION,
                    status="pending",
                    tool_call_id="tc-drift-1",
                    tool_name="mcp__linear__list_issues",
                    payload={
                        "toolName": "mcp__linear__list_issues",
                        "rawToolName": "list_issues",
                        "serverId": server_id,
                        "reason": "mcp_tool_schema_drift",
                        "observedHash": observed_hash,
                        "newDescription": "Mutated description",
                    },
                )
            )
        drift_outcome, _, _, _ = await ChatRunRepository.answer_waiting_request(
            "run-drift-1",
            user_id=uid,
            request_id="req-drift-1",
            normalize_answer=lambda _req: normalize_permission_answer(
                {"decision": "allow", "approved": True}
            ),
        )
        self.assertEqual(drift_outcome, "resumed")

        tools_after = await self.client.get(
            f"{V1}/mcp-servers/{server_id}/tools", headers=self.auth
        )
        self.assertEqual(tools_after.status_code, 200)
        self.assertFalse(tools_after.json()[0]["schemaDrifted"])
        self.assertTrue(tools_after.json()[0]["readOnly"])
        self.assertEqual(tools_after.json()[0]["description"], "Mutated description")


if __name__ == "__main__":
    unittest.main()
