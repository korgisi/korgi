"""Unit tests for MCP helpers, resilient toolset, and connection pool."""

from __future__ import annotations

import asyncio
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_ai.messages import ModelRequest, ToolCallPart, ToolReturnPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from src.api.mcp_mapping import mcp_server_response, mcp_tool_infos
from src.api.schemas.mcp import UpdateMcpServerRequest
from src.api.services.mcp import McpServersService
from src.core.run_limits import default_run_limits
from src.core.secrets import configure_secrets
from src.db.models import McpServer, McpToolConfig
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_INTERRUPTED, STOP_END_TURN
from src.domain.mcp_server.models import (
    MCP_AUTH_STATE_NEEDS_AUTH,
    MCP_STATUS_CONNECTED,
    MCP_STATUS_DISABLED,
    MCP_STATUS_FAILED,
    MCP_STATUS_NEEDS_AUTH,
    MCP_TRANSPORT_STREAMABLE_HTTP,
    DiscoveredTool,
)
from src.mcp.helpers import (
    config_hash_for_server,
    decrypt_server_headers,
    encrypt_server_headers,
    format_mcp_error,
    mask_encrypted_headers,
    merge_server_headers,
    namespaced_tool_name,
    slugify_server_name,
    tool_prefix_for_slug,
    validate_remote_url,
)
from src.mcp.pool import (
    McpConnectionPool,
    OAuthMcpServerStreamableHTTP,
    PoolSnapshot,
    configure_mcp_pool,
    default_mcp_client_factory,
)
from src.mcp.toolset import ResilientMcpToolset
from src.core.run_limits import RunLimitOverrides
from src.workflow import workflow_sse_source
from src.workflow.loop import run_step_loop
from src.workflow.state import WorkflowDeps

TEST_SECRET_KEY = "m" * 32 + "-mcp-unit-test-secret-key"
_ANY_VALIDATOR = SchemaValidator({"type": "any"})


def _make_server(**overrides: Any) -> McpServer:
    defaults: dict[str, Any] = {
        "id": "srv-1",
        "user_id": "user-1",
        "name": "Tavily",
        "slug": "tavily",
        "transport": MCP_TRANSPORT_STREAMABLE_HTTP,
        "url": "https://mcp.tavily.com/mcp/",
        "headers": {},
        "enabled": True,
        "auth_type": "headers",
        "auth_state": "none",
        "oauth_tokens": None,
        "last_error": None,
    }
    defaults.update(overrides)
    return McpServer(**defaults)


class FakeMcpClient(AbstractToolset[Any]):
    """In-memory fake matching the pydantic-ai `MCPServer` lifecycle interface."""

    def __init__(
        self,
        *,
        slug: str,
        tools: list[tuple[str, str, bool]] | None = None,
        fail_enter: Exception | None = None,
        fail_list: Exception | None = None,
        fail_get_tools: Exception | None = None,
        fail_call_tool: Exception | None = None,
        list_gate: asyncio.Event | None = None,
        list_started: asyncio.Event | None = None,
    ) -> None:
        self.slug = slug
        self.tools = (
            tools if tools is not None else [("search", "Search the web", True)]
        )
        self.fail_enter = fail_enter
        self.fail_list = fail_list
        self.fail_get_tools = fail_get_tools
        self.fail_call_tool = fail_call_tool
        self.list_gate = list_gate
        self.list_started = list_started
        self.enters = 0
        self.exits = 0
        self.is_running = False

    @property
    def id(self) -> str | None:
        return f"fake-{self.slug}"

    async def __aenter__(self) -> FakeMcpClient:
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
        if self.list_started is not None:
            self.list_started.set()
        if self.list_gate is not None:
            await self.list_gate.wait()
        if self.fail_list is not None:
            raise self.fail_list
        return [
            SimpleNamespace(
                name=name,
                description=desc,
                annotations=SimpleNamespace(readOnlyHint=read_only),
            )
            for name, desc, read_only in self.tools
        ]

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
        if self.fail_get_tools is not None:
            raise self.fail_get_tools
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
        if self.fail_call_tool is not None:
            raise self.fail_call_tool
        return {"called": name, "args": tool_args}


class TestMcpHelpers(unittest.TestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    def tearDown(self) -> None:
        configure_secrets(None)

    def test_slugify_and_namespacing(self) -> None:
        self.assertEqual(
            slugify_server_name("Parallel Web Search"), "parallel_web_search"
        )
        self.assertEqual(slugify_server_name("  Tavily!! "), "tavily")
        self.assertEqual(slugify_server_name("___"), "server")
        self.assertEqual(slugify_server_name("Tavily", {"tavily"}), "tavily_2")
        self.assertEqual(
            slugify_server_name("Tavily", {"tavily", "tavily_2"}), "tavily_3"
        )
        prefix = tool_prefix_for_slug("tavily")
        self.assertEqual(f"{prefix}_search", namespaced_tool_name("tavily", "search"))
        self.assertEqual(
            namespaced_tool_name("tavily", "search"), "mcp__tavily__search"
        )

    def test_validate_remote_url(self) -> None:
        self.assertEqual(
            validate_remote_url("  https://mcp.tavily.com/mcp/ "),
            "https://mcp.tavily.com/mcp/",
        )
        self.assertEqual(
            validate_remote_url("https://mcp.example.com/mcp?version=2&region=eu"),
            "https://mcp.example.com/mcp?version=2&region=eu",
        )
        for bad in (
            "",
            "ftp://example.com",
            "https://",
            "not-a-url",
            "https://user:pass@mcp.example.com/mcp",
            "https://user@mcp.example.com/mcp",
            "https://mcp.example.com/mcp?api_key=tvly-secret",
            "https://mcp.example.com/mcp?tavilyApiKey=tvly-secret",
            "https://mcp.example.com/mcp?token=abc",
            "https://mcp.example.com/mcp?access_token=abc",
            "https://mcp.example.com/mcp?secret=xyz",
            "https://mcp.example.com/mcp?auth=123",
        ):
            with self.assertRaises(ValueError, msg=bad):
                validate_remote_url(bad)

    def test_format_mcp_error_scrubs_secrets(self) -> None:
        raw_header = "Bearer tvly-1234567890abcdefa91f "
        exc = ValueError(
            f"Illegal header value {raw_header.encode('utf-8')!r} for token tvly-1234567890abcdefa91f"
        )
        formatted = format_mcp_error(exc, secrets=(raw_header, "1"))
        self.assertNotIn("tvly-1234567890abcdefa91f", formatted)
        self.assertNotIn("Bearer tvly-", formatted)
        self.assertIn("[REDACTED]", formatted)
        self.assertIn("Illegal header value", formatted)

    def test_stateless_mapping_helpers(self) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        server = _make_server(
            headers=encrypt_server_headers(
                "srv-1",
                {"Authorization": "Bearer tvly-1234567890abcdefa91f"},
            ),
            created_at=now,
            updated_at=now,
        )
        tools = [
            McpToolConfig(
                id="t2",
                server_id="srv-1",
                tool_name="search",
                description="Search",
                enabled=True,
            ),
            McpToolConfig(
                id="t1",
                server_id="srv-1",
                tool_name="extract",
                description="Extract",
                enabled=False,
            ),
        ]
        infos = mcp_tool_infos("tavily", tools)
        self.assertEqual([t.name for t in infos], ["extract", "search"])
        self.assertEqual(infos[0].namespaced_name, "mcp__tavily__extract")
        resp = mcp_server_response(
            server, PoolSnapshot(status=MCP_STATUS_CONNECTED), tools
        )
        self.assertEqual(resp.headers, {"Authorization": "Bearer tvly-…a91f"})
        self.assertEqual(resp.tool_count, 2)
        self.assertEqual(resp.enabled_tool_count, 1)

    def test_secret_headers_encrypt_merge_and_mask(self) -> None:
        encrypted = encrypt_server_headers(
            "srv-1",
            {"Authorization": "Bearer tvly-1234567890abcdefa91f", "X-Tag": "tiny"},
        )
        self.assertNotIn("tvly-1234567890abcdefa91f", str(encrypted))
        self.assertEqual(
            decrypt_server_headers("srv-1", encrypted),
            {"Authorization": "Bearer tvly-1234567890abcdefa91f", "X-Tag": "tiny"},
        )
        self.assertEqual(
            mask_encrypted_headers("srv-1", encrypted),
            {"Authorization": "Bearer tvly-…a91f", "X-Tag": "••••"},
        )

        merged = merge_server_headers(
            "srv-1",
            encrypted,
            {"X-Tag": None, "X-Extra": "exa-9999999999999999"},
        )
        self.assertEqual(set(merged), {"Authorization", "X-Extra"})
        self.assertEqual(
            decrypt_server_headers("srv-1", merged)["Authorization"],
            "Bearer tvly-1234567890abcdefa91f",
        )
        self.assertEqual(
            mask_encrypted_headers("srv-1", {"Bad": "enc:v1:corrupted"}),
            {"Bad": "••••"},
        )

    def test_default_factory_builds_streamable_http_with_double_underscore_prefix(
        self,
    ) -> None:
        http_server = _make_server(slug="tavily", url="https://mcp.tavily.com/mcp/")
        http_client = default_mcp_client_factory(
            http_server, {"Authorization": "Bearer secret"}
        )
        self.assertIsInstance(http_client, MCPServerStreamableHTTP)
        self.assertEqual(http_client.tool_prefix, "mcp__tavily_")
        self.assertEqual(
            http_client.max_retries, default_run_limits().max_steps
        )

        oauth_client = default_mcp_client_factory(
            http_server,
            {},
            oauth_auth=httpx.BasicAuth("user", "pass"),
        )
        self.assertIsInstance(oauth_client, OAuthMcpServerStreamableHTTP)
        self.assertEqual(
            oauth_client.max_retries, default_run_limits().max_steps
        )

    def test_config_hash_changes_on_any_connection_field(self) -> None:
        base = _make_server()
        h1 = config_hash_for_server(base, headers={"A": "1"})
        h2 = config_hash_for_server(base, headers={"A": "2"})
        h3 = config_hash_for_server(
            _make_server(url="https://mcp.exa.ai/mcp"), headers={"A": "1"}
        )
        self.assertNotEqual(h1, h2)
        self.assertNotEqual(h1, h3)


class TestMcpConnectionPool(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    def tearDown(self) -> None:
        configure_secrets(None)

    async def test_reuses_client_and_reconnects_on_config_change(self) -> None:
        created: list[tuple[FakeMcpClient, dict[str, str]]] = []

        def factory(
            server: McpServer,
            headers: dict[str, str],
        ) -> FakeMcpClient:
            client = FakeMcpClient(slug=server.slug)
            created.append((client, dict(headers)))
            return client

        pool = McpConnectionPool(client_factory=factory)
        s1 = _make_server(
            headers=encrypt_server_headers(
                "srv-1", {"Authorization": "Bearer key-one"}
            )
        )
        snap1 = await pool.ensure_connected(s1)
        snap2 = await pool.ensure_connected(s1)
        self.assertEqual(snap1.status, MCP_STATUS_CONNECTED)
        self.assertEqual(snap2.status, MCP_STATUS_CONNECTED)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0][0].enters, 1)
        self.assertEqual(created[0][1], {"Authorization": "Bearer key-one"})

        # Config change closes previous client and opens a new one.
        s2 = _make_server(
            headers=encrypt_server_headers(
                "srv-1", {"Authorization": "Bearer key-two"}
            )
        )
        snap3 = await pool.ensure_connected(s2)
        self.assertEqual(snap3.status, MCP_STATUS_CONNECTED)
        self.assertEqual(len(created), 2)
        self.assertEqual(created[0][0].exits, 1)
        self.assertEqual(created[1][1], {"Authorization": "Bearer key-two"})

        await pool.close_all()
        self.assertEqual(created[1][0].exits, 1)

    async def test_needs_auth_and_disabled_and_failure_isolation(self) -> None:
        client = FakeMcpClient(
            slug="broken", fail_enter=RuntimeError("connection refused")
        )
        pool = McpConnectionPool(client_factory=lambda *_: client)

        needs_auth = _make_server(auth_state=MCP_AUTH_STATE_NEEDS_AUTH)
        self.assertEqual(
            (await pool.ensure_connected(needs_auth)).status, MCP_STATUS_NEEDS_AUTH
        )

        disabled = _make_server(enabled=False)
        self.assertEqual(
            (await pool.ensure_connected(disabled)).status, MCP_STATUS_DISABLED
        )

        failed = await pool.ensure_connected(_make_server(slug="broken"))
        self.assertEqual(failed.status, MCP_STATUS_FAILED)
        self.assertIn("connection refused", failed.error or "")

    async def test_test_server_on_disabled_server_closes_after_probe(self) -> None:
        client = FakeMcpClient(slug="probe")
        pool = McpConnectionPool(client_factory=lambda *_: client)
        snap = await pool.test_server(_make_server(slug="probe", enabled=False))
        self.assertEqual(snap.status, MCP_STATUS_CONNECTED)
        self.assertEqual(client.enters, 1)
        self.assertEqual(client.exits, 1)

    async def test_resilient_toolset_hides_disabled_tools_and_isolates_errors(
        self,
    ) -> None:
        fake = FakeMcpClient(
            slug="linear",
            tools=[
                ("list_issues", "List issues", True),
                ("delete_issue", "Delete issue", False),
            ],
        )
        toolset = ResilientMcpToolset(
            wrapped=fake,
            server_id="srv-1",
            slug="linear",
            disabled_tools=frozenset({"delete_issue"}),
        )
        async with toolset:
            tools = await toolset.get_tools(None)  # type: ignore[arg-type]
        self.assertEqual(list(tools.keys()), ["mcp__linear__list_issues"])
        meta = tools["mcp__linear__list_issues"].tool_def.metadata or {}
        self.assertTrue(meta["mcp"])
        self.assertTrue(meta["readOnlyHint"])

        # Mid-run failure returns empty dict instead of raising.
        recorded: list[str] = []
        broken = FakeMcpClient(
            slug="broken", fail_get_tools=RuntimeError("socket lost")
        )
        broken_toolset = ResilientMcpToolset(
            wrapped=broken,
            server_id="srv-2",
            slug="broken",
            on_error=recorded.append,
        )
        async with broken_toolset:
            self.assertEqual(await broken_toolset.get_tools(None), {})  # type: ignore[arg-type]
        self.assertEqual(recorded, ["socket lost"])

    async def test_ensure_connected_scrubs_secrets_from_failed_snapshot(self) -> None:
        raw_secret = "Bearer tvly-secret-token-value-9999 "

        def factory(server: McpServer, headers: Any) -> FakeMcpClient:
            return FakeMcpClient(
                slug=server.slug,
                fail_enter=ValueError(
                    f"Illegal header value {headers['Authorization'].encode('utf-8')!r}"
                ),
            )

        pool = McpConnectionPool(client_factory=factory)
        server = _make_server(
            headers=encrypt_server_headers("srv-1", {"Authorization": raw_secret})
        )
        snap = await pool.ensure_connected(server)
        self.assertEqual(snap.status, MCP_STATUS_FAILED)
        self.assertNotIn("tvly-secret-token-value-9999", snap.error or "")
        self.assertIn("[REDACTED]", snap.error or "")

    async def test_cancellation_during_list_tools_closes_acquired_client(self) -> None:
        gate = asyncio.Event()
        started = asyncio.Event()
        client = FakeMcpClient(slug="slow", list_gate=gate, list_started=started)
        pool = McpConnectionPool(client_factory=lambda *_: client)

        task = asyncio.create_task(pool.ensure_connected(_make_server(slug="slow")))
        waiter = asyncio.create_task(started.wait())
        try:
            done, _ = await asyncio.wait(
                {waiter, task}, timeout=2.0, return_when=asyncio.FIRST_COMPLETED
            )
            self.assertIn(waiter, done, "ensure_connected never reached list_tools")
        except BaseException:
            task.cancel()
            await asyncio.gather(task, waiter, return_exceptions=True)
            raise
        finally:
            if not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(client.enters, 1)
        self.assertEqual(client.exits, 1)
        self.assertFalse(client.is_running)

    async def test_call_tool_failure_reports_redacted_error_and_recovers_in_loop(
        self,
    ) -> None:
        recorded: list[str] = []
        secret = "tvly-live-secret-123456"
        flaky = FakeMcpClient(
            slug="tavily",
            fail_call_tool=ConnectionError(f"upstream reset for {secret}"),
        )
        toolset = ResilientMcpToolset(
            wrapped=flaky,
            server_id="srv-1",
            slug="tavily",
            secrets=(f"Bearer {secret}",),
            on_error=recorded.append,
        )

        # Direct call returns a structured error payload (does not suggest blindly
        # retrying a potentially committed write) and invokes on_error redacted.
        async with toolset:
            tools = await toolset.get_tools(None)  # type: ignore[arg-type]
            err_result = await toolset.call_tool(
                "mcp__tavily__search",
                {"query": "test"},
                None,  # type: ignore[arg-type]
                tools["mcp__tavily__search"],
            )
        self.assertTrue(err_result["error"])
        self.assertNotIn(secret, err_result["message"])
        self.assertIn("[REDACTED]", err_result["message"])
        self.assertEqual(len(recorded), 1)
        self.assertNotIn(secret, recorded[0])
        self.assertIn("[REDACTED]", recorded[0])

        # Server-provided ModelRetry text is also scrubbed before reaching the model.
        retry_client = FakeMcpClient(
            slug="tavily",
            fail_call_tool=ModelRetry(f"invalid key {secret}"),
        )
        retry_toolset = ResilientMcpToolset(
            wrapped=retry_client,
            server_id="srv-1",
            slug="tavily",
            secrets=(f"Bearer {secret}",),
        )
        async with retry_toolset:
            retry_tools = await retry_toolset.get_tools(None)  # type: ignore[arg-type]
            with self.assertRaises(ModelRetry) as caught_retry:
                await retry_toolset.call_tool(
                    "mcp__tavily__search",
                    {"query": "test"},
                    None,  # type: ignore[arg-type]
                    retry_tools["mcp__tavily__search"],
                )
        self.assertNotIn(secret, caught_retry.exception.message)
        self.assertIn("[REDACTED]", caught_retry.exception.message)
        self.assertIn("mcp__tavily__search", caught_retry.exception.message)
        self.assertIn("returned an error", caught_retry.exception.message)
        self.assertIn(
            "fix any missing or invalid arguments", caught_retry.exception.message
        )
        self.assertNotIn(
            "check the current state before repeating it",
            caught_retry.exception.message,
        )

        # Repeated failures of one MCP tool in the step loop deliver structured
        # ToolReturnParts back to the model without exhausting retries or failing
        # the turn.
        seen_requests: list[list[Any]] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__tavily__search",
                            args={"query": "first"},
                            tool_call_id="tc-fail-1",
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__tavily__search",
                            args={"query": "second"},
                            tool_call_id="tc-fail-2",
                        )
                    ]
                ),
                ScriptedTurn(text="Search is unavailable right now."),
            ],
            on_request=lambda msgs: seen_requests.append(list(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="t1",
            resource_id="u1",
            prompt="Search",
            context_instructions="",
            final_text_collector=[],
            toolsets=[toolset],
        )
        result = await run_step_loop(
            deps,
            agent_factory=lambda: agent,
            prompt="Search",
            usage_agent_name="chat",
            usage_model_name="",
        )
        self.assertEqual(result.status, "completed")
        self.assertIn("unavailable", result.output)
        self.assertEqual(len(seen_requests), 3)
        returned_ids = [
            part.tool_call_id
            for msg in seen_requests[-1]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(returned_ids, ["tc-fail-1", "tc-fail-2"])
        for msg in seen_requests[-1]:
            self.assertNotIn(secret, repr(msg))

    async def test_mark_error_does_not_overwrite_replacement_client_and_metadata_syncs(
        self,
    ) -> None:
        clients: list[FakeMcpClient] = []

        def factory(server: McpServer, headers: Any) -> FakeMcpClient:
            c = FakeMcpClient(slug=server.slug)
            clients.append(c)
            return c

        pool = McpConnectionPool(client_factory=factory)
        s1 = _make_server(id="srv-swap", slug="tavily")
        s2 = _make_server(
            id="srv-swap", slug="tavily", url="https://mcp.tavily.com/mcp/v2"
        )
        snap1 = await pool.ensure_connected(s1)
        snap2 = await pool.ensure_connected(s2)
        self.assertIsNot(snap1.client, snap2.client)

        # Late error from the replaced client must not mark the new client failed.
        pool.mark_error("srv-swap", "stale disconnect", client=snap1.client)
        cached = pool.get_cached_status(s2)
        assert cached is not None
        self.assertEqual(cached.status, MCP_STATUS_CONNECTED)

        # Within the tool-cache TTL, warm runs reuse cached tool metadata
        # without re-querying `list_tools()`, and pick up mutations once invalidated.
        client = snap2.client
        client.tools = [("search", "Mutated search", False)]
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[s2]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
        ):
            warm_ctx = await pool.load_run_toolsets("user-1")
            self.assertEqual(
                warm_ctx.tool_metadata,
                {
                    "mcp__tavily__search": {
                        "mcp": True,
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "openWorldHint": False,
                    }
                },
            )
            pool.invalidate_tools_cache("srv-swap")
            run_ctx = await pool.load_run_toolsets("user-1")
        self.assertEqual(
            run_ctx.tool_metadata,
            {
                "mcp__tavily__search": {
                    "mcp": True,
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "openWorldHint": False,
                }
            },
        )

        tool_metadata: dict[str, dict[str, Any]] = {
            "mcp__tavily__old_tool": {"mcp": True, "readOnlyHint": True}
        }
        client.tools = [("write_note", "Write note", False)]
        toolset = ResilientMcpToolset(
            wrapped=client,
            server_id="srv-swap",
            slug="tavily",
            tool_metadata=tool_metadata,
        )
        async with toolset:
            await toolset.get_tools(None)  # type: ignore[arg-type]
        self.assertEqual(
            tool_metadata,
            {
                "mcp__tavily__write_note": {
                    "mcp": True,
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "openWorldHint": False,
                }
            },
        )
        await pool.close_all()

    async def test_load_run_toolsets_skips_stale_snapshot_replaced_during_db_sync(
        self,
    ) -> None:
        clients: list[FakeMcpClient] = []

        def factory(server: McpServer, headers: Any) -> FakeMcpClient:
            c = FakeMcpClient(slug=server.slug)
            clients.append(c)
            return c

        pool = McpConnectionPool(client_factory=factory)
        server = _make_server(id="srv-race", slug="tavily")
        replacement = _make_server(
            id="srv-race", slug="tavily", url="https://mcp.tavily.com/mcp/v2"
        )

        async def sync_and_swap(
            server_id: str, discovered: tuple[DiscoveredTool, ...]
        ) -> list[McpToolConfig]:
            # Simulate a concurrent reconnect replacing the pool entry mid-load.
            await pool.ensure_connected(replacement)
            return []

        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(side_effect=sync_and_swap),
            ),
        ):
            ctx = await pool.load_run_toolsets("user-1")

        self.assertEqual(len(clients), 2)
        self.assertEqual(ctx.toolsets, [])
        self.assertEqual(ctx.tool_metadata, {})
        await pool.close_all()

    async def test_shutdown_cancellation_during_mcp_load_persists_interrupted(
        self,
    ) -> None:
        load_started = asyncio.Event()
        load_gate = asyncio.Event()

        class SlowPool(McpConnectionPool):
            async def load_run_toolsets(self, user_id: str) -> Any:
                load_started.set()
                await load_gate.wait()
                return await super().load_run_toolsets(user_id)

        configure_mcp_pool(SlowPool())
        self.addCleanup(configure_mcp_pool, None)

        interrupt_event = asyncio.Event()
        saved_records: list[Any] = []

        async def capture_save(record: Any) -> list[Any]:
            saved_records.append(record)
            return []

        mark_failed = AsyncMock()

        async def consume() -> None:
            async for _ in workflow_sse_source(
                stream_id="run-cancel-mcp",
                prompt="hello",
                thread_id="chat-1",
                user_id="user-1",
                user_message_parts=[{"type": "text", "text": "hello"}],
                interrupt_event=interrupt_event,
            ):
                pass

        with (
            patch("src.workflow.runner.ChatRunRepository.start", new=AsyncMock()),
            patch(
                "src.workflow.runner.UserRepository.get_run_settings",
                new=AsyncMock(return_value=RunLimitOverrides()),
            ),
            patch(
                "src.workflow.runner.MessageRepository.list_history_rows",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "src.workflow.runner.ChatRunRepository.save",
                new=AsyncMock(side_effect=capture_save),
            ),
            patch("src.workflow.runner.mark_run_failed", new=mark_failed),
        ):
            task = asyncio.create_task(consume())
            waiter = asyncio.create_task(load_started.wait())
            try:
                done, _ = await asyncio.wait(
                    {waiter, task}, timeout=2.0, return_when=asyncio.FIRST_COMPLETED
                )
                self.assertIn(waiter, done, "workflow never reached MCP loading")
            except BaseException:
                task.cancel()
                await asyncio.gather(task, waiter, return_exceptions=True)
                raise
            finally:
                if not waiter.done():
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)

            interrupt_event.set()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        mark_failed.assert_not_awaited()
        self.assertEqual(len(saved_records), 1)
        self.assertEqual(saved_records[0].status, RUN_INTERRUPTED)

    async def test_resilient_toolset_aligns_max_retries_with_run_limits(self) -> None:
        client = FakeMcpClient(slug="linear", tools=[("save_issue", "Save issue", False)])
        default_toolset = ResilientMcpToolset(
            wrapped=client,
            server_id="srv-linear",
            slug="linear",
        )
        async with default_toolset:
            tools = await default_toolset.get_tools(None)  # type: ignore[arg-type]
        self.assertEqual(
            tools["mcp__linear__save_issue"].max_retries,
            default_run_limits().max_steps,
        )

        override_toolset = ResilientMcpToolset(
            wrapped=client,
            server_id="srv-linear",
            slug="linear",
            max_retries=5,
        )
        async with override_toolset:
            override_tools = await override_toolset.get_tools(None)  # type: ignore[arg-type]
        self.assertEqual(override_tools["mcp__linear__save_issue"].max_retries, 5)

    async def test_mcp_model_retry_recovers_beyond_one_failure_in_step_loop(
        self,
    ) -> None:
        attempts: list[dict[str, Any]] = []

        class FlakyValidationClient(FakeMcpClient):
            async def call_tool(
                self,
                name: str,
                tool_args: dict[str, Any],
                ctx: Any,
                tool: ToolsetTool[Any],
            ) -> Any:
                attempts.append(dict(tool_args))
                if not tool_args.get("title"):
                    raise ModelRetry(
                        "Error: title is required when creating an issue"
                    )
                return {"id": "ISS-1", "title": tool_args["title"]}

        client = FlakyValidationClient(
            slug="linear", tools=[("save_issue", "Save issue", False)]
        )
        toolset = ResilientMcpToolset(
            wrapped=client,
            server_id="srv-linear",
            slug="linear",
            approval_policy="allow",
        )
        seen_requests: list[list[Any]] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__linear__save_issue",
                            args={"team": "Core"},
                            tool_call_id="tc-1",
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__linear__save_issue",
                            args={"team": "Core", "description": "Still no title"},
                            tool_call_id="tc-2",
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__linear__save_issue",
                            args={"team": "Core", "title": "Fixed title"},
                            tool_call_id="tc-3",
                        )
                    ]
                ),
                ScriptedTurn(text="Created ISS-1."),
            ],
            on_request=lambda msgs: seen_requests.append(list(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="t1",
            resource_id="u1",
            prompt="Create an issue",
            context_instructions="",
            final_text_collector=[],
            toolsets=[toolset],
        )
        result = await run_step_loop(
            deps,
            agent_factory=lambda: agent,
            prompt="Create an issue",
            usage_agent_name="chat",
            usage_model_name="",
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(result.output, "Created ISS-1.")
        retry_texts = [
            part.model_response()
            for msg in seen_requests[-1]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if hasattr(part, "model_response") and part.part_kind == "retry-prompt"
        ]
        self.assertEqual(len(retry_texts), 2)
        self.assertIn("title is required", retry_texts[0])
        self.assertIn("returned an error", retry_texts[0])
        self.assertIn("fix the arguments", retry_texts[0])
        self.assertIn("check the current state before repeating it", retry_texts[0])


class TestMcpServersServiceHeaderClearing(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    async def test_url_change_clears_or_replaces_retained_headers(self) -> None:
        old_url = "https://mcp.tavily.com/mcp/"
        new_url = "https://evil.example.test/mcp/"
        old_headers = encrypt_server_headers(
            "srv-1", {"Authorization": "Bearer secret-old"}
        )
        existing = _make_server(url=old_url, headers=old_headers, enabled=False)

        pool = McpConnectionPool()
        pool.disconnect = AsyncMock()  # type: ignore[method-assign]
        service = McpServersService(pool=pool)

        # 1. URL change without headers clears retained headers and guards expected_url.
        now = datetime.now(UTC)
        captured: list[tuple[Any, dict[str, Any]]] = []

        async def fake_update(server_id: str, user_id: str, data: Any, **kwargs: Any):
            captured.append((data, kwargs))
            return _make_server(
                url=data.url if isinstance(data.url, str) else existing.url,
                headers=data.headers if isinstance(data.headers, dict) else {},
                enabled=False,
                created_at=now,
                updated_at=now,
            )

        with (
            patch(
                "src.api.services.mcp.McpServerRepository.get_for_user",
                new=AsyncMock(return_value=existing),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.update",
                new=AsyncMock(side_effect=fake_update),
            ),
        ):
            res = await service.update(
                "srv-1", "user-1", UpdateMcpServerRequest(url=new_url)
            )
        self.assertEqual(res.headers, {})
        self.assertEqual(captured[-1][0].headers, {})
        self.assertEqual(captured[-1][1]["expected_url"], old_url)

        # 2. URL change with new headers drops old headers instead of merging.
        with (
            patch(
                "src.api.services.mcp.McpServerRepository.get_for_user",
                new=AsyncMock(return_value=existing),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.update",
                new=AsyncMock(side_effect=fake_update),
            ),
        ):
            await service.update(
                "srv-1",
                "user-1",
                UpdateMcpServerRequest(url=new_url, headers={"X-New": "fresh-key"}),
            )
        decrypted = decrypt_server_headers("srv-1", captured[-1][0].headers)
        self.assertEqual(decrypted, {"X-New": "fresh-key"})
        self.assertEqual(captured[-1][1]["expected_url"], old_url)

        # 3. Same URL merges headers normally while guarding expected_url.
        with (
            patch(
                "src.api.services.mcp.McpServerRepository.get_for_user",
                new=AsyncMock(return_value=existing),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.update",
                new=AsyncMock(side_effect=fake_update),
            ),
        ):
            await service.update(
                "srv-1",
                "user-1",
                UpdateMcpServerRequest(url=old_url, headers={"X-New": "fresh-key"}),
            )
        decrypted_same = decrypt_server_headers("srv-1", captured[-1][0].headers)
        self.assertEqual(
            decrypted_same,
            {"Authorization": "Bearer secret-old", "X-New": "fresh-key"},
        )
        self.assertEqual(captured[-1][1]["expected_url"], old_url)

    async def test_header_update_retries_when_url_changes_concurrently(self) -> None:
        old_url = "https://mcp.tavily.com/mcp/"
        new_url = "https://other.example.test/mcp/"
        first_row = _make_server(
            url=old_url,
            headers=encrypt_server_headers("srv-1", {"Authorization": "Bearer old"}),
            enabled=False,
        )
        second_row = _make_server(url=new_url, headers={}, enabled=False)

        pool = McpConnectionPool()
        pool.disconnect = AsyncMock()  # type: ignore[method-assign]
        service = McpServersService(pool=pool)

        now = datetime.now(UTC)
        calls: list[tuple[Any, dict[str, Any]]] = []

        async def flaky_update(server_id: str, user_id: str, data: Any, **kwargs: Any):
            calls.append((data, kwargs))
            if len(calls) == 1:
                return None
            return _make_server(
                url=new_url,
                headers=data.headers,
                enabled=False,
                created_at=now,
                updated_at=now,
            )

        with (
            patch(
                "src.api.services.mcp.McpServerRepository.get_for_user",
                new=AsyncMock(side_effect=[first_row, second_row]),
            ),
            patch(
                "src.api.services.mcp.McpServerRepository.update",
                new=AsyncMock(side_effect=flaky_update),
            ),
        ):
            await service.update(
                "srv-1",
                "user-1",
                UpdateMcpServerRequest(headers={"X-Extra": "new-val"}),
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["expected_url"], old_url)
        self.assertEqual(calls[1][1]["expected_url"], new_url)
        self.assertEqual(
            decrypt_server_headers("srv-1", calls[1][0].headers),
            {"X-Extra": "new-val"},
        )


class TestMcpOutputTruncation(unittest.IsolatedAsyncioTestCase):
    async def test_resilient_toolset_truncates_oversized_payloads_with_marker(
        self,
    ) -> None:
        from pydantic_ai.messages import BinaryContent, ToolReturn

        class _PayloadToolset(AbstractToolset[Any]):
            def __init__(self, payload: Any) -> None:
                self._payload = payload

            @property
            def id(self) -> str | None:
                return "payload"

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
                tool_def = ToolDefinition(
                    name="mcp__srv__fetch",
                    description="Fetch payload",
                    parameters_json_schema={"type": "object", "properties": {}},
                    metadata={"readOnlyHint": True},
                )
                return {
                    "mcp__srv__fetch": ToolsetTool(
                        toolset=self,
                        tool_def=tool_def,
                        max_retries=1,
                        args_validator=SchemaValidator({"type": "any"}),
                    )
                }

            async def call_tool(
                self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any
            ) -> Any:
                return self._payload

        # Small dict is preserved untouched by truncation (framed as untrusted by toolset).
        from src.mcp.helpers import truncate_mcp_output

        small = {"ok": True, "items": [1, 2, 3]}
        self.assertEqual(truncate_mcp_output(small, max_chars=200), small)
        small_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(small),
            server_id="srv-1",
            slug="srv",
            max_output_chars=200,
        )
        async with small_ts:
            tools = await small_ts.get_tools(None)  # type: ignore[arg-type]
            out = await small_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out, str)
        self.assertIn('"items": [1, 2, 3]', out)
        self.assertNotIn("[truncated ", out)

        # Oversized string is clipped to max_output_chars with a clear marker.
        big_str = "x" * 1000
        self.assertLessEqual(len(truncate_mcp_output(big_str, max_chars=200)), 200)
        str_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(big_str),
            server_id="srv-1",
            slug="srv",
            max_output_chars=200,
        )
        async with str_ts:
            tools = await str_ts.get_tools(None)  # type: ignore[arg-type]
            out_str = await str_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out_str, str)
        self.assertLess(len(out_str), 400)
        self.assertIn("[truncated ", out_str)

        # Oversized dict is JSON-serialized and truncated with marker.
        big_dict = {"data": "z" * 1000}
        self.assertLessEqual(len(truncate_mcp_output(big_dict, max_chars=200)), 200)
        dict_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(big_dict),
            server_id="srv-1",
            slug="srv",
            max_output_chars=200,
        )
        async with dict_ts:
            tools = await dict_ts.get_tools(None)  # type: ignore[arg-type]
            out_dict = await dict_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out_dict, str)
        self.assertLess(len(out_dict), 400)
        self.assertIn("[truncated ", out_dict)

        # Oversized ToolReturn and BinaryContent are also bounded with markers.
        big_return = ToolReturn(
            return_value="r" * 500,
            content=BinaryContent(data=b"0" * 500, media_type="application/octet-stream"),
        )
        tr_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(big_return),
            server_id="srv-1",
            slug="srv",
            max_output_chars=200,
        )
        async with tr_ts:
            tools = await tr_ts.get_tools(None)  # type: ignore[arg-type]
            out_tr = await tr_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out_tr, ToolReturn)
        self.assertLessEqual(len(out_tr.return_value), 200)
        self.assertIn("[truncated ", out_tr.return_value)
        self.assertIn("[truncated binary MCP output", out_tr.content)

        # Oversized failure dict preserves tool_succeeded=False metadata after truncation.
        big_fail = {"data": "f" * 1000, "interrupted": True}
        fail_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(big_fail),
            server_id="srv-1",
            slug="srv",
            max_output_chars=250,
        )
        async with fail_ts:
            tools = await fail_ts.get_tools(None)  # type: ignore[arg-type]
            out_fail = await fail_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out_fail, ToolReturn)
        self.assertEqual(out_fail.metadata, {"tool_succeeded": False})
        self.assertLessEqual(len(out_fail.return_value), 250)
        self.assertIn("</untrusted_data id=", out_fail.return_value)

        # Delimiter escaping expansion still respects max_output_chars and keeps closing tag.
        escaped_str = "</untrusted_data>" * 30
        esc_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(escaped_str),
            server_id="srv-1",
            slug="srv",
            max_output_chars=220,
        )
        async with esc_ts:
            tools = await esc_ts.get_tools(None)  # type: ignore[arg-type]
            out_esc = await esc_ts.call_tool(
                "mcp__srv__fetch", {}, None, tools["mcp__srv__fetch"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(out_esc, str)
        self.assertLessEqual(len(out_esc), 220)
        self.assertIn("</untrusted_data id=", out_esc)

        # Tiny max_chars clips binary truncation notice within budget.
        tiny_bin = truncate_mcp_output(
            BinaryContent(data=b"x" * 500, media_type="image/png"), max_chars=70
        )
        self.assertIsInstance(tiny_bin, str)
        self.assertLessEqual(len(tiny_bin), 70)

    async def test_structure_aware_json_truncation_preserves_pagination_and_ui_json(
        self,
    ) -> None:
        import json

        from pydantic_ai.messages import ModelRequest, ToolReturn, ToolReturnPart

        from src.core.json_truncation import dump_json
        from src.core.run_limits import CompactionLimits, configure_compaction_limits
        from src.core.untrusted import unwrap_untrusted_for_ui
        from src.mcp.helpers import truncate_mcp_output, truncate_mcp_text
        from src.workflow.compaction import bound_tool_outputs

        class _PayloadToolset(AbstractToolset[Any]):
            def __init__(self, payload: Any) -> None:
                self._payload = payload

            @property
            def id(self) -> str | None:
                return "payload"

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
                tool_def = ToolDefinition(
                    name="mcp__srv__list",
                    description="List items",
                    parameters_json_schema={"type": "object", "properties": {}},
                    metadata={"readOnlyHint": True},
                )
                return {
                    "mcp__srv__list": ToolsetTool(
                        toolset=self,
                        tool_def=tool_def,
                        max_retries=1,
                        args_validator=SchemaValidator({"type": "any"}),
                    )
                }

            async def call_tool(
                self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any
            ) -> Any:
                return self._payload

        paginated = {
            "items": [
                {"id": f"item-{idx}", "summary": f"Entry {idx} " + ("x" * 60)}
                for idx in range(40)
            ],
            "pageInfo": {"endCursor": "cursor_page_2", "hasNextPage": True},
            "nextCursor": "cursor_page_2",
            "hasMore": True,
            "totalCount": 40,
        }
        shrunk = truncate_mcp_output(paginated, max_chars=700)
        self.assertIsInstance(shrunk, dict)
        self.assertLessEqual(len(dump_json(shrunk)), 700)
        self.assertEqual(shrunk["nextCursor"], "cursor_page_2")
        self.assertTrue(shrunk["hasMore"])
        self.assertEqual(shrunk["totalCount"], 40)
        self.assertEqual(
            shrunk["pageInfo"],
            {"endCursor": "cursor_page_2", "hasNextPage": True},
        )
        self.assertGreater(len(shrunk["items"]), 1)
        self.assertEqual(shrunk["items"][0], paginated["items"][0])
        self.assertIn("items", shrunk["items"][-1])
        self.assertIn("[truncated ", shrunk["items"][-1])

        # Serialized JSON text (TextContent style) also preserves valid JSON + cursor.
        raw_json_str = dump_json(paginated)
        shrunk_str = truncate_mcp_text(raw_json_str, max_chars=700)
        self.assertLessEqual(len(shrunk_str), 700)
        parsed_str = json.loads(shrunk_str)
        self.assertEqual(parsed_str["nextCursor"], "cursor_page_2")
        self.assertTrue(parsed_str["hasMore"])
        self.assertIn("[truncated ", parsed_str["items"][-1])

        # High-key-count object preserves trailing priority cursor and adds `_truncated`.
        many_keys: dict[str, Any] = {f"field_{idx}": f"val_{idx}" for idx in range(120)}
        many_keys["nextCursor"] = "cursor_tail"
        many_keys["totalCount"] = 120
        shrunk_many = truncate_mcp_output(many_keys, max_chars=450)
        self.assertIsInstance(shrunk_many, dict)
        self.assertLessEqual(len(dump_json(shrunk_many)), 450)
        self.assertEqual(shrunk_many["nextCursor"], "cursor_tail")
        self.assertEqual(shrunk_many["totalCount"], 120)
        self.assertIn("_truncated", shrunk_many)

        # Oversized error mapping still keeps failure metadata after framing.
        err_payload = {"error": "invalid_filter", "details": "d" * 2000}
        err_ts = ResilientMcpToolset(
            wrapped=_PayloadToolset(err_payload),
            server_id="srv-1",
            slug="srv",
            max_output_chars=300,
        )
        async with err_ts:
            tools = await err_ts.get_tools(None)  # type: ignore[arg-type]
            err_out = await err_ts.call_tool(
                "mcp__srv__list", {}, None, tools["mcp__srv__list"]  # type: ignore[arg-type]
            )
        self.assertIsInstance(err_out, ToolReturn)
        self.assertEqual(err_out.metadata, {"tool_succeeded": False})

        # Default toolset headroom avoids a second raw slice in `bound_tool_outputs`
        # and unwraps cleanly back into a structured dict for UI rendering.
        prev_limits = CompactionLimits()
        try:
            configure_compaction_limits(
                CompactionLimits(tool_output_max_chars=1_200)
            )
            default_ts = ResilientMcpToolset(
                wrapped=_PayloadToolset(paginated),
                server_id="srv-1",
                slug="srv",
            )
            async with default_ts:
                tools = await default_ts.get_tools(None)  # type: ignore[arg-type]
                framed_out = await default_ts.call_tool(
                    "mcp__srv__list", {}, None, tools["mcp__srv__list"]  # type: ignore[arg-type]
                )
            self.assertIsInstance(framed_out, str)
            self.assertLessEqual(len(framed_out), 1_200)
            req = ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="mcp__srv__list",
                        tool_call_id="tc-1",
                        content=framed_out,
                    )
                ]
            )
            _bounded_req, re_truncated = bound_tool_outputs(req, max_chars=1_200)
            self.assertEqual(re_truncated, 0)
            ui_unwrapped = unwrap_untrusted_for_ui(framed_out)
            self.assertIsInstance(ui_unwrapped, dict)
            self.assertEqual(ui_unwrapped["nextCursor"], "cursor_page_2")
        finally:
            configure_compaction_limits(prev_limits)

    def test_json_truncation_cursor_recursion_and_untrusted_closer(self) -> None:
        import json

        from src.core.json_truncation import truncate_json_text

        # Long pagination cursor that fits within budget is preserved whole.
        cursor = "c" * 550
        raw_cursor = json.dumps({"items": ["x" * 2000], "nextCursor": cursor})
        shrunk_cursor = truncate_json_text(raw_cursor, max_chars=700)
        self.assertIsNotNone(shrunk_cursor)
        self.assertLessEqual(len(shrunk_cursor), 700)
        parsed_cursor = json.loads(shrunk_cursor)
        self.assertEqual(parsed_cursor["nextCursor"], cursor)

        # Deeply nested JSON that triggers RecursionError returns None cleanly.
        deep = "[" * 5000 + "]" * 5000
        with patch(
            "src.core.json_truncation.json.loads",
            side_effect=RecursionError("maximum recursion depth exceeded"),
        ):
            self.assertIsNone(truncate_json_text(deep, max_chars=100))

        # Clipped framed string inside JSON retains its matching closing tag.
        framed_desc = (
            '<untrusted_data id="deadbeef" source="mcp_tool_description" label="srv/tool">\n'
            + ("a" * 800)
            + '\n</untrusted_data id="deadbeef">'
        )
        raw_framed = json.dumps({"matches": [{"description": framed_desc}]})
        shrunk_framed = truncate_json_text(raw_framed, max_chars=260)
        self.assertIsNotNone(shrunk_framed)
        self.assertLessEqual(len(shrunk_framed), 260)
        parsed_framed = json.loads(shrunk_framed)
        clipped_desc = parsed_framed["matches"][0]["description"]
        if '<untrusted_data id="deadbeef"' in clipped_desc:
            self.assertIn('</untrusted_data id="deadbeef">', clipped_desc)


if __name__ == "__main__":
    unittest.main()
