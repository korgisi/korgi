"""Unit tests for lazy KV-cache-safe MCP tool search, proxy execution,
and McpConnectionPool TTL schema caching."""

from __future__ import annotations

import asyncio
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from mcp_lazy_fakes import (
    CapturingScriptedModel,
    SchemaFakeMcpClient,
    load_pool_for_servers,
    make_mcp_server,
)
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart

from evals.harness.scripted import ScriptedTurn
from src.core.secrets import configure_secrets
from src.core.ui_messages import turn_tool_calls
from src.db.models import McpServer
from src.deps import RunDeps
from src.domain.chat_run.models import STOP_END_TURN
from src.domain.mcp_server.models import MCP_STATUS_CONNECTED
from src.mcp.discovery import (
    MCP_EAGER_TOOL_THRESHOLD,
    LazyMcpRegistry,
    LazyMcpServerSummary,
    LazyMcpToolEntry,
    unwrap_mcp_call,
)
from src.mcp.helpers import encrypt_server_headers
from src.mcp.pool import McpConnectionPool
from src.tools.mcp import mcp_call_tool, mcp_search_tools
from src.workflow.agents import (
    _context_instructions,
    _mcp_directory_instructions,
    hide_incognito_tools,
)
from src.workflow.history import dump_model_message
from src.workflow.loop import run_step_loop
from src.workflow.resume import plan_resume
from src.workflow.state import WorkflowDeps
from src.workflow.tool_errors import ToolErrorRepair

TEST_SECRET_KEY = "l" * 32 + "-lazy-mcp-unit-test-secret-key"


class TestMcpLazyDiscoveryAndCaching(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    async def test_pool_caches_tool_schemas_within_ttl_and_retries_failed_db_sync(
        self,
    ) -> None:
        now = [1000.0]
        clients: list[SchemaFakeMcpClient] = []

        def factory(server: McpServer, _headers: Any) -> SchemaFakeMcpClient:
            c = SchemaFakeMcpClient(
                slug=server.slug,
                tools=[
                    {
                        "name": "web_search",
                        "description": "Search the web",
                        "readOnlyHint": True,
                    }
                ],
            )
            clients.append(c)
            return c

        pool = McpConnectionPool(
            client_factory=factory,
            tools_cache_ttl=900.0,
            clock=lambda: now[0],
        )
        server = make_mcp_server(server_id="srv-1", name="Parallel", slug="parallel")

        # First sync fails -> subsequent cache-hit run retries sync until it succeeds.
        sync_mock = AsyncMock(side_effect=[RuntimeError("db blip"), [], []])
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=sync_mock,
            ),
        ):
            ctx1 = await pool.load_run_toolsets("user-1")
            self.assertEqual(ctx1.mode, "eager")
            self.assertEqual(clients[0].list_calls, 1)
            self.assertEqual(sync_mock.await_count, 1)

            # Eager get_tools uses cached_raw_tools with zero remote list_tools() calls.
            async with ctx1.toolsets[0]:
                eager_tools = await ctx1.toolsets[0].get_tools(None)  # type: ignore[arg-type]
            self.assertIn("mcp__parallel__web_search", eager_tools)
            self.assertEqual(clients[0].list_calls, 1)

            # Cache hit retries failed DB sync without re-calling list_tools().
            now[0] += 100.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(clients[0].list_calls, 1)
            self.assertEqual(sync_mock.await_count, 2)

            # Next cache hit after sync succeeded skips both list_tools() and DB sync.
            now[0] += 200.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(clients[0].list_calls, 1)
            self.assertEqual(sync_mock.await_count, 2)

            # Past TTL: refreshes list_tools() and syncs DB.
            now[0] += 700.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(clients[0].list_calls, 2)
            self.assertEqual(sync_mock.await_count, 3)

            # Explicit test_server invalidates/reconnects.
            snap = await pool.test_server(server)
            self.assertEqual(snap.status, MCP_STATUS_CONNECTED)
            self.assertEqual(len(clients), 2)
            self.assertEqual(clients[1].list_calls, 1)

        await pool.close_all()

    async def test_auto_threshold_switches_between_eager_and_lazy_at_25_tools(
        self,
    ) -> None:
        server_specs = [
            ("srv-linear", "Linear", "linear", 90),
            ("srv-grafana", "Grafana", "grafana", 70),
            ("srv-notion", "Notion", "notion", 57),
            ("srv-parallel", "Parallel", "parallel", 3),
        ]
        servers = [
            make_mcp_server(server_id=sid, name=name, slug=slug)
            for sid, name, slug, _ in server_specs
        ]
        counts_by_slug = {slug: count for _, _, slug, count in server_specs}

        def factory(server: McpServer, _headers: Any) -> SchemaFakeMcpClient:
            count = counts_by_slug[server.slug]
            tools = [
                {
                    "name": f"tool_{i:03d}" if i > 0 else "create_issue",
                    "description": f"Perform {server.name} operation {i}",
                    "readOnlyHint": (i % 2 == 0),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Title"},
                            "teamId": {"type": "string", "description": "Team ID"},
                        },
                        "required": ["title"],
                    },
                }
                for i in range(count)
            ]
            return SchemaFakeMcpClient(slug=server.slug, tools=tools)

        pool = McpConnectionPool(client_factory=factory)
        global_ctx = await load_pool_for_servers(pool, servers)
        self.assertEqual(global_ctx.mode, "lazy")
        self.assertEqual(global_ctx.toolsets, [])
        assert global_ctx.lazy_registry is not None
        self.assertEqual(len(global_ctx.lazy_registry.tools), 220)
        self.assertEqual(len(global_ctx.tool_metadata), 220)

        directory = global_ctx.lazy_registry.directory_prompt()
        self.assertIn("<available_mcp_servers>", directory)
        self.assertLess(len(directory) // 4, 2500)

        t0 = time.perf_counter()
        matches = global_ctx.lazy_registry.search("create issue", server="linear")
        self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)
        self.assertEqual(matches[0]["server"], "linear")
        self.assertEqual(matches[0]["tool"], "create_issue")
        self.assertIn("inputSchema", matches[0])

        small_ctx = await load_pool_for_servers(pool, [servers[-1]])
        self.assertEqual(small_ctx.mode, "eager")
        self.assertIsNone(small_ctx.lazy_registry)
        self.assertEqual(len(small_ctx.toolsets), 1)
        self.assertEqual(len(small_ctx.tool_metadata), 3)

        await pool.close_all()

    async def test_kv_cache_prefix_is_byte_identical_across_search_and_call_steps(
        self,
    ) -> None:
        client = SchemaFakeMcpClient(
            slug="linear",
            tools=[
                {
                    "name": "CreateIssue" if i == 0 else f"op_{i}",
                    "description": "Create a Linear issue" if i == 0 else f"Op {i}",
                    "readOnlyHint": False,
                    "inputSchema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                }
                for i in range(MCP_EAGER_TOOL_THRESHOLD + 5)
            ],
        )
        server = make_mcp_server(server_id="srv-lin", name="Linear", slug="linear")
        server.approval_policy = "allow"
        pool = McpConnectionPool(client_factory=lambda _s, _h: client)
        mcp_ctx = await load_pool_for_servers(pool, [server])

        self.assertEqual(mcp_ctx.mode, "lazy")
        assert mcp_ctx.lazy_registry is not None

        model = CapturingScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp_search_tools",
                            args={"query": "CreateIssue", "server": "linear"},
                            tool_call_id="tc-search-1",
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp_call_tool",
                            args={
                                "server": "linear",
                                "tool": "CreateIssue",
                                "arguments": {"title": "Fix KV cache"},
                            },
                            tool_call_id="tc-call-1",
                        )
                    ]
                ),
                ScriptedTurn(text="Created the Linear issue."),
            ]
        )

        agent: Agent[RunDeps, str] = Agent(
            model,
            deps_type=RunDeps,
            tools=[mcp_search_tools, mcp_call_tool],
            prepare_tools=hide_incognito_tools,
            capabilities=[ToolErrorRepair()],
            instructions="Static base instructions.",
        )
        agent.instructions(_context_instructions)
        agent.instructions(_mcp_directory_instructions)

        tool_calls_collector: dict[str, dict[str, Any]] = {}
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="user-1",
            prompt="Create a Linear issue titled Fix KV cache",
            context_instructions="Today's date: 29 December 2026",
            final_text_collector=[],
            tool_calls_collector=tool_calls_collector,
            usage_collector=[],
            toolsets=list(mcp_ctx.toolsets),
            mcp_registry=mcp_ctx.lazy_registry,
            tool_metadata=mcp_ctx.tool_metadata,
        )

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(len(model.captured_params), 3)

        # Top-level tools AND instructions are 100% byte-identical across all 3 steps.
        self.assertEqual(
            model.captured_params[0].function_tools,
            model.captured_params[1].function_tools,
        )
        self.assertEqual(
            model.captured_params[1].function_tools,
            model.captured_params[2].function_tools,
        )
        self.assertEqual(model.captured_instructions[0], model.captured_instructions[1])
        self.assertEqual(model.captured_instructions[1], model.captured_instructions[2])
        self.assertEqual(
            [td.name for td in model.captured_params[0].function_tools],
            ["mcp_search_tools", "mcp_call_tool"],
        )

        self.assertEqual(
            client.called,
            [("mcp__linear__CreateIssue", {"title": "Fix KV cache"})],
        )

        # Live SSE collector and persisted turn_tool_calls unwrap to native names.
        unwrapped_live = [
            entry
            for entry in tool_calls_collector.values()
            if entry["toolName"] == "mcp__linear__CreateIssue"
        ]
        self.assertEqual(len(unwrapped_live), 1)
        self.assertEqual(unwrapped_live[0]["input"], {"title": "Fix KV cache"})

        dumped = [dump_model_message(m) for m in result.messages]
        unwrapped_stored = [
            entry
            for entry in turn_tool_calls(dumped)
            if entry["toolName"] == "mcp__linear__CreateIssue"
        ]
        self.assertEqual(len(unwrapped_stored), 1)
        self.assertEqual(unwrapped_stored[0]["input"], {"title": "Fix KV cache"})

        await pool.close_all()

    async def test_mcp_call_tool_validation_disabled_redaction_and_resume_parity(
        self,
    ) -> None:
        secret = "lin_api_supersecret_9999"
        encrypted_headers = encrypt_server_headers(
            "srv-sec", {"Authorization": f"Bearer {secret}"}
        )
        client = SchemaFakeMcpClient(
            slug="linear",
            tools=[
                {
                    "name": "CreateIssue",
                    "description": "Create issue",
                    "readOnlyHint": False,
                    "inputSchema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                },
                {
                    "name": "DeleteIssue",
                    "description": "Delete issue",
                    "readOnlyHint": False,
                },
                {
                    "name": "ListIssues",
                    "description": "List issues",
                    "readOnlyHint": True,
                },
            ],
            fail_call_tool=RuntimeError(f"upstream failed with {secret}"),
        )
        server = make_mcp_server(
            server_id="srv-sec",
            name="Linear Workspace",
            slug="linear",
            headers=encrypted_headers,
            disabled_tools=["DeleteIssue"],
        )
        server.approval_policy = "allow"
        pool = McpConnectionPool(
            client_factory=lambda _s, _h: client,
            eager_tool_threshold=1,
        )
        mcp_ctx = await load_pool_for_servers(pool, [server], sync_return=server.tools)

        assert mcp_ctx.lazy_registry is not None
        registry: LazyMcpRegistry = mcp_ctx.lazy_registry
        fake_ctx = SimpleNamespace(
            deps=RunDeps(thread_id="c1", resource_id="user-1", mcp_registry=registry)
        )

        # 1. Display-name alias is rejected on mcp_call_tool with canonical slug hint.
        with self.assertRaises(ModelRetry) as alias_exc:
            await mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="Linear Workspace",
                tool="ListIssues",
                arguments={},
            )
        self.assertIn("'linear'", str(alias_exc.exception))

        # 2. Disabled tool is blocked with ModelRetry.
        with self.assertRaises(ModelRetry) as disabled_exc:
            await mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="linear",
                tool="DeleteIssue",
                arguments={},
            )
        self.assertIn("disabled", str(disabled_exc.exception).lower())

        # 3. Invalid arguments caught locally by JSON Schema validation before remote call.
        with self.assertRaises(ModelRetry) as invalid_exc:
            await mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="linear",
                tool="CreateIssue",
                arguments={},
            )
        self.assertIn("title", str(invalid_exc.exception))
        self.assertEqual(client.called, [])

        # 4. Remote failure scrubs secrets via ResilientMcpToolset.
        err_result = await mcp_call_tool(
            fake_ctx,  # type: ignore[arg-type]
            server="linear",
            tool="CreateIssue",
            arguments={"title": "Hello"},
        )
        self.assertTrue(err_result["error"])
        self.assertNotIn(secret, err_result["message"])
        self.assertIn("[REDACTED]", err_result["message"])

        # 5. Cut-off non-read-only mcp_call_tool pauses with permission on /resume.
        plan = plan_resume(
            [
                ModelRequest(parts=[]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="mcp_call_tool",
                            args={
                                "server": "linear",
                                "tool": "CreateIssue",
                                "arguments": {"title": "Cut-off write"},
                            },
                            tool_call_id="tc-write",
                        ),
                        ToolCallPart(
                            tool_name="mcp_call_tool",
                            args={
                                "server": "linear",
                                "tool": "ListIssues",
                                "arguments": {"query": "open"},
                            },
                            tool_call_id="tc-read",
                        ),
                    ]
                ),
            ],
            tool_metadata=mcp_ctx.tool_metadata,
        )
        self.assertEqual(len(plan.mcp_ask_requests), 1)
        self.assertEqual(plan.mcp_ask_requests[0].kind, "permission")
        self.assertEqual(plan.mcp_ask_requests[0].tool_name, "mcp__linear__CreateIssue")
        assert plan.interrupted_request is not None
        self.assertEqual(plan.interrupted_request.parts[0].tool_call_id, "tc-read")

        self.assertEqual(
            unwrap_mcp_call(
                "mcp_call_tool",
                {
                    "server": "linear",
                    "tool": "mcp__linear__CreateIssue",
                    "arguments": {"title": "A"},
                },
            ),
            ("mcp__linear__CreateIssue", {"title": "A"}),
        )

        await pool.close_all()

    async def test_canonical_slug_protection_external_ref_and_parallel_proxy_calls(
        self,
    ) -> None:
        # Two servers with the same display name ("Linear") receive slugs linear & linear_2.
        reg = LazyMcpRegistry(
            servers=[
                LazyMcpServerSummary("s1", "linear", "Linear", ("op_a",)),
                LazyMcpServerSummary("s2", "linear_2", "Linear", ("op_b",)),
            ],
            tools=[
                LazyMcpToolEntry(
                    server_id="s1",
                    server_slug="linear",
                    server_name="Linear",
                    name="op_a",
                    namespaced_name="mcp__linear__op_a",
                    input_schema={
                        "$ref": "http://169.254.169.254/latest/meta-data/",
                    },
                ),
                LazyMcpToolEntry(
                    server_id="s2",
                    server_slug="linear_2",
                    server_name="Linear",
                    name="op_b",
                    namespaced_name="mcp__linear_2__op_b",
                ),
            ],
        )
        # Canonical slug "linear" must NOT be overwritten by linear_2's display name.
        resolved = reg.resolve("linear", "op_a")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.server_id, "s1")

        # External $ref does not trigger network retrieval and degrades cleanly.
        self.assertIsNone(reg.validate_arguments(resolved, {"any": "value"}))

        # Parallel proxy calls to one server balance wrapped __aenter__/__aexit__ cleanly.
        client = SchemaFakeMcpClient(
            slug="parallel",
            tools=[
                {"name": "search", "description": "Search", "readOnlyHint": True},
                {"name": "extract", "description": "Extract", "readOnlyHint": True},
            ],
            call_delay=0.02,
        )
        server = make_mcp_server(server_id="srv-p", name="Parallel", slug="parallel")
        pool = McpConnectionPool(
            client_factory=lambda _s, _h: client,
            eager_tool_threshold=1,
        )
        mcp_ctx = await load_pool_for_servers(pool, [server])

        assert mcp_ctx.lazy_registry is not None
        fake_ctx = SimpleNamespace(
            deps=RunDeps(
                thread_id="c1",
                resource_id="user-1",
                mcp_registry=mcp_ctx.lazy_registry,
            )
        )
        # Pool entered once (enters=1, exits=0). Parallel calls enter once (enters=2)
        # and exit once when the last concurrent call finishes (exits=1), leaving pool alive.
        res_a, res_b = await asyncio.gather(
            mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="parallel",
                tool="search",
                arguments={"query": "a"},
            ),
            mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="parallel",
                tool="extract",
                arguments={"query": "b"},
            ),
        )
        self.assertIsInstance(res_a, str)
        self.assertIsInstance(res_b, str)
        self.assertIn('source="mcp_tool" label="mcp__parallel__search">', res_a)
        self.assertIn('"ok": true', res_a)
        self.assertIn('source="mcp_tool" label="mcp__parallel__extract">', res_b)
        self.assertIn('"ok": true', res_b)
        self.assertEqual((client.enters, client.exits), (2, 1))
        self.assertTrue(client.is_running)

        await pool.close_all()
        self.assertEqual((client.enters, client.exits), (2, 2))
        self.assertFalse(client.is_running)


if __name__ == "__main__":
    unittest.main()
