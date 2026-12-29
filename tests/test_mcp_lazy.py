"""Unit tests for lazy KV-cache-safe MCP tool search, proxy execution,
and McpConnectionPool TTL schema caching."""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import AsyncMock, patch

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.secrets import configure_secrets
from src.core.ui_messages import turn_tool_calls
from src.db.models import McpServer, McpToolConfig
from src.deps import RunDeps
from src.domain.chat_run.models import STOP_END_TURN
from src.domain.mcp_server.models import (
    MCP_STATUS_CONNECTED,
    MCP_TRANSPORT_STREAMABLE_HTTP,
)
from src.mcp.discovery import (
    MCP_EAGER_TOOL_THRESHOLD,
    LazyMcpRegistry,
    unwrap_mcp_call,
)
from src.mcp.helpers import encrypt_server_headers, tool_prefix_for_slug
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
_ANY_VALIDATOR = SchemaValidator({"type": "any"})


def _make_server(
    *,
    server_id: str,
    name: str,
    slug: str,
    url: str = "https://mcp.example.com/mcp",
    headers: dict[str, str] | None = None,
    disabled_tools: list[str] | None = None,
) -> McpServer:
    srv = McpServer(
        id=server_id,
        user_id="user-1",
        name=name,
        slug=slug,
        transport=MCP_TRANSPORT_STREAMABLE_HTTP,
        url=url,
        headers=headers or {},
        enabled=True,
        auth_type="headers",
        auth_state="none",
        oauth_tokens=None,
        last_error=None,
    )
    srv.tools = [
        McpToolConfig(
            id=f"cfg-{server_id}-{t}",
            server_id=server_id,
            tool_name=t,
            enabled=False,
        )
        for t in (disabled_tools or ())
    ]
    return srv


class SchemaFakeMcpClient(AbstractToolset[Any]):
    """In-memory fake MCP client supporting rich JSON schemas, call tracking,
    and `tool_for_tool_def` (matching `pydantic_ai.mcp.MCPServer`)."""

    def __init__(
        self,
        *,
        slug: str,
        tools: list[dict[str, Any]],
        fail_call_tool: Exception | None = None,
    ) -> None:
        self.slug = slug
        self.tools = tools
        self.fail_call_tool = fail_call_tool
        self.enters = 0
        self.exits = 0
        self.list_calls = 0
        self.called: list[tuple[str, dict[str, Any]]] = []
        self.is_running = False
        self.max_retries = 3
        self.include_return_schema = False

    @property
    def id(self) -> str | None:
        return f"fake-{self.slug}"

    async def __aenter__(self) -> Self:
        self.enters += 1
        self.is_running = True
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self.exits += 1
        if self.exits >= self.enters:
            self.is_running = False
        return None

    async def list_tools(self) -> list[Any]:
        self.list_calls += 1
        return [
            SimpleNamespace(
                name=t["name"],
                description=t.get("description", ""),
                inputSchema=t.get(
                    "inputSchema",
                    {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                ),
                annotations=SimpleNamespace(
                    readOnlyHint=bool(t.get("readOnlyHint", False))
                ),
                meta=None,
                outputSchema=None,
            )
            for t in self.tools
        ]

    def tool_for_tool_def(self, tool_def: ToolDefinition) -> ToolsetTool[Any]:
        return ToolsetTool(
            toolset=self,
            tool_def=tool_def,
            max_retries=self.max_retries,
            args_validator=_ANY_VALIDATOR,
        )

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[Any]]:
        prefix = tool_prefix_for_slug(self.slug)
        result: dict[str, ToolsetTool[Any]] = {}
        for mcp_tool in await self.list_tools():
            full = f"{prefix}_{mcp_tool.name}"
            result[full] = self.tool_for_tool_def(
                ToolDefinition(
                    name=full,
                    description=mcp_tool.description,
                    parameters_json_schema=mcp_tool.inputSchema,
                    metadata={
                        "annotations": {
                            "readOnlyHint": mcp_tool.annotations.readOnlyHint
                        }
                    },
                )
            )
        return result

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: Any,
        tool: ToolsetTool[Any],
    ) -> Any:
        if self.fail_call_tool is not None:
            raise self.fail_call_tool
        self.called.append((name, dict(tool_args)))
        return {"ok": True, "tool": name, "args": dict(tool_args)}


class CapturingScriptedModel(ScriptedModel):
    """Records exact `ModelRequestParameters` and instructions per step."""

    def __init__(self, turns: list[ScriptedTurn]) -> None:
        self.captured_params: list[ModelRequestParameters] = []
        self.captured_instructions: list[str] = []
        super().__init__(turns, on_instructions=self.captured_instructions.append)

    async def request(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: ModelRequestParameters,
    ) -> Any:
        self.captured_params.append(model_request_parameters)
        return await super().request(messages, model_settings, model_request_parameters)


class TestMcpLazyDiscoveryAndCaching(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        configure_secrets(TEST_SECRET_KEY)

    async def test_pool_caches_tool_schemas_within_ttl_and_avoids_hot_path_list_tools(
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
        server = _make_server(server_id="srv-1", name="Parallel", slug="parallel")

        sync_mock = AsyncMock(return_value=[])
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

            # Second run within 15 min TTL hits cache: 0 list_tools() & 0 DB sync calls.
            now[0] += 300.0
            ctx2 = await pool.load_run_toolsets("user-1")
            self.assertEqual(ctx2.mode, "eager")
            self.assertEqual(clients[0].list_calls, 1)
            self.assertEqual(sync_mock.await_count, 1)

            # Past TTL: refreshes list_tools() and syncs DB.
            now[0] += 700.0
            await pool.load_run_toolsets("user-1")
            self.assertEqual(clients[0].list_calls, 2)
            self.assertEqual(sync_mock.await_count, 2)

            # Explicit test_server invalidates/reconnects.
            snap = await pool.test_server(server)
            self.assertEqual(snap.status, MCP_STATUS_CONNECTED)
            self.assertEqual(len(clients), 2)
            self.assertEqual(clients[1].list_calls, 1)

        await pool.close_all()

    async def test_auto_threshold_switches_between_eager_and_lazy_at_25_tools(
        self,
    ) -> None:
        # Build 4 servers with 220 total tools (>25 threshold), including Parallel (3 tools).
        server_specs = [
            ("srv-linear", "Linear", "linear", 90),
            ("srv-grafana", "Grafana", "grafana", 70),
            ("srv-notion", "Notion", "notion", 57),
            ("srv-parallel", "Parallel", "parallel", 3),
        ]
        servers = [
            _make_server(server_id=sid, name=name, slug=slug)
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
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=servers),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
        ):
            # 220 tools (>25) -> lazy mode with compact directory.
            global_ctx = await pool.load_run_toolsets("user-1")
            self.assertEqual(global_ctx.mode, "lazy")
            self.assertEqual(global_ctx.toolsets, [])
            self.assertIsNotNone(global_ctx.lazy_registry)
            assert global_ctx.lazy_registry is not None
            self.assertEqual(len(global_ctx.lazy_registry.tools), 220)
            self.assertEqual(len(global_ctx.tool_metadata), 220)

            directory = global_ctx.lazy_registry.directory_prompt()
            self.assertIn("<available_mcp_servers>", directory)
            self.assertIn('slug="linear"', directory)
            self.assertIn('slug="parallel"', directory)
            # Compact directory stays well below 2,500 tokens even for 220 tools.
            self.assertLess(len(directory) // 4, 2500)

            # In-memory search over 220 tools is fast (<50ms) and finds exact tool.
            t0 = time.perf_counter()
            matches = global_ctx.lazy_registry.search("create issue", server="linear")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 50.0)
            self.assertTrue(matches)
            self.assertEqual(matches[0]["server"], "linear")
            self.assertEqual(matches[0]["tool"], "create_issue")
            self.assertIn("inputSchema", matches[0])

        # Small setup (<=25 tools): stays eager with zero extra search step.
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[servers[-1]]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
        ):
            small_ctx = await pool.load_run_toolsets("user-1")
            self.assertEqual(small_ctx.mode, "eager")
            self.assertIsNone(small_ctx.lazy_registry)
            self.assertEqual(len(small_ctx.toolsets), 1)
            self.assertEqual(len(small_ctx.tool_metadata), 3)

        await pool.close_all()

    async def test_kv_cache_prefix_is_byte_identical_across_search_and_call_steps(
        self,
    ) -> None:
        # 30 tools (>25) -> lazy mode.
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
        server = _make_server(server_id="srv-lin", name="Linear", slug="linear")
        pool = McpConnectionPool(client_factory=lambda _s, _h: client)

        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=[]),
            ),
        ):
            mcp_ctx = await pool.load_run_toolsets("user-1")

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

        import asyncio

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        tool_calls_collector: dict[str, dict[str, Any]] = {}
        deps = WorkflowDeps(
            event_queue=queue,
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

        # Top-level tools AND instructions are 100% byte-identical across all 3 steps!
        self.assertEqual(
            model.captured_params[0].function_tools,
            model.captured_params[1].function_tools,
        )
        self.assertEqual(
            model.captured_params[1].function_tools,
            model.captured_params[2].function_tools,
        )
        self.assertEqual(
            model.captured_instructions[0], model.captured_instructions[1]
        )
        self.assertEqual(
            model.captured_instructions[1], model.captured_instructions[2]
        )
        self.assertEqual(
            [td.name for td in model.captured_params[0].function_tools],
            ["mcp_search_tools", "mcp_call_tool"],
        )

        # Remote MCP client received the real namespaced tool call.
        self.assertEqual(
            client.called,
            [("mcp__linear__CreateIssue", {"title": "Fix KV cache"})],
        )

        # Both live SSE collector and stored turn_tool_calls unwrap mcp_call_tool
        # to native `mcp__linear__CreateIssue` with unwrapped inner arguments.
        unwrapped_live = [
            entry
            for entry in tool_calls_collector.values()
            if entry["toolName"] == "mcp__linear__CreateIssue"
        ]
        self.assertEqual(len(unwrapped_live), 1)
        self.assertEqual(unwrapped_live[0]["input"], {"title": "Fix KV cache"})

        dumped = [dump_model_message(m) for m in result.messages]
        stored_calls = turn_tool_calls(dumped)
        unwrapped_stored = [
            entry
            for entry in stored_calls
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
        server = _make_server(
            server_id="srv-sec",
            name="Linear",
            slug="linear",
            headers=encrypted_headers,
            disabled_tools=["DeleteIssue"],
        )
        pool = McpConnectionPool(
            client_factory=lambda _s, _h: client,
            eager_tool_threshold=1,
        )
        with (
            patch(
                "src.mcp.pool.McpServerRepository.list_enabled_for_user",
                new=AsyncMock(return_value=[server]),
            ),
            patch(
                "src.mcp.pool.McpServerRepository.sync_discovered_tools",
                new=AsyncMock(return_value=server.tools),
            ),
        ):
            mcp_ctx = await pool.load_run_toolsets("user-1")

        assert mcp_ctx.lazy_registry is not None
        registry: LazyMcpRegistry = mcp_ctx.lazy_registry
        fake_ctx = SimpleNamespace(
            deps=RunDeps(thread_id="c1", resource_id="user-1", mcp_registry=registry)
        )

        # 1. Disabled tool is blocked with ModelRetry.
        with self.assertRaises(ModelRetry) as disabled_exc:
            await mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="linear",
                tool="DeleteIssue",
                arguments={},
            )
        self.assertIn("disabled", str(disabled_exc.exception).lower())

        # 2. Invalid arguments caught locally by JSON Schema validation before remote call.
        with self.assertRaises(ModelRetry) as invalid_exc:
            await mcp_call_tool(
                fake_ctx,  # type: ignore[arg-type]
                server="linear",
                tool="CreateIssue",
                arguments={},
            )
        self.assertIn("title", str(invalid_exc.exception))
        self.assertEqual(client.called, [])

        # 3. Remote failure scrubs secrets via ResilientMcpToolset.
        err_result = await mcp_call_tool(
            fake_ctx,  # type: ignore[arg-type]
            server="linear",
            tool="CreateIssue",
            arguments={"title": "Hello"},
        )
        self.assertTrue(err_result["error"])
        self.assertNotIn(secret, err_result["message"])
        self.assertIn("[REDACTED]", err_result["message"])

        # 4. Read-only view hides mutating tools for research subagents.
        ro_registry = registry.read_only_view()
        self.assertEqual([t.name for t in ro_registry.tools], ["ListIssues"])

        # 5. Cut-off non-read-only mcp_call_tool pauses with permission on /resume;
        #    cut-off read-only mcp_call_tool produces synthetic interrupted return.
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
        self.assertEqual(
            plan.mcp_ask_requests[0].payload["args"], {"title": "Cut-off write"}
        )
        assert plan.interrupted_request is not None
        self.assertEqual(len(plan.interrupted_request.parts), 1)
        self.assertEqual(plan.interrupted_request.parts[0].tool_call_id, "tc-read")

        # 6. unwrap_mcp_call handles already-namespaced tool argument gracefully.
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


if __name__ == "__main__":
    unittest.main()
