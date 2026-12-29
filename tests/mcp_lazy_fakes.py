"""Shared test doubles for lazy MCP discovery and connection-pool caching tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Self

from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.db.models import McpServer, McpToolConfig
from src.domain.mcp_server.models import MCP_TRANSPORT_STREAMABLE_HTTP
from src.mcp.helpers import tool_prefix_for_slug

_ANY_VALIDATOR = SchemaValidator({"type": "any"})


def make_mcp_server(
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
        call_delay: float = 0.0,
    ) -> None:
        self.slug = slug
        self.tools = tools
        self.fail_call_tool = fail_call_tool
        self.call_delay = call_delay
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
        if self.call_delay > 0:
            await asyncio.sleep(self.call_delay)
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


async def load_pool_for_servers(
    pool: Any,
    servers: list[McpServer],
    *,
    sync_return: list[Any] | None = None,
) -> Any:
    """Run `pool.load_run_toolsets` with mocked DB server list & tool sync."""
    from unittest.mock import AsyncMock, patch

    with (
        patch(
            "src.mcp.pool.McpServerRepository.list_enabled_for_user",
            new=AsyncMock(return_value=servers),
        ),
        patch(
            "src.mcp.pool.McpServerRepository.sync_discovered_tools",
            new=AsyncMock(return_value=sync_return if sync_return is not None else []),
        ),
    ):
        return await pool.load_run_toolsets("user-1")
