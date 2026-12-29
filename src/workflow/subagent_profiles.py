"""Sub-agent profile definitions, restricted toolsets, and agent singletons."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, Self

from pydantic_ai import Agent, DeferredToolRequests, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset

from src.core.chat_model import default_chat_model, openrouter_model_settings
from src.deps import RunDeps
from src.tools.calculator import calculate
from src.tools.clock import get_current_datetime
from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.mcp import mcp_call_tool, mcp_search_tools
from src.tools.retrieve_attachment import retrieve_attachment
from src.tools.task import SubagentType, ask_parent
from src.workflow import prompts
from src.workflow.agents import (
    _current_datetime_with_timezone_prompt,
    _mcp_directory_instructions,
    hide_incognito_tools,
)
from src.workflow.tool_errors import ToolErrorRepair

McpAccessMode = Literal["all", "read_only", "none"]


@dataclass(frozen=True)
class SubagentSpec:
    """Configuration for one sub-agent profile."""

    name: SubagentType
    builtin_tools: tuple[Callable[..., Any], ...]
    mcp_mode: McpAccessMode
    instructions: str


SUBAGENT_SPECS: dict[SubagentType, SubagentSpec] = {
    "general": SubagentSpec(
        name="general",
        builtin_tools=(
            calculate,
            get_current_datetime,
            generic_http_fetch,
            retrieve_attachment,
            ask_parent,
            mcp_search_tools,
            mcp_call_tool,
        ),
        mcp_mode="all",
        instructions=prompts.SUBAGENT_GENERAL,
    ),
    "research": SubagentSpec(
        name="research",
        builtin_tools=(
            calculate,
            get_current_datetime,
            generic_http_fetch,
            retrieve_attachment,
            ask_parent,
            mcp_search_tools,
            mcp_call_tool,
        ),
        mcp_mode="read_only",
        instructions=prompts.SUBAGENT_RESEARCH,
    ),
    "analyst": SubagentSpec(
        name="analyst",
        builtin_tools=(
            calculate,
            get_current_datetime,
            retrieve_attachment,
            ask_parent,
        ),
        mcp_mode="none",
        instructions=prompts.SUBAGENT_ANALYST,
    ),
}


@dataclass(frozen=True)
class ChildRunReport:
    """Observable summary of one finished child run (for test/scenario observers)."""

    run_id: str
    parent_run_id: str | None
    agent_type: str | None
    description: str
    status: str
    stop_reason: str | None
    messages: tuple[ModelMessage, ...]
    usage: tuple[dict[str, Any], ...]
    questions: tuple[dict[str, Any], ...] = ()
    error: str | None = None
    trigger: str = "subagent"
    bot_id: str | None = None
    bot_name: str | None = None
    model_name: str | None = None
    answer: str | None = None


def _is_read_only_metadata(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict):
        return False
    if metadata.get("readOnlyHint") is True or metadata.get("read_only") is True:
        return True
    annotations = metadata.get("annotations")
    return isinstance(annotations, dict) and annotations.get("readOnlyHint") is True


@dataclass
class BorrowedToolset(WrapperToolset[Any]):
    """Non-owning view over a parent run's already-entered toolset.

    Avoids re-entering or prematurely closing the parent's live MCP session
    when the child's `agent.iter(...)` exits, and optionally restricts tools to
    those annotated as read-only (`readOnlyHint=True`).
    """

    read_only_only: bool = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools = await self.wrapped.get_tools(ctx)
        if not self.read_only_only:
            return tools
        return {
            name: tool
            for name, tool in tools.items()
            if _is_read_only_metadata(tool.tool_def.metadata)
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        if self.read_only_only and not _is_read_only_metadata(tool.tool_def.metadata):
            raise ModelRetry(f"Tool '{name}' is not available to read-only sub-agents.")
        return await self.wrapped.call_tool(name, tool_args, ctx, tool)

    async def get_instructions(self, ctx: RunContext[Any]) -> Any:
        return await self.wrapped.get_instructions(ctx)

    async def for_run(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self

    async def for_run_step(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return self


def filter_child_toolsets(
    parent_toolsets: Sequence[AbstractToolset[Any]],
    mcp_mode: McpAccessMode,
) -> list[AbstractToolset[Any]]:
    """Build non-owning child toolsets according to `mcp_mode`."""
    if mcp_mode == "none" or not parent_toolsets:
        return []
    read_only = mcp_mode == "read_only"
    return [
        BorrowedToolset(wrapped=toolset, read_only_only=read_only)
        for toolset in parent_toolsets
    ]


@cache
def subagent_for(
    agent_type: SubagentType,
) -> Agent[RunDeps, str | DeferredToolRequests]:
    """Lazily-instantiated singleton pydantic-ai Agent for each sub-agent type."""
    spec = SUBAGENT_SPECS[agent_type]
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        default_chat_model(),
        name=f"subagent:{agent_type}",
        retries=3,
        output_retries=3,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        tools=list(spec.builtin_tools),
        prepare_tools=hide_incognito_tools,
        defer_model_check=True,
        capabilities=[ToolErrorRepair()],
        instructions=spec.instructions,
        model_settings=openrouter_model_settings(
            parallel_tool_calls=True,
            cache_control=True,
        ),
    )
    agent.instructions(_current_datetime_with_timezone_prompt)
    agent.instructions(_mcp_directory_instructions)
    return agent
