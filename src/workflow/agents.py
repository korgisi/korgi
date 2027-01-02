"""
Per-stage pydantic_ai agents for the workflow.

The chat agent is a lazily-instantiated singleton; callers (workflow nodes,
usage records) read the model names from `src.core.chat_model` instead of
poking at `Agent.model` internals. There's exactly ONE instance per
process — the accessor is a `functools.cache` wrapper, not a factory; it takes
no parameters and always returns the same object.

Lazy on purpose: the xAI SDK builds its gRPC channel at `Agent()`
construction time, which requires an active asyncio event loop.
Instantiating at module-import time (before the ASGI lifespan starts)
fails with `RuntimeError: no current event loop`. Deferring until the
first node invocation dodges that while keeping a single shared
instance across every subsequent request.
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import cache

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.messages import BinaryImage
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_skills import SkillsCapability

from src.core.chat_model import (
    DEFAULT_RETRIEVAL_MODEL_ID,
    default_chat_model,
    openrouter_model_settings,
    small_model,
    to_openrouter_model,
)
from src.core.config import SKILLS_DIR
from src.core.openui import supports_openui
from src.deps import RunDeps
from src.mcp.discovery import MCP_CALL_TOOL_NAME, MCP_SEARCH_TOOL_NAME
from src.workflow import prompts
from src.workflow.goal_verifier import GoalVerification
from src.workflow.tool_errors import ToolErrorRepair

RETRIEVAL_MODEL = to_openrouter_model(DEFAULT_RETRIEVAL_MODEL_ID)


async def _current_datetime_with_timezone_prompt(ctx: RunContext[RunDeps]) -> str:
    now_utc = datetime.now(UTC)
    user_tz = ctx.deps.timezone or "UTC"
    return (
        f"Today's date (UTC): {now_utc.strftime('%Y-%m-%d')}, User timezone: {user_tz}"
    )


# Tools that need the chat history or write data; hidden in incognito chats,
# which send only the last message and must leave nothing behind.
INCOGNITO_DISABLED_TOOLS = frozenset(
    {
        "schedule_follow_up",
        "routine",
        "memory",
        "search_chats",
        "get_chat_message",
        "todo_write",
        "todo_read",
        "goal_complete",
    }
)

# Tools exposed only while an autonomous goal is active in the current run.
GOAL_ONLY_TOOLS = frozenset({"goal_complete"})

# Tools exposed only inside a Korgi bot's canonical conversation.
BOT_ONLY_TOOLS = frozenset({"routine"})

# Tools exposed only when the connected client supports `openui-lang` v1.
OPENUI_ONLY_TOOLS = frozenset({"ui_prompt"})

# Tools exposed only when the run is in lazy MCP discovery mode (>25 tools).
LAZY_MCP_ONLY_TOOLS = frozenset({MCP_SEARCH_TOOL_NAME, MCP_CALL_TOOL_NAME})


async def _context_instructions(ctx: RunContext[RunDeps]) -> str:
    return ctx.deps.context_instructions or ""


async def _mcp_directory_instructions(ctx: RunContext[RunDeps]) -> str:
    registry = ctx.deps.mcp_registry
    if registry is None:
        return ""
    return registry.directory_prompt()


async def hide_incognito_tools(
    ctx: RunContext[RunDeps],
    tool_defs: list[ToolDefinition],
) -> list[ToolDefinition]:
    hidden: set[str] = set()
    if ctx.deps.incognito:
        hidden.update(INCOGNITO_DISABLED_TOOLS)
    if not ctx.deps.goal_id:
        hidden.update(GOAL_ONLY_TOOLS)
    if not ctx.deps.bot_id:
        hidden.update(BOT_ONLY_TOOLS)
    if not supports_openui(ctx.deps.client_capabilities):
        hidden.update(OPENUI_ONLY_TOOLS)
    if ctx.deps.mcp_registry is None:
        hidden.update(LAZY_MCP_ONLY_TOOLS)
    from src.tools import http_allowlist  # deferred to avoid circular import

    if not http_allowlist.ALLOWED_HOSTS:
        hidden.add("generic_http_fetch")
    if hidden:
        return [tool_def for tool_def in tool_defs if tool_def.name not in hidden]
    return tool_defs


@cache
def chat_agent() -> Agent[RunDeps, str | BinaryImage | DeferredToolRequests]:
    """Tool-capable chat agent — the single entry point for all user requests."""
    from src.tools import CHAT_TOOLS  # deferred

    agent: Agent[RunDeps, str | BinaryImage | DeferredToolRequests] = Agent(
        default_chat_model(),
        name="chat",
        retries=3,
        output_retries=3,
        deps_type=RunDeps,
        output_type=[str, BinaryImage, DeferredToolRequests],
        tools=CHAT_TOOLS,
        prepare_tools=hide_incognito_tools,
        defer_model_check=True,
        capabilities=[
            SkillsCapability(directories=[str(SKILLS_DIR)]),
            ToolErrorRepair(),
        ],
        # Instructions (not system prompts) so they apply on every run even
        # when message history is passed, and are never replayed from it.
        instructions=prompts.CHAT,
        # Let the model emit several tool calls in one assistant turn;
        # pydantic_ai already executes the calls of a single `CallToolsNode`
        # concurrently, so this cuts whole model round trips (the dominant
        # cost of a turn) rather than just tool wall-time. Providers that
        # don't support the flag ignore it.
        model_settings=openrouter_model_settings(
            parallel_tool_calls=True,
            cache_control=True,
        ),
    )
    agent.instructions(_current_datetime_with_timezone_prompt)
    agent.instructions(_context_instructions)
    agent.instructions(_mcp_directory_instructions)

    return agent


@cache
def compaction_agent() -> Agent[None, str]:
    """Summarises a conversation when context usage crosses the threshold."""
    return Agent(
        small_model(),
        name="compaction",
        system_prompt=prompts.COMPACTION,
        model_settings=openrouter_model_settings(),
        defer_model_check=True,
    )


@cache
def error_explanation_agent() -> Agent[None, str]:
    """Friendly explainer for backend failures.

    The runner streams this agent's output to the client when the workflow
    raises. The explanation is never stored:
    the run is saved as `failed` with its partial output only.

    Kept on a lightweight flash model so first-token latency stays low when
    something has already gone wrong.
    """
    return Agent(
        small_model(),
        name="error_explanation",
        system_prompt=prompts.ERROR_EXPLANATION,
        model_settings=openrouter_model_settings(),
        defer_model_check=True,
    )


@cache
def chat_title_agent() -> Agent[None, str]:
    """Short title for a new chat from its first message."""
    return Agent(
        small_model(),
        name="chat_title",
        system_prompt=prompts.CHAT_TITLE,
        model_settings=openrouter_model_settings(),
        defer_model_check=True,
    )


@cache
def goal_verifier_agent() -> Agent[None, GoalVerification]:
    """Structured verifier that checks whether a goal objective is complete."""
    return Agent(
        small_model(),
        name="goal_verifier",
        output_type=GoalVerification,
        system_prompt=prompts.GOAL_VERIFIER,
        model_settings=openrouter_model_settings(),
        defer_model_check=True,
    )
