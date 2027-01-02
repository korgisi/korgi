from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from src.core.generated_files import GeneratedFileRef
from src.core.run_limits import RunLimits


@dataclass
class RunDeps:
    """Per-request dependencies passed to agent tools via `RunContext`."""

    thread_id: str
    resource_id: str | None = None
    """App-side user / API-side resource identifier for the current request.
    Tools that need to schedule or correlate work back to the owning user use
    this instead of asking the model to supply it."""
    bot_id: str | None = None
    """Optional Korgi bot id; None for regular chats."""
    bot_name: str | None = None
    """Optional Korgi bot display name when running inside a bot chat."""
    incognito: bool = False
    """Incognito chat: tools that need history or write data are hidden."""
    run_id: str | None = None
    """`chat_run.id` of the current turn. Recorded on rows a tool writes
    (e.g. `scheduled_job` or child `chat_run`s) so they can be traced back to the run."""
    context_instructions: str | None = None
    """Per-run instructions (persona, user memory, date, response task)."""
    usage_collector: list[dict] = field(default_factory=list)
    """Tools that call a sub-agent (e.g. `retrieve_attachment`) append a
    per-call record here via `src.workflow.payloads.build_agent_call_usage`.
     `run_tool_capable_agent` passes `WorkflowDeps.usage_collector` in so sub-agent
     calls land in the same list as the workflow-stage agent calls and
    are summed into the run's `chat_run` usage and cost. Defaults to
    an empty list so tests / out-of-workflow callers can construct
    `RunDeps` without caring about usage tracking."""
    timezone: str | None = None
    """Caller timezone captured from the BFF request. Used by scheduling
    tools so delayed actions fire in the user's expected local time."""
    event_queue: asyncio.Queue[str | None] | None = None
    """Optional queue for emitting custom `data-*` SSE events directly from
    tools. Populated from WorkflowDeps for tools that need to surface live
    UI updates without going through the normal tool-output path. Tools must
    check for None before use (e.g. in tests or non-streaming calls)."""
    chat_model: str | None = None
    """OpenRouter model string used by the current turn (inherited by child runs)."""
    retrieval_model: str | None = None
    """Optional OpenRouter model id override for `retrieve_attachment`."""
    input_modalities: tuple[str, ...] | None = None
    """Optional override for active model input modalities (tests/scenarios)."""
    max_inline_media_bytes: int | None = None
    """Optional override for inline native media byte cap (tests/scenarios)."""
    abort_event: asyncio.Event | None = None
    """Parent run's abort signal, propagated to child sub-agent runs."""
    toolsets: list[Any] = field(default_factory=list)
    """Parent run's already-entered pydantic-ai toolsets (e.g. MCP servers) that
    child runs may borrow in read-only or full mode depending on agent type."""
    mcp_registry: Any | None = None
    """In-memory `LazyMcpRegistry` when the run is in lazy MCP discovery mode."""
    trusted_mcp_server_ids: frozenset[str] | None = None
    """Per-run override of MCP server IDs trusted for autonomous execution in this run/child."""
    child_limits: RunLimits | None = None
    """Optional override for child sub-agent run limits; None uses defaults."""
    persist_child_runs: bool = False
    """True inside workflow runs backed by Postgres so child runs are persisted."""
    is_child_run: bool = False
    """True when executing inside a delegated child run (`task` or `ask_bot`)."""
    subagent_runner: Callable[..., Awaitable[Any]] | None = None
    """Optional override for executing a child sub-agent (used by deterministic
    scenarios and unit tests to inject scripted models)."""
    bot_call_chain: tuple[str, ...] = ()
    """Bot ids already active in the current `ask_bot` call stack, used to
    reject self-calls, cycles (A -> B -> A), and excessive nesting depth."""
    stream_event_queue: asyncio.Queue[str | None] | None = None
    """Top-level SSE event queue so nested `ask_bot` calls still stream live
    `data-bot-call` cards without leaking child text/tool events."""
    bot_consult_runner: Callable[..., Awaitable[Any]] | None = None
    """Optional override for executing `ask_bot` consultations (used by
    deterministic scenarios and unit tests to inject scripted models)."""
    enqueue_bot_handoff: Callable[..., Awaitable[Any]] | None = None
    """Callback wired by `RunEngine` (or scenario harness) to enqueue a visible
    `hand_off_to_bot` turn onto the chat's queue and schedule draining."""
    goal_id: str | None = None
    """Active goal id when this run is executing a Goal Mode segment."""
    trigger: str = "user"
    """Run trigger (`user`, `scheduled`, `goal`, `subagent`, `bot_consult`)."""
    goal_objective: str | None = None
    """Objective of the active goal, checked by `goal_complete`."""
    goal_verifier: Callable[..., Awaitable[Any]] | None = None
    """Optional override for goal verification (used by tests/scenarios)."""
    on_goal_verified: Callable[[str], None] | None = None
    """Callback invoked by `goal_complete` once todo and verifier gates pass."""
    client_capabilities: tuple[str, ...] = ()
    """Normalized `X-Korgi-Capabilities` tokens advertised by the caller."""
    data_parts_collector: list[dict[str, Any]] = field(default_factory=list)
    """Custom UI `data-*` parts (e.g. `data-artifact`) produced during the turn,
    persisted into the assistant message's `metadata.dataParts` so reloaded chats
    and bookmarks keep inline cards tied to the exact version created in that turn."""
    generated_files_collector: list[GeneratedFileRef] = field(default_factory=list)
    """Agent-generated files persisted during the turn (from native multimodal
    model outputs, built-in tools, MCP tools, or execution sidecars), merged
    into the assistant message's `metadata.files` and linked to `file.message_id`."""
    tool_output_buffer: Any | None = None
    """Per-run `ToolOutputSpillBuffer` holding spilled/pruned tool outputs in
    memory (the sole store for incognito chats, fast cache for normal chats)."""
    tool_output_max_chars: int | None = None
    """Optional override for the per-tool-return truncation limit in chars."""
