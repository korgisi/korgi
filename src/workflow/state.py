"""
Per-request deps for the chat workflow.

`WorkflowDeps` carries the per-request infrastructure (event queue for SSE
fan-out, abort signal, conversation history, usage collector). Model + effort
choices are NOT in deps — the agent owns its own in `src.workflow.agents`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import DeferredToolResults
from pydantic_ai.messages import ModelRequest

from src.core.generated_files import GeneratedFileRef
from src.core.run_limits import RunLimits
from src.workflow.faults import NO_FAULTS, FaultInjector


@dataclass(frozen=True)
class SteeringMessage:
    """A queued `steer` message claimed at a step boundary."""

    id: str
    request: ModelRequest
    parts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class WorkflowDeps:
    """Per-request infrastructure injected into every node via `ctx.deps`."""

    event_queue: asyncio.Queue[str | None]
    """Nodes push raw SSE-payload JSON strings here; `None` is the sentinel
    that tells the outer SSE generator the workflow is done. The queue is
    bounded (see `runner.EVENT_QUEUE_MAXSIZE`) and producers `await
    queue.put(...)` so a slow consumer naturally backpressures the workflow
    instead of letting deltas pile up in memory."""
    abort_event: asyncio.Event
    """Set when the client (or another worker) requested a stop. Streaming
    loops should check this every iteration; the runner checks between nodes."""
    thread_id: str
    resource_id: str | None
    prompt: str
    """The latest user message (with attachment markers), sent as the user prompt."""
    context_instructions: str
    """Per-run instructions (date and response task), sent as
    instructions so they are never stored in message history."""
    final_text_collector: list[str]
    """Chat node appends user-facing deltas here. The runner reads this in
    `finally` to persist the assistant message even on early disconnects."""
    final_reasoning_collector: list[str] = field(default_factory=list)
    """Chat node appends streamed reasoning deltas here so aborted runs retain
    the thinking block the user watched before stopping."""
    tool_calls_collector: dict[str, dict] = field(default_factory=dict)
    """Executor nodes populate this keyed by `toolCallId` as they stream tool
    events. The runner serialises it into the assistant message's `meta`
    column so the UI can replay tool cards on page reload without re-running
    the workflow. Dict (not list) because call + result events arrive
    separately and need to merge on id — insertion order is preserved on
    CPython 3.7+ so the final sequence still reflects call order."""
    usage_collector: list[dict] = field(default_factory=list)
    """Nodes append one JSON-safe record per `agent.run` / `agent.iter` /
    `agent.run_stream` call via `src.workflow.payloads.build_agent_call_usage`.
    We don't sum the entries — the per-call shape (with its own `agent`
    and `model` fields) keeps multi-model runs honest (e.g. the main
    workflow on xAI + the `retrieve_attachment` sub-agent on Gemini).
    The runner sums their cost and stores the usage on `chat_run`."""
    timezone: str | None = None
    """Caller timezone captured from the BFF request."""
    message_history: list = field(default_factory=list)
    """pydantic-ai history loaded from the newest compaction summary onward.
    Always empty for incognito chats."""
    new_messages: list = field(default_factory=list)
    """Filled with the chat agent's `new_messages()` once the run finishes."""
    incognito: bool = False
    bot_id: str | None = None
    """Optional Korgi bot id; None for regular chats."""
    bot_name: str | None = None
    """Optional Korgi bot display name when running inside a bot chat."""
    run_id: str | None = None
    """`chat_run.id` of this turn (the resumable stream id)."""
    chat_model: str | None = None
    """OpenRouter model string for this turn's main chat agent. None → the default model."""
    retrieval_model: str | None = None
    """Optional OpenRouter model id override for `retrieve_attachment`."""
    input_modalities: tuple[str, ...] | None = None
    """Optional override for active model input modalities (tests/scenarios)."""
    output_modalities: tuple[str, ...] | None = None
    """Optional override for active model output modalities (tests/scenarios)."""
    supports_tools: bool | None = None
    """Optional override for active model tool-calling support (tests/scenarios)."""
    max_inline_media_bytes: int | None = None
    """Optional override for the inline native media byte cap (tests/scenarios)."""
    persist_steps: Callable[[list], Awaitable[None]] | None = None
    """Called at every step boundary of the chat agent with the new messages of
    the run so far (the prompt request first, ending with the latest completed
    `ModelResponse` or tool-return `ModelRequest`): safe to store immediately."""
    persist_compaction: Callable[[Any, bool], Awaitable[str | None]] | None = None
    """Called when in-loop compaction produces a summary `ModelRequest` and
    whether it ran pre-flight (before the new user turn). Marks compacted rows
    and inserts the `is_summary` row, returning its message id."""
    drain_steering: Callable[[int], Awaitable[list[SteeringMessage]]] | None = None
    """Called at step boundaries with the next 0-based step index. Atomically
    claims pending `steer` messages in FIFO order and returns them once each."""
    context_length: int | None = None
    """Optional override for the model's context length in tokens; None looks
    up the OpenRouter models cache (with a default fallback)."""
    max_context_tokens: int | None = None
    """Optional override for the active context compaction cap in tokens."""
    prune_protect_tokens: int | None = None
    """Optional override for how many recent tool-output tokens pruning keeps."""
    tool_output_max_chars: int | None = None
    """Optional override for the per-tool-return truncation limit in chars."""
    limits: RunLimits | None = None
    """Per-run step/token/cost/wall-clock limits; None falls back to config defaults."""
    child_limits: RunLimits | None = None
    """Optional override for child sub-agent run limits; None falls back to child defaults."""
    persist_child_runs: bool = False
    """True when child runs spawned by `task` should be persisted to `chat_run`."""
    is_child_run: bool = False
    """True when executing inside a delegated child run (`task` or `ask_bot`)."""
    subagent_runner: Callable[..., Awaitable[Any]] | None = None
    """Optional override for executing child sub-agent runs (used in tests/scenarios)."""
    bot_call_chain: tuple[str, ...] = ()
    """Bot ids already active in the current `ask_bot` call chain."""
    stream_event_queue: asyncio.Queue[str | None] | None = None
    """Top-level SSE event queue for nested `ask_bot` `data-bot-call` cards."""
    bot_consult_runner: Callable[..., Awaitable[Any]] | None = None
    """Optional override for executing `ask_bot` consultations (used in tests/scenarios)."""
    enqueue_bot_handoff: Callable[..., Awaitable[Any]] | None = None
    """Callback for `hand_off_to_bot` to enqueue a visible follow-on turn."""
    resuming: bool = False
    """True when continuing an interrupted run from stored steps (`message_history`
    already includes this run's stored messages)."""
    existing_steps: list = field(default_factory=list)
    """Assistant `ModelMessage`s (`seq >= 1`) already persisted before a resume."""
    stop_reason: str | None = None
    """Filled by the step loop with why the run stopped (`end_turn`, `max_steps`,
    `budget`, `timeout`, `doom_loop`, `user_abort`, `error`, or None when waiting for input)."""
    run_status: str | None = None
    """Filled by the step loop (`completed`, `aborted`, `waiting_input`)."""
    pending_requests: list[Any] = field(default_factory=list)
    """Pending `PendingToolRequest` items when `run_status == 'waiting_input'`."""
    deferred_tool_results: DeferredToolResults | None = None
    """Answers to previously deferred tool calls supplied when resuming a
    `waiting_input` run."""
    tool_metadata: dict[str, dict[str, Any]] | None = None
    """Optional per-tool metadata/annotations (e.g. MCP `readOnlyHint`)."""
    toolsets: list[Any] = field(default_factory=list)
    """Per-run pydantic-ai toolsets (e.g. enabled user-configured MCP servers)."""
    mcp_registry: Any | None = None
    """In-memory `LazyMcpRegistry` when the run is in lazy MCP discovery mode."""
    trusted_mcp_server_ids: frozenset[str] | None = None
    """Per-run override of MCP server IDs trusted for autonomous execution in this run/child."""
    faults: FaultInjector = NO_FAULTS
    """Called at named loop boundaries; production leaves the no-op default."""
    goal_id: str | None = None
    """Active goal id when running inside a Goal Mode segment."""
    trigger: str = "user"
    """Run trigger (`user`, `scheduled`, `goal`, `subagent`, `bot_consult`)."""
    goal_objective: str | None = None
    """Objective of the active goal."""
    goal_active: bool = False
    """True while running inside an autonomous Goal Mode segment."""
    goal_verified: bool = False
    """Set to True once `goal_complete` passes both todo and verifier gates."""
    goal_completion_summary: str | None = None
    """Verified summary passed to `goal_complete`."""
    goal_verifier: Callable[..., Awaitable[Any]] | None = None
    """Optional override for `goal_complete` verification (tests/scenarios)."""
    client_capabilities: tuple[str, ...] = ()
    """Normalized `X-Korgi-Capabilities` tokens advertised by the caller."""
    data_parts_collector: list[dict[str, Any]] = field(default_factory=list)
    """Custom UI `data-*` parts (e.g. `data-artifact`) collected during the turn
    and stored in the assistant turn's `metadata.dataParts`."""
    generated_files_collector: list[GeneratedFileRef] = field(default_factory=list)
    """Agent-generated files persisted during the turn and stored in the
    assistant turn's `metadata.files`."""
    persist_generated_file: Callable[..., Awaitable[GeneratedFileRef]] | None = None
    """Optional override for persisting native multimodal model outputs (used in
    tests/scenarios). Defaults to `src.core.generated_files.persist_generated_file`."""
    tool_output_buffer: Any | None = None
    """Per-run `ToolOutputSpillBuffer` for spilled and pruned tool outputs."""
