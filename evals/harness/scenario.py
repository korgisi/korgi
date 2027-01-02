"""Agent scenario harness: loads YAML scenarios, runs the production step loop
with a scripted model and the real pure tools, and checks observable outcomes.

Only the model is scripted. Tools are the production implementations, and the
step loop, step decisions and tool-error repair are the real ones. Tools that
call external services are not registered here; the scenarios that need them
belong with fake services in a later change.

Scenario keys beyond `turns` and `expect`:
- `turns[i].fault`: the model request for that turn raises (provider outage).
- `tool_faults`: `[{tool, call, error}]` makes the Nth call of a tool raise.
- `abort_after_calls`: sets the abort signal when the Nth model call starts.
- `history`: pre-existing stored messages loaded before the run starts (each item
  has `role: user|assistant|tool`, optional `text`, `tool_calls`, `tool_returns`).
- `resume_messages`: optional stored messages belonging to the resumed run itself
  when `resume: true` and `history` holds earlier turns before that run.
- `resume: true`: when neither `history` nor `resume_messages` is given and the
  first pass ends interrupted (error or abort), run a second pass the way the
  runner resumes: stored steps come back as history, completed tool calls are
  not re-run, and the turns the model never answered are asked again without
  their faults. When `history` or `resume_messages` is provided, resume directly
  using `prepare_chat_history` (on prior history, or on the compacted tail) and
  `plan_resume` (on the resumed run's unrepaired messages).
- `answers`: optional list of user answers to feed via `DeferredToolResults`
  when the first pass pauses in `waiting_input` (one entry per pending request).
- `run_compacted: true`: used with `resume: true` and `history` to mirror a
  compacted run whose loaded history already ends with the resumed run's
  uncompacted tail.
- `tool_metadata`: optional `{tool_name: metadata}` passed to `plan_resume`.
- `initial_todos`: optional list of `{content, status?, priority?}` seeded into
  the in-memory chat todo store before the run starts.
- `todo_store_faults`: `[{op: "write"|"read", call: int, error: str}]` makes
  the Nth call of the fake todo repository raise inside the repository boundary
  so production tool error handling (`todo_save_failed` / `todo_read_failed`) is
  exercised.

Outcome keys in `expect`: `status`, `stop_reason`, `model_calls`, `tool_calls`,
`tools_executed` (tool bodies entered, including ones that raised),
`retry_tools`, `message_kinds`, `final_text_contains`, `error_contains`,
`stream_types` (the SSE chunk types the run emitted, in order),
`persisted_kinds` (kinds of the rows stored when the first pass ended),
`interrupted_status`, `interrupted_stop_reason`, `interrupted_error_contains`,
`interrupted_tool_returns` (tool names of synthetic interrupted `ToolReturnPart`s
delivered to the model), `tool_returns_contain` (substrings that must appear in
`ToolReturnPart` contents delivered to the model), `tool_call_returns_contain`
(list of `{tool, call?, contains}` scoped to a specific tool or 1-based call of
that tool), `pending_request_kinds`, `pending_request_tools`, `resumed`,
`answer_outcome` (`resumed` or `invalid_answer`), `answer_error_contains`,
`request_part_sequence` (per-request wire-role order seen by the model),
`final_todos` (list of `{content, status, priority}`), `todo_events_count`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import functools
import importlib
import inspect
import json
import traceback
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import yaml
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelRetry
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from evals.harness.artifact_fakes import ScenarioArtifactStore
from evals.harness.bot_fakes import ScenarioBotStore, ScenarioHandoffStore
from evals.harness.faults import FailAt
from evals.harness.follow_up_fakes import ScenarioFollowUpStore
from evals.harness.routine_fakes import ScenarioRoutineStore
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.run_limits import RunLimits
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    STOP_USER_ABORT,
    TRIGGER_BOT_CONSULT,
    TRIGGER_SCHEDULED,
    TRIGGER_USER,
)
from src.domain.message.models import (
    ChatSearchResult,
    ChatSearchSnippet,
    QuotableTurn,
)
from src.domain.run_request.models import (
    REQUEST_KIND_PERMISSION,
    REQUEST_KIND_QUESTION,
)
from src.domain.todo import TodoItemRecord, TodoRepository, assign_todo_ids
from src.domain.user_memory.models import AddMemoryResult
from src.mcp.discovery import (
    MCP_EAGER_TOOL_THRESHOLD,
    LazyMcpRegistry,
    LazyMcpServerSummary,
    LazyMcpToolEntry,
)
from src.mcp.helpers import namespaced_tool_name
from src.mcp.toolset import ResilientMcpToolset
from src.tools.artifact import artifact_create, artifact_read, artifact_update
from src.tools.bots import AskBotResult, ask_bot, hand_off_to_bot, list_bots
from src.tools.calculator import calculate
from src.tools.clock import get_current_datetime
from src.tools.create_file import create_file
from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.get_chat_message import get_chat_message
from src.tools.goal_complete import goal_complete
from src.tools.mcp import mcp_call_tool, mcp_search_tools
from src.tools.memory import memory
from src.tools.question import question
from src.tools.read_tool_output import read_tool_output
from src.tools.retrieve_attachment import retrieve_attachment
from src.tools.routines import routine
from src.tools.schedule_follow_up import schedule_follow_up
from src.tools.search_chats import search_chats
from src.tools.task import SubagentType, TaskResult, task
from src.tools.todo import todo_read, todo_write
from src.tools.ui_prompt import ui_prompt
from src.runs.slots import (
    DEFAULT_INTERACTIVE_HEADROOM,
    PRIORITY_BACKGROUND,
    PRIORITY_HANDOFF,
    PRIORITY_INTERACTIVE,
    RunSlotLimiter,
)
from src.workflow import prompts
from src.workflow.agents import (
    _context_instructions,
    _mcp_directory_instructions,
    hide_incognito_tools,
)
from src.workflow.bot_consult import BOT_CONSULT_TOOLS, run_bot_consult
from src.workflow.context import build_chat_instructions, build_scheduled_trigger_prompt
from src.workflow.events import emit_artifact, record_data_part, run_status_chunk
from src.workflow.faults import NO_FAULTS
from src.workflow.goal_progress import segment_made_progress
from src.workflow.goal_verifier import GoalVerification
from src.workflow.history import dump_model_message, prepare_chat_history
from src.workflow.loop import run_step_loop
from src.workflow.resume import (
    cutoff_artifact_idempotency_keys,
    plan_resume,
    reconciled_artifact_mutation,
    tool_calls_from_messages,
)
from src.workflow.run_requests import (
    build_deferred_tool_results,
    normalize_permission_answer,
    normalize_question_answer,
)
from src.workflow.state import WorkflowDeps
from src.workflow.step_decision import StepLoopResult
from src.workflow.subagents import (
    SUBAGENT_SPECS,
    ChildRunReport,
    run_subagent,
)
from src.workflow.todo_lifecycle import settle_run_todos
from src.workflow.tool_errors import ToolErrorRepair

SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "scenarios"

DEFAULT_LIMITS: dict[str, Any] = {
    "max_steps": 10,
    "max_cost_usd": "10",
    "timeout_seconds": 60.0,
}

REQUIRED_KEYS = ("id", "version", "prompt", "turns", "expect")
COMPLETED = "completed"


@dataclass
class Scenario:
    id: str
    version: int
    description: str
    tags: list[str]
    prompt: str
    limits: dict[str, Any]
    turns: list[dict[str, Any]]
    expect: dict[str, Any]
    path: Path
    tool_faults: list[dict[str, Any]] = field(default_factory=list)
    abort_after_calls: int | None = None
    resume: bool = False
    answers: list[Any] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    resume_messages: list[dict[str, Any]] = field(default_factory=list)
    run_compacted: bool = False
    tool_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    mcp_eager_threshold: int | None = None
    child_limits: dict[str, Any] = field(default_factory=dict)
    child_turns: list[list[dict[str, Any]]] = field(default_factory=list)
    incognito: bool = False
    bot_id: str | None = None
    bot_name: str | None = None
    persona: str | None = None
    memories: list[dict[str, Any]] = field(default_factory=list)
    memory_limit: int | None = None
    searchable_chats: list[dict[str, Any]] = field(default_factory=list)
    initial_todos: list[dict[str, Any]] = field(default_factory=list)
    initial_artifacts: list[dict[str, Any]] = field(default_factory=list)
    todo_store_faults: list[dict[str, Any]] = field(default_factory=list)
    bots: list[dict[str, Any]] = field(default_factory=list)
    add_bots_before_call: list[dict[str, Any]] = field(default_factory=list)
    bot_turns: list[list[dict[str, Any]]] = field(default_factory=list)
    abort_after_bot_calls: int | None = None
    initial_consecutive_handoffs: int = 0
    goal_objective: str | None = None
    goal_verifier_results: list[dict[str, Any]] = field(default_factory=list)
    initial_routines: list[dict[str, Any]] = field(default_factory=list)
    initial_follow_ups: list[dict[str, Any]] = field(default_factory=list)
    routine_limit: int | None = None
    follow_up_limit: int | None = None
    http_max_response_bytes: int | None = None
    client_capabilities: list[str] = field(default_factory=list)
    scheduled_trigger: dict[str, Any] | None = None
    context_length: int | None = None
    max_context_tokens: int | None = None
    prune_protect_tokens: int | None = None
    tool_output_max_chars: int | None = None
    compaction_summary: str | None = None
    fail_at_checkpoint: str | None = None
    http_responses: dict[str, Any] = field(default_factory=dict)
    attachments: dict[str, Any] = field(default_factory=dict)
    attachment_verbatim_limit: int | None = None
    attachment_extraction_output: str | None = None
    max_generated_file_bytes: int | None = None
    retrieval_model: str | None = None
    retrieval_outputs: list[str] = field(default_factory=list)
    input_modalities: tuple[str, ...] | None = None
    output_modalities: tuple[str, ...] | None = None
    supports_tools: bool | None = None
    max_inline_media_bytes: int | None = None
    generated_file_faults: list[dict[str, Any]] = field(default_factory=list)
    queue_slot: dict[str, Any] | None = None

    @property
    def label(self) -> str:
        return f"{self.id}.v{self.version}"


@dataclass
class ScenarioRun:
    run_id: str
    status: str | None = None
    stop_reason: str | None = None
    model_calls: int = 0
    tool_calls: list[str] = field(default_factory=list)
    tools_executed: list[str] = field(default_factory=list)
    retry_tools: list[str] = field(default_factory=list)
    message_kinds: list[str] = field(default_factory=list)
    final_text: str = ""
    final_reasoning: str = ""
    persisted_reasoning: list[str] = field(default_factory=list)
    error: str | None = None
    stream_types: list[str] = field(default_factory=list)
    run_status_events: list[dict[str, Any]] = field(default_factory=list)
    persisted_kinds: list[str] = field(default_factory=list)
    resumed: bool = False
    answer_outcome: str | None = None
    answer_error: str | None = None
    interrupted_status: str | None = None
    interrupted_stop_reason: str | None = None
    interrupted_error: str | None = None
    interrupted_tool_returns: list[str] = field(default_factory=list)
    tool_returns: list[str] = field(default_factory=list)
    tool_return_entries: list[dict[str, str]] = field(default_factory=list)
    pending_request_kinds: list[str] = field(default_factory=list)
    pending_request_tools: list[str] = field(default_factory=list)
    all_pending_request_tools: list[str] = field(default_factory=list)
    child_runs_count: int = 0
    child_parent_run_ids_match: bool = True
    child_agent_types: list[str] = field(default_factory=list)
    child_statuses: list[str] = field(default_factory=list)
    child_stop_reasons: list[str | None] = field(default_factory=list)
    child_tools_executed: list[str] = field(default_factory=list)
    child_tool_returns: list[str] = field(default_factory=list)
    child_retry_tools: list[str] = field(default_factory=list)
    child_questions_count: int = 0
    memories: list[str] = field(default_factory=list)
    instructions_seen: list[str] = field(default_factory=list)
    tool_descriptions_seen: dict[str, list[str]] = field(default_factory=dict)
    last_user_prompts_seen: list[str] = field(default_factory=list)
    request_part_sequence: list[list[str]] = field(default_factory=list)
    final_todos: list[dict[str, Any]] = field(default_factory=list)
    todo_events: list[dict[str, Any]] = field(default_factory=list)
    final_artifacts: list[dict[str, Any]] = field(default_factory=list)
    artifact_events: list[dict[str, Any]] = field(default_factory=list)
    file_events: list[dict[str, Any]] = field(default_factory=list)
    generated_files_count: int = 0
    generated_files_media_types: list[str] = field(default_factory=list)
    data_parts: list[dict[str, Any]] = field(default_factory=list)
    bot_call_events: list[dict[str, Any]] = field(default_factory=list)
    bot_consult_models: list[str] = field(default_factory=list)
    bot_consult_instructions: list[str] = field(default_factory=list)
    handoffs_queued: list[dict[str, Any]] = field(default_factory=list)
    goal_verified: bool = False
    goal_completion_summary: str | None = None
    goal_verifier_calls: int = 0
    segment_made_progress: bool = False
    compaction_events: list[dict[str, Any]] = field(default_factory=list)
    retrieval_models_used: list[str] = field(default_factory=list)
    generated_files: list[dict[str, Any]] = field(default_factory=list)
    persisted_has_binary: bool = False
    request_has_binary: bool = False
    fallback_events: list[dict[str, Any]] = field(default_factory=list)


def load_scenarios(root: Path = SCENARIOS_DIR) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for path in sorted(root.rglob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        missing = [key for key in REQUIRED_KEYS if key not in raw]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        abort_after = raw.get("abort_after_calls")
        scenarios.append(
            Scenario(
                id=str(raw["id"]),
                version=int(raw["version"]),
                description=str(raw.get("description", "")),
                tags=list(raw.get("tags", [])),
                prompt=str(raw["prompt"]),
                limits={**DEFAULT_LIMITS, **raw.get("limits", {})},
                turns=list(raw["turns"]),
                expect=dict(raw["expect"]),
                path=path,
                tool_faults=[dict(item) for item in raw.get("tool_faults", [])],
                abort_after_calls=int(abort_after) if abort_after is not None else None,
                resume=bool(raw.get("resume", False)),
                answers=list(raw.get("answers", [])),
                history=[dict(item) for item in raw.get("history", [])],
                resume_messages=[dict(item) for item in raw.get("resume_messages", [])],
                run_compacted=bool(raw.get("run_compacted", False)),
                tool_metadata={
                    str(k): dict(v) for k, v in raw.get("tool_metadata", {}).items()
                },
                mcp_servers=[dict(item) for item in raw.get("mcp_servers", [])],
                mcp_eager_threshold=(
                    int(raw["mcp_eager_threshold"])
                    if raw.get("mcp_eager_threshold") is not None
                    else None
                ),
                child_limits=dict(raw.get("child_limits", {})),
                child_turns=[
                    [dict(turn) for turn in child]
                    for child in raw.get("child_turns", [])
                ],
                incognito=bool(raw.get("incognito", False)),
                bot_id=str(raw["bot_id"]) if raw.get("bot_id") is not None else None,
                bot_name=(
                    str(raw["bot_name"]) if raw.get("bot_name") is not None else None
                ),
                persona=str(raw["persona"]) if raw.get("persona") is not None else None,
                memories=[dict(item) for item in raw.get("memories", [])],
                memory_limit=(
                    int(raw["memory_limit"])
                    if raw.get("memory_limit") is not None
                    else None
                ),
                searchable_chats=[
                    dict(item) for item in raw.get("searchable_chats", [])
                ],
                initial_todos=[dict(item) for item in raw.get("initial_todos", [])],
                initial_artifacts=[
                    dict(item) for item in raw.get("initial_artifacts", [])
                ],
                initial_routines=[
                    dict(item) for item in raw.get("initial_routines", [])
                ],
                initial_follow_ups=[
                    dict(item) for item in raw.get("initial_follow_ups", [])
                ],
                routine_limit=(
                    int(raw["routine_limit"])
                    if raw.get("routine_limit") is not None
                    else None
                ),
                follow_up_limit=(
                    int(raw["follow_up_limit"])
                    if raw.get("follow_up_limit") is not None
                    else None
                ),
                http_max_response_bytes=(
                    int(raw["http_max_response_bytes"])
                    if raw.get("http_max_response_bytes") is not None
                    else None
                ),
                scheduled_trigger=(
                    dict(raw["scheduled_trigger"])
                    if raw.get("scheduled_trigger") is not None
                    else None
                ),
                todo_store_faults=[
                    dict(item) for item in raw.get("todo_store_faults", [])
                ],
                bots=[dict(item) for item in raw.get("bots", [])],
                add_bots_before_call=[
                    dict(item) for item in raw.get("add_bots_before_call", [])
                ],
                bot_turns=[
                    [dict(turn) for turn in child]
                    for child in raw.get("bot_turns", [])
                ],
                abort_after_bot_calls=(
                    int(raw["abort_after_bot_calls"])
                    if raw.get("abort_after_bot_calls") is not None
                    else None
                ),
                initial_consecutive_handoffs=int(
                    raw.get("initial_consecutive_handoffs", 0)
                ),
                goal_objective=(
                    str(raw["goal_objective"])
                    if raw.get("goal_objective") is not None
                    else None
                ),
                goal_verifier_results=[
                    dict(item) for item in raw.get("goal_verifier_results", [])
                ],
                client_capabilities=[
                    str(item) for item in raw.get("client_capabilities", [])
                ],
                context_length=(
                    int(raw["context_length"])
                    if raw.get("context_length") is not None
                    else None
                ),
                max_context_tokens=(
                    int(raw["max_context_tokens"])
                    if raw.get("max_context_tokens") is not None
                    else None
                ),
                prune_protect_tokens=(
                    int(raw["prune_protect_tokens"])
                    if raw.get("prune_protect_tokens") is not None
                    else None
                ),
                tool_output_max_chars=(
                    int(raw["tool_output_max_chars"])
                    if raw.get("tool_output_max_chars") is not None
                    else None
                ),
                compaction_summary=(
                    str(raw["compaction_summary"])
                    if raw.get("compaction_summary") is not None
                    else None
                ),
                fail_at_checkpoint=(
                    str(raw["fail_at_checkpoint"])
                    if raw.get("fail_at_checkpoint") is not None
                    else None
                ),
                http_responses=dict(raw.get("http_responses", {})),
                attachments={
                    str(k): (dict(v) if isinstance(v, dict) else str(v))
                    for k, v in raw.get("attachments", {}).items()
                },
                max_generated_file_bytes=(
                    int(raw["max_generated_file_bytes"])
                    if raw.get("max_generated_file_bytes") is not None
                    else None
                ),
                attachment_verbatim_limit=(
                    int(raw["attachment_verbatim_limit"])
                    if raw.get("attachment_verbatim_limit") is not None
                    else None
                ),
                attachment_extraction_output=(
                    str(raw["attachment_extraction_output"])
                    if raw.get("attachment_extraction_output") is not None
                    else None
                ),
                retrieval_model=(
                    str(raw["retrieval_model"])
                    if raw.get("retrieval_model") is not None
                    else None
                ),
                retrieval_outputs=[
                    str(item) for item in raw.get("retrieval_outputs", [])
                ],
                input_modalities=(
                    tuple(str(m) for m in raw["input_modalities"])
                    if raw.get("input_modalities") is not None
                    else None
                ),
                output_modalities=(
                    tuple(str(m) for m in raw["output_modalities"])
                    if raw.get("output_modalities") is not None
                    else None
                ),
                supports_tools=(
                    bool(raw["supports_tools"])
                    if raw.get("supports_tools") is not None
                    else None
                ),
                max_inline_media_bytes=(
                    int(raw["max_inline_media_bytes"])
                    if raw.get("max_inline_media_bytes") is not None
                    else None
                ),
                generated_file_faults=[
                    dict(item) for item in raw.get("generated_file_faults", [])
                ],
                queue_slot=(
                    dict(raw["queue_slot"])
                    if raw.get("queue_slot") is not None
                    else None
                ),
            )
        )
    ids = [scenario.id for scenario in scenarios]
    duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {duplicates}")
    return scenarios


def _build_turns(raw_turns: list[dict[str, Any]]) -> list[ScriptedTurn]:
    turns: list[ScriptedTurn] = []
    for step, raw in enumerate(raw_turns, start=1):
        calls = [
            ToolCallPart(
                tool_name=call["name"],
                args=call.get("args", {}),
                tool_call_id=f"tc-{step}-{index}",
            )
            for index, call in enumerate(raw.get("tool_calls", []), start=1)
        ]
        files: list[BinaryContent] = []
        for raw_file in raw.get("files", []):
            media_type = str(raw_file.get("media_type", "application/octet-stream"))
            if "data_base64" in raw_file:
                data = base64.b64decode(str(raw_file["data_base64"]))
            elif "data_text" in raw_file:
                data = str(raw_file["data_text"]).encode("utf-8")
            else:
                data = b"generated-bytes"
            if media_type.startswith("image/"):
                files.append(BinaryImage(data=data, media_type=media_type))
            else:
                files.append(BinaryContent(data=data, media_type=media_type))
        turns.append(
            ScriptedTurn(
                text=str(raw.get("text", "")),
                thinking=str(raw.get("thinking", "")),
                files=files,
                tool_calls=calls,
                input_tokens=int(raw.get("input_tokens", 10)),
                output_tokens=int(raw.get("output_tokens", 5)),
                cost_usd=float(raw.get("cost_usd", 0.0)),
                delay=float(raw.get("delay", 0.0)),
                fault=str(raw["fault"]) if raw.get("fault") else None,
            )
        )
    return turns


def _build_history(raw_history: list[dict[str, Any]]) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for index, raw in enumerate(raw_history, start=1):
        role = str(raw.get("role", "user"))
        if role == "assistant":
            parts: list[Any] = []
            if raw.get("thinking"):
                parts.append(ThinkingPart(content=str(raw["thinking"])))
            if raw.get("text"):
                parts.append(TextPart(content=str(raw["text"])))
            for call_idx, call in enumerate(raw.get("tool_calls", []), start=1):
                parts.append(
                    ToolCallPart(
                        tool_name=str(call["name"]),
                        args=call.get("args", {}),
                        tool_call_id=str(call.get("id", f"hist-{index}-{call_idx}")),
                    )
                )
            messages.append(ModelResponse(parts=parts))
        else:
            req_parts: list[Any] = []
            for ret in raw.get("tool_returns", []):
                req_parts.append(
                    ToolReturnPart(
                        tool_name=str(ret["name"]),
                        tool_call_id=str(ret["id"]),
                        content=ret.get("content", ""),
                    )
                )
            if raw.get("text"):
                req_parts.append(UserPromptPart(content=str(raw["text"])))
            messages.append(ModelRequest(parts=req_parts))
    return messages


def _interrupted_return_entries(
    messages: list[ModelMessage],
) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and isinstance(part.content, dict)
                and part.content.get("interrupted") is True
            ):
                entries.append((part.tool_call_id, part.tool_name))
    return entries


def _limits(raw: dict[str, Any]) -> RunLimits:
    return RunLimits(
        max_steps=int(raw["max_steps"]),
        max_cost_usd=Decimal(str(raw["max_cost_usd"])),
        timeout_seconds=float(raw["timeout_seconds"]),
    )


def _recording(
    tool: Callable[..., Any],
    executed: list[str],
    faults: list[dict[str, Any]],
    counts: dict[str, int],
) -> Callable[..., Any]:
    """Wrap a production tool so the harness can tell which calls ran and inject
    the configured faults. Call numbers count across both passes of a run."""

    name = tool.__name__

    def _record_and_check_fault() -> None:
        executed.append(name)
        counts[name] = counts.get(name, 0) + 1
        for fault in faults:
            if fault["tool"] == name and int(fault["call"]) == counts[name]:
                raise RuntimeError(str(fault["error"]))

    if inspect.iscoroutinefunction(tool):

        @functools.wraps(tool)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            first_meta = (
                getattr(args[0], "tool_call_metadata", None) if args else None
            )
            if not (isinstance(first_meta, dict) and "child_checkpoint" in first_meta):
                _record_and_check_fault()
            return await tool(*args, **kwargs)

        return async_wrapper

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _record_and_check_fault()
        return tool(*args, **kwargs)

    return wrapper


@dataclass
class _ScenarioMemoryRow:
    id: str
    user_id: str
    content: str
    bot_id: str | None = None
    source_chat_id: str | None = None


class _ScenarioMemoryStore:
    """In-memory stand-in for `UserMemoryRepository` during deterministic scenarios."""

    def __init__(self, items: list[dict[str, Any]], user_id: str = "scenario-user") -> None:
        self.rows: list[_ScenarioMemoryRow] = [
            _ScenarioMemoryRow(
                id=str(item.get("id") or f"mem-{idx}"),
                user_id=user_id,
                content=str(item["content"]),
                bot_id=str(item["bot_id"]) if item.get("bot_id") is not None else None,
                source_chat_id=item.get("source_chat_id"),
            )
            for idx, item in enumerate(items, start=1)
        ]

    async def list_for_user(
        self,
        user_id: str,
        *,
        bot_id: str | None = None,
        newest_first: bool = False,
    ) -> list[_ScenarioMemoryRow]:
        matching = [
            row
            for row in self.rows
            if row.user_id == user_id and row.bot_id == bot_id
        ]
        return list(reversed(matching)) if newest_first else matching

    async def count_for_user(
        self, user_id: str, *, bot_id: str | None = None
    ) -> int:
        return sum(
            1
            for row in self.rows
            if row.user_id == user_id and row.bot_id == bot_id
        )

    async def find_by_normalized_content(
        self, user_id: str, content: str, *, bot_id: str | None = None
    ) -> _ScenarioMemoryRow | None:
        needle = content.strip().lower()
        for row in self.rows:
            if (
                row.user_id == user_id
                and row.bot_id == bot_id
                and row.content.strip().lower() == needle
            ):
                return row
        return None

    async def create(
        self,
        *,
        user_id: str,
        content: str,
        bot_id: str | None = None,
        source_chat_id: str | None = None,
        memory_id: str | None = None,
    ) -> _ScenarioMemoryRow:
        row_id = memory_id or f"mem-{len(self.rows) + 1}"
        for row in self.rows:
            if row.id == row_id:
                return row
        row = _ScenarioMemoryRow(
            id=row_id,
            user_id=user_id,
            content=content,
            bot_id=bot_id,
            source_chat_id=source_chat_id,
        )
        self.rows.append(row)
        return row

    async def add_if_absent(
        self,
        *,
        user_id: str,
        content: str,
        max_memories: int,
        bot_id: str | None = None,
        source_chat_id: str | None = None,
        memory_id: str | None = None,
    ) -> AddMemoryResult:
        cleaned = content.strip()
        existing = await self.find_by_normalized_content(
            user_id, cleaned, bot_id=bot_id
        )
        if existing is not None:
            return AddMemoryResult(memory=existing, created=False)  # type: ignore[arg-type]
        if memory_id is not None:
            for row in self.rows:
                if (
                    row.id == memory_id
                    and row.user_id == user_id
                    and row.bot_id == bot_id
                ):
                    return AddMemoryResult(memory=row, created=False)  # type: ignore[arg-type]
        if await self.count_for_user(user_id, bot_id=bot_id) >= max_memories:
            return AddMemoryResult(memory=None, limit_reached=True)
        created = await self.create(
            user_id=user_id,
            content=cleaned,
            bot_id=bot_id,
            source_chat_id=source_chat_id,
            memory_id=memory_id,
        )
        return AddMemoryResult(memory=created, created=True)  # type: ignore[arg-type]

    async def update_owned(
        self,
        *,
        memory_id: str,
        user_id: str,
        content: str,
        bot_id: str | None = None,
    ) -> _ScenarioMemoryRow | None:
        for row in self.rows:
            if (
                row.id == memory_id
                and row.user_id == user_id
                and row.bot_id == bot_id
            ):
                row.content = content
                return row
        return None

    async def delete_owned(
        self, memory_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        for idx, row in enumerate(self.rows):
            if (
                row.id == memory_id
                and row.user_id == user_id
                and row.bot_id == bot_id
            ):
                self.rows.pop(idx)
                return True
        return False


def _scenario_search_chats(
    chats: list[dict[str, Any]],
) -> Callable[..., Any]:
    async def search(
        user_id: str,
        query: str,
        *,
        bot_id: str | None = None,
        exclude_chat_id: str | None = None,
        limit: int = 5,
        snippets_per_chat: int = 2,
    ) -> list[ChatSearchResult]:
        tokens = [tok.lower() for tok in query.split() if tok.strip()]
        if not tokens:
            return []
        default_ts = datetime(2026, 11, 20, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        results: list[ChatSearchResult] = []
        for raw_chat in chats:
            if raw_chat.get("incognito"):
                continue
            raw_bot_id = (
                str(raw_chat["bot_id"]) if raw_chat.get("bot_id") is not None else None
            )
            if raw_bot_id != bot_id:
                continue
            chat_id = str(raw_chat["chat_id"])
            if exclude_chat_id and chat_id == exclude_chat_id:
                continue
            title = str(raw_chat.get("title", "Untitled"))
            title_lower = title.lower()
            matches: list[ChatSearchSnippet] = []
            for idx, msg in enumerate(raw_chat.get("messages", []), start=1):
                text = str(msg.get("text", ""))
                haystack = f"{title_lower} {text.lower()}"
                if all(tok in haystack for tok in tokens):
                    matches.append(
                        ChatSearchSnippet(
                            message_id=str(msg.get("id", f"{chat_id}-m{idx}")),
                            role=str(msg.get("role", "user")),
                            snippet=text,
                            created_at=default_ts,
                        )
                    )
                if len(matches) >= snippets_per_chat:
                    break
            if matches:
                results.append(
                    ChatSearchResult(
                        chat_id=chat_id,
                        title=title,
                        updated_at=default_ts,
                        matches=tuple(matches),
                    )
                )
            if len(results) >= limit:
                break
        return results

    return search


def _scenario_get_chat_message(
    chats: list[dict[str, Any]],
) -> Callable[..., Any]:
    async def lookup(
        user_id: str,
        message_id: str,
        *,
        bot_id: str | None = None,
        thread_id: str | None = None,
    ) -> QuotableTurn | None:
        default_ts = datetime(2026, 11, 20, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        for raw_chat in chats:
            if raw_chat.get("incognito"):
                continue
            chat_id = str(raw_chat["chat_id"])
            raw_bot_id = (
                str(raw_chat["bot_id"]) if raw_chat.get("bot_id") is not None else None
            )
            if raw_bot_id != bot_id and (not thread_id or chat_id != thread_id):
                continue
            for idx, msg in enumerate(raw_chat.get("messages", []), start=1):
                mid = str(msg.get("id", f"{chat_id}-m{idx}"))
                if mid != message_id:
                    continue
                role = str(msg.get("role", "user"))
                if role not in ("user", "assistant"):
                    continue
                base_text = str(msg.get("text", ""))
                repeat_count = int(msg.get("repeat_count", 1))
                full_text = base_text * max(1, repeat_count)
                return QuotableTurn(
                    chat_id=chat_id,
                    message_id=mid,
                    role="user" if role == "user" else "assistant",
                    full_text=full_text,
                    compacted=bool(msg.get("compacted", False)),
                    created_at=default_ts,
                    bot_id=raw_bot_id,
                    bot_name=raw_chat.get("bot_name"),
                )
        return None

    return lookup


class _ScenarioTodoStore:
    """In-memory per-chat todo repository backing real `todo_write` / `todo_read`."""

    def __init__(
        self,
        chat_id: str,
        initial: Sequence[dict[str, Any]] = (),
        faults: Sequence[dict[str, Any]] = (),
    ) -> None:
        self._by_chat: dict[str, list[Any]] = {}
        self._faults = [dict(item) for item in faults]
        self._op_counts: dict[str, int] = {}
        if initial:
            self._by_chat[chat_id] = [
                SimpleNamespace(
                    id=str(item.get("id") or uuid.uuid4()),
                    chat_id=chat_id,
                    run_id=item.get("run_id"),
                    content=str(item["content"]),
                    status=str(item.get("status", "pending")),
                    priority=str(item.get("priority", "medium")),
                    position=pos,
                )
                for pos, item in enumerate(initial)
            ]

    def _check_fault(self, op: str) -> None:
        self._op_counts[op] = self._op_counts.get(op, 0) + 1
        for fault in self._faults:
            if fault.get("op") == op and int(fault["call"]) == self._op_counts[op]:
                raise RuntimeError(str(fault["error"]))

    async def list_for_chat(self, chat_id: str) -> list[Any]:
        self._check_fault("read")
        return list(self._by_chat.get(chat_id, ()))

    async def replace_for_chat(
        self,
        chat_id: str,
        items: Sequence[TodoItemRecord],
        *,
        run_id: str | None = None,
    ) -> list[Any]:
        self._check_fault("write")
        existing = self._by_chat.get(chat_id, [])
        assigned_ids = assign_todo_ids(existing, items)
        rows = [
            SimpleNamespace(
                id=row_id,
                chat_id=chat_id,
                run_id=run_id,
                content=item.content,
                status=item.status,
                priority=item.priority,
                position=pos,
            )
            for pos, (row_id, item) in enumerate(zip(assigned_ids, items, strict=True))
        ]
        self._by_chat[chat_id] = rows
        return list(rows)

    async def clear_for_chat(
        self, chat_id: str, *, run_id: str | None = None
    ) -> bool:
        existing = self._by_chat.get(chat_id, [])
        if run_id is None:
            if not existing:
                return False
            self._by_chat[chat_id] = []
            return True
        kept = [row for row in existing if getattr(row, "run_id", None) != run_id]
        if len(kept) == len(existing):
            return False
        self._by_chat[chat_id] = kept
        return True

    async def reset_in_progress_for_chat(
        self, chat_id: str, *, run_id: str | None = None
    ) -> list[Any] | None:
        existing = self._by_chat.get(chat_id, [])
        changed = False
        for row in existing:
            if row.status != "in_progress":
                continue
            if run_id is not None and getattr(row, "run_id", None) != run_id:
                continue
            row.status = "pending"
            changed = True
        if not changed:
            return None
        return list(existing)

    def snapshot(self, chat_id: str) -> list[dict[str, Any]]:
        return [
            {
                "id": row.id,
                "content": row.content,
                "status": row.status,
                "priority": row.priority,
                "position": row.position,
            }
            for row in self._by_chat.get(chat_id, ())
        ]


def _event(kind: str) -> str:
    return json.dumps({"type": kind})


_ANY_ARGS_VALIDATOR = SchemaValidator({"type": "any"})


def _scenario_tool_schema(spec: dict[str, Any]) -> dict[str, Any]:
    raw = spec.get("input_schema")
    if raw is None:
        raw = spec.get("parameters")
    if isinstance(raw, dict):
        return dict(raw)
    return {"type": "object", "properties": {}}


@dataclass
class _ScenarioMcpToolset(AbstractToolset[Any]):
    """In-memory fake MCP toolset wrapped by production `ResilientMcpToolset`."""

    slug: str
    tools_spec: list[dict[str, Any]]
    fail_enter: str | None
    executed: list[str]
    faults: list[dict[str, Any]]
    counts: dict[str, int]
    instructions: str | None = None

    @property
    def id(self) -> str | None:
        return f"scenario-mcp-{self.slug}"

    async def __aenter__(self) -> _ScenarioMcpToolset:
        if self.fail_enter:
            raise RuntimeError(self.fail_enter)
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        result: dict[str, ToolsetTool[Any]] = {}
        for spec in self.tools_spec:
            raw_name = str(spec["name"])
            full_name = namespaced_tool_name(self.slug, raw_name)
            tool_def = ToolDefinition(
                name=full_name,
                description=str(spec.get("description", "")),
                parameters_json_schema=_scenario_tool_schema(spec),
                metadata={
                    "annotations": {
                        "readOnlyHint": bool(spec.get("read_only", False)),
                        "destructiveHint": bool(spec.get("destructive", False)),
                        "openWorldHint": bool(spec.get("open_world", False)),
                    }
                },
            )
            result[full_name] = ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=1,
                args_validator=_ANY_ARGS_VALIDATOR,
            )
        return result

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        self.executed.append(name)
        self.counts[name] = self.counts.get(name, 0) + 1
        for fault in self.faults:
            if fault["tool"] == name and int(fault["call"]) == self.counts[name]:
                message = str(fault["error"])
                if fault.get("kind") == "model_retry":
                    raise ModelRetry(message)
                raise RuntimeError(message)
        prefix = f"mcp__{self.slug}__"
        raw_name = name.removeprefix(prefix)
        for spec in self.tools_spec:
            if str(spec["name"]) == raw_name:
                if "binary_result" in spec:
                    import base64 as _b64

                    from pydantic_ai.messages import BinaryContent as _BinaryContent

                    b_spec = spec["binary_result"]
                    raw_data = (
                        _b64.b64decode(b_spec["base64"])
                        if "base64" in b_spec
                        else str(b_spec.get("text", "")).encode("utf-8")
                    )
                    return _BinaryContent(
                        data=raw_data,
                        media_type=str(b_spec.get("media_type", "application/octet-stream")),
                    )
                if "embedded_resource_result" in spec:
                    import base64 as _b64

                    from mcp import types as _mcp_types

                    r_spec = spec["embedded_resource_result"]
                    if "blob_base64" in r_spec:
                        return _mcp_types.EmbeddedResource(
                            type="resource",
                            resource=_mcp_types.BlobResourceContents(
                                uri=str(r_spec["uri"]),
                                mimeType=r_spec.get("mime_type"),
                                blob=str(r_spec["blob_base64"]),
                            ),
                        )
                    return _mcp_types.EmbeddedResource(
                        type="resource",
                        resource=_mcp_types.TextResourceContents(
                            uri=str(r_spec["uri"]),
                            mimeType=r_spec.get("mime_type"),
                            text=str(r_spec.get("text", "")),
                        ),
                    )
                return spec.get("result", {"ok": True, "args": tool_args})
        raise RuntimeError(f"Unknown MCP tool {name}")


    async def get_instructions(self, ctx: RunContext[Any]) -> Any:
        return self.instructions


def _build_mcp_context(
    scenario: Scenario,
    executed: list[str],
    counts: dict[str, int],
) -> tuple[list[AbstractToolset[Any]], LazyMcpRegistry | None, dict[str, dict[str, Any]]]:
    toolsets: list[AbstractToolset[Any]] = []
    tool_metadata: dict[str, dict[str, Any]] = {}
    lazy_servers: list[LazyMcpServerSummary] = []
    lazy_entries: list[LazyMcpToolEntry] = []
    disabled_by_slug: dict[str, frozenset[str]] = {}
    for raw in scenario.mcp_servers:
        slug = str(raw["slug"])
        server_id = str(raw.get("id") or f"scenario-{slug}")
        server_name = str(raw.get("name") or slug)
        disabled = frozenset(str(name) for name in raw.get("disabled_tools", []))
        tools_spec = [dict(item) for item in raw.get("tools", [])]
        drifted_tools = {
            str(spec["name"]): str(
                spec.get("drift_reason") or "description changed"
            )
            for spec in tools_spec
            if spec.get("schema_drifted")
        }
        wrapped = _ScenarioMcpToolset(
            slug=slug,
            tools_spec=tools_spec,
            fail_enter=str(raw["fail_enter"]) if raw.get("fail_enter") else None,
            executed=executed,
            faults=scenario.tool_faults,
            counts=counts,
            instructions=(
                str(raw["instructions"]) if raw.get("instructions") is not None else None
            ),
        )
        toolset = ResilientMcpToolset(
            wrapped=wrapped,
            server_id=server_id,
            server_name=server_name,
            slug=slug,
            disabled_tools=disabled,
            approval_policy=str(raw.get("approval_policy") or "auto"),
            drifted_tools=dict(drifted_tools),
            tool_metadata=tool_metadata,
        )
        toolsets.append(toolset)
        disabled_by_slug[slug] = disabled
        active_names: list[str] = []
        for spec in tools_spec:
            t_name = str(spec["name"])
            if t_name in disabled:
                continue
            full_name = namespaced_tool_name(slug, t_name)
            read_only = (
                False
                if t_name in drifted_tools
                else bool(spec.get("read_only", False))
            )
            destructive = bool(spec.get("destructive", False))
            open_world = bool(spec.get("open_world", False))
            tool_metadata[full_name] = {
                "mcp": True,
                "readOnlyHint": read_only,
                "destructiveHint": destructive,
                "openWorldHint": open_world,
            }
            schema = _scenario_tool_schema(spec)
            active_names.append(t_name)
            lazy_entries.append(
                LazyMcpToolEntry(
                    server_id=server_id,
                    server_slug=slug,
                    server_name=server_name,
                    name=t_name,
                    namespaced_name=full_name,
                    description=str(spec.get("description") or t_name),
                    input_schema=dict(schema),
                    read_only=read_only,
                    destructive=destructive,
                    open_world=open_world,
                    toolset=toolset,
                )
            )
        if active_names:
            lazy_servers.append(
                LazyMcpServerSummary(
                    server_id=server_id,
                    slug=slug,
                    name=server_name,
                    tool_names=tuple(sorted(active_names)),
                )
            )
    threshold = (
        scenario.mcp_eager_threshold
        if scenario.mcp_eager_threshold is not None
        else MCP_EAGER_TOOL_THRESHOLD
    )
    if len(lazy_entries) > threshold:
        registry = LazyMcpRegistry(
            servers=lazy_servers,
            tools=lazy_entries,
            disabled_tools_by_slug=disabled_by_slug,
        )
        return [], registry, tool_metadata
    return toolsets, None, tool_metadata


def _effective_prompt_and_trigger(scenario: Scenario) -> tuple[str, str]:
    if scenario.scheduled_trigger is None:
        return scenario.prompt, TRIGGER_USER
    raw_kind = str(scenario.scheduled_trigger.get("kind") or "routine")
    if raw_kind == "routine":
        kind = "routine"
    elif raw_kind == "follow_up":
        kind = "follow_up"
    else:
        raise ValueError(f"{scenario.label}: invalid scheduled_trigger kind {raw_kind!r}")
    title = str(scenario.scheduled_trigger.get("title") or "")
    return (
        build_scheduled_trigger_prompt(
            kind, title=title, instruction=scenario.prompt
        ),
        TRIGGER_SCHEDULED,
    )


def _deps(
    scenario: Scenario,
    run: ScenarioRun,
    *,
    queue: asyncio.Queue[str | None],
    final_text: list[str],
    final_reasoning: list[str],
    usage: list[dict],
    tool_calls: dict[str, dict],
    persist_steps: Callable[[list], Any],
    history: list[ModelMessage],
    existing: list[ModelMessage],
    resuming: bool,
    context_instructions: str = "",
    deferred_tool_results: DeferredToolResults | None = None,
    toolsets: list[Any] | None = None,
    mcp_registry: LazyMcpRegistry | None = None,
    subagent_runner: Callable[..., Any] | None = None,
    bot_consult_runner: Callable[..., Any] | None = None,
    enqueue_bot_handoff: Callable[..., Any] | None = None,
    goal_verifier: Callable[..., Any] | None = None,
    data_parts: list[dict[str, Any]] | None = None,
    trusted_mcp_server_ids: frozenset[str] | None = None,
) -> WorkflowDeps:
    child_limits = (
        _limits({**DEFAULT_LIMITS, **scenario.child_limits})
        if scenario.child_limits
        else None
    )
    goal_active = scenario.goal_objective is not None
    effective_prompt, effective_trigger = _effective_prompt_and_trigger(scenario)
    return WorkflowDeps(
        event_queue=queue,
        abort_event=asyncio.Event(),
        thread_id="scenario-thread",
        resource_id="scenario-user",
        run_id=run.run_id,
        prompt=effective_prompt,
        context_instructions=context_instructions,
        final_text_collector=final_text,
        final_reasoning_collector=final_reasoning,
        tool_calls_collector=tool_calls,
        usage_collector=usage,
        message_history=history,
        incognito=scenario.incognito,
        bot_id=scenario.bot_id,
        bot_name=scenario.bot_name,
        retrieval_model=scenario.retrieval_model,
        input_modalities=scenario.input_modalities,
        output_modalities=scenario.output_modalities,
        supports_tools=scenario.supports_tools,
        max_inline_media_bytes=scenario.max_inline_media_bytes,
        persist_steps=persist_steps,
        limits=_limits(scenario.limits),
        child_limits=child_limits,
        persist_child_runs=False,
        subagent_runner=subagent_runner,
        bot_call_chain=(scenario.bot_id,) if scenario.bot_id is not None else (),
        stream_event_queue=queue,
        bot_consult_runner=bot_consult_runner,
        enqueue_bot_handoff=enqueue_bot_handoff,
        resuming=resuming,
        existing_steps=existing,
        deferred_tool_results=deferred_tool_results,
        toolsets=list(toolsets or ()),
        mcp_registry=mcp_registry,
        trusted_mcp_server_ids=trusted_mcp_server_ids,
        goal_id="scenario-goal" if goal_active else None,
        trigger=effective_trigger,
        goal_objective=scenario.goal_objective,
        goal_active=goal_active,
        goal_verifier=goal_verifier,
        client_capabilities=tuple(scenario.client_capabilities),
        context_length=scenario.context_length,
        max_context_tokens=scenario.max_context_tokens,
        prune_protect_tokens=scenario.prune_protect_tokens,
        tool_output_max_chars=scenario.tool_output_max_chars,
        faults=(
            FailAt(scenario.fail_at_checkpoint)
            if scenario.fail_at_checkpoint and not resuming
            else NO_FAULTS
        ),
        data_parts_collector=data_parts if data_parts is not None else [],
    )


async def _run_pass(
    agent: Agent[Any, str],
    model: ScriptedModel,
    deps: WorkflowDeps,
    stored: Callable[[], list[ModelMessage]],
) -> tuple[StepLoopResult | None, str | None]:
    async def on_text_start(_tid: str) -> None:
        await deps.event_queue.put(_event("text-start"))

    async def on_text_delta(_tid: str, delta: str) -> None:
        deps.final_text_collector.append(delta)
        await deps.event_queue.put(_event("text-delta"))

    async def on_text_end(_tid: str) -> None:
        await deps.event_queue.put(_event("text-end"))

    async def on_reasoning_start(_rid: str) -> None:
        await deps.event_queue.put(_event("reasoning-start"))

    async def on_reasoning_delta(_rid: str, delta: str) -> None:
        deps.final_reasoning_collector.append(delta)
        await deps.event_queue.put(_event("reasoning-delta"))

    async def on_reasoning_end(_rid: str) -> None:
        await deps.event_queue.put(_event("reasoning-end"))

    try:
        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
                on_text_start=on_text_start,
                on_text_delta=on_text_delta,
                on_text_end=on_text_end,
                on_reasoning_start=on_reasoning_start,
                on_reasoning_delta=on_reasoning_delta,
                on_reasoning_end=on_reasoning_end,
            )
    except asyncio.CancelledError:
        # The harness's own abort cancels the step without `task.cancel()`, so
        # `cancelling()` stays 0; a real cancellation of this task is re-raised.
        task = asyncio.current_task()
        caller_cancelled = task is not None and task.cancelling() > 0
        if caller_cancelled or not deps.abort_event.is_set():
            raise
        return StepLoopResult(
            status=RUN_ABORTED, stop_reason=STOP_USER_ABORT, messages=stored()[1:]
        ), None
    except Exception:
        return None, traceback.format_exc()
    return result, None


async def _run_pass_with_queue_slot(
    cfg: dict[str, Any],
    agent: Agent[Any, str],
    model: ScriptedModel,
    deps: WorkflowDeps,
    stored: Callable[[], list[ModelMessage]],
) -> tuple[StepLoopResult | None, str | None]:
    priority_map = {
        "interactive": PRIORITY_INTERACTIVE,
        "handoff": PRIORITY_HANDOFF,
        "background": PRIORITY_BACKGROUND,
    }
    limiter = RunSlotLimiter(
        max_concurrent=int(cfg.get("max_concurrent", 1)),
        interactive_headroom=int(
            cfg.get("interactive_headroom", DEFAULT_INTERACTIVE_HEADROOM)
        ),
    )
    priority = priority_map[str(cfg.get("priority", "interactive"))]
    hold_priority = priority_map[str(cfg.get("hold_priority", "interactive"))]
    held = 0
    for _ in range(int(cfg.get("hold_slots", 0))):
        if limiter.try_acquire(hold_priority):
            held += 1

    never_interrupt = asyncio.Event()
    releaser: asyncio.Task[None] | None = None
    try:
        acquired = limiter.try_acquire(priority)
        if not acquired:
            await deps.event_queue.put(
                run_status_chunk(run_id=deps.run_id, status="queued")
            )
            if cfg.get("abort_while_queued"):
                deps.abort_event.set()
            else:
                delay = float(cfg.get("release_delay_seconds", 0.01))

                async def _release_one() -> None:
                    nonlocal held
                    await asyncio.sleep(delay)
                    if held > 0:
                        held -= 1
                        limiter.release()

                releaser = asyncio.create_task(_release_one())
            outcome = await limiter.acquire_wait(
                priority,
                abort_event=deps.abort_event,
                interrupt_event=never_interrupt,
            )
            if outcome == "aborted":
                await deps.event_queue.put(
                    run_status_chunk(
                        run_id=deps.run_id,
                        status=RUN_ABORTED,
                        stop_reason=STOP_USER_ABORT,
                    )
                )
                return (
                    StepLoopResult(
                        status=RUN_ABORTED,
                        stop_reason=STOP_USER_ABORT,
                        messages=[],
                    ),
                    None,
                )
            if outcome == "interrupted":
                return None, "interrupted while waiting for slot"

        await deps.event_queue.put(
            run_status_chunk(run_id=deps.run_id, status=RUN_RUNNING)
        )
        try:
            return await _run_pass(agent, model, deps, stored)
        finally:
            limiter.release()
    finally:
        if releaser is not None and not releaser.done():
            releaser.cancel()
            try:
                await releaser
            except asyncio.CancelledError:
                pass
        while held > 0:
            held -= 1
            limiter.release()


def _tool_names(messages: list[ModelMessage]) -> tuple[list[str], list[str]]:
    tool_calls: list[str] = []
    retry_tools: list[str] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            tool_calls.extend(
                part.tool_name
                for part in message.parts
                if isinstance(part, ToolCallPart)
            )
        if isinstance(message, ModelRequest):
            retry_tools.extend(
                part.tool_name or ""
                for part in message.parts
                if isinstance(part, RetryPromptPart)
            )
    return tool_calls, retry_tools


async def run_scenario(scenario: Scenario) -> ScenarioRun:
    run = ScenarioRun(run_id=f"scenario-{scenario.id}-{uuid.uuid4().hex[:8]}")
    turns = _build_turns(scenario.turns)
    executed: list[str] = []
    counts: dict[str, int] = {}
    child_executed: list[str] = []
    child_counts: dict[str, int] = {}
    child_reports: list[ChildRunReport] = []
    child_turn_index = {"next": 0}
    child_turns_by_call_id: dict[tuple[str, str], list[dict[str, Any]]] = {}
    bot_turn_index = {"next": 0}
    bot_turns_by_call_id: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_child_tool_returns: list[str] = []
    chat_trusted_server_ids: set[str] = set()
    bot_model_calls = {"total": 0}
    bot_consult_instructions: list[str] = []
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    final_text: list[str] = []
    final_reasoning: list[str] = []
    usage: list[dict] = []
    tool_calls: dict[str, dict] = {}
    mcp_toolsets, mcp_registry, mcp_tool_metadata = _build_mcp_context(
        scenario, executed, counts
    )
    merged_tool_metadata = {**mcp_tool_metadata, **(scenario.tool_metadata or {})}

    def _child_agent_factory(
        agent_type: SubagentType,
    ) -> Agent[RunDeps, str | DeferredToolRequests]:
        spec = SUBAGENT_SPECS[agent_type]
        child_agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
            ScriptedModel([]),
            name=f"subagent:{agent_type}",
            deps_type=RunDeps,
            output_type=[str, DeferredToolRequests],
            retries=3,
            tools=[
                _recording(tool_fn, child_executed, scenario.tool_faults, child_counts)
                for tool_fn in spec.builtin_tools
            ],
            prepare_tools=hide_incognito_tools,
            capabilities=[ToolErrorRepair()],
            instructions=spec.instructions,
        )
        child_agent.instructions(_mcp_directory_instructions)
        return child_agent

    async def scenario_subagent_runner(
        ctx: RunContext[RunDeps],
        *,
        description: str,
        prompt: str,
        agent_type: SubagentType,
    ) -> TaskResult:
        meta = getattr(ctx, "tool_call_metadata", None)
        checkpoint = (
            meta.get("child_checkpoint")
            if isinstance(meta, dict) and isinstance(meta.get("child_checkpoint"), dict)
            else None
        )
        call_key = (ctx.deps.run_id or "", ctx.tool_call_id or "")
        if checkpoint is not None and call_key in child_turns_by_call_id:
            full_turns = child_turns_by_call_id[call_key]
            prior_responses = sum(
                1
                for step in (checkpoint.get("steps") or ())
                if isinstance(step, dict) and step.get("kind") == "response"
            )
            raw_child_turns = list(full_turns[prior_responses:])
        else:
            idx = child_turn_index["next"]
            child_turn_index["next"] += 1
            raw_child_turns = (
                list(scenario.child_turns[idx])
                if idx < len(scenario.child_turns)
                else []
            )
            if call_key[1]:
                child_turns_by_call_id[call_key] = list(raw_child_turns)

        def _on_child_request(messages: list[ModelMessage]) -> None:
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, ToolReturnPart):
                            rendered = part.model_response_str()
                            if rendered not in seen_child_tool_returns:
                                seen_child_tool_returns.append(rendered)

        child_model = ScriptedModel(
            _build_turns(raw_child_turns),
            on_request=_on_child_request,
        )
        return await run_subagent(
            ctx,
            description=description,
            prompt=prompt,
            agent_type=agent_type,
            agent_factory=_child_agent_factory,
            model_override=child_model,
            on_child_finished=child_reports.append,
        )

    def _bot_consult_agent_factory() -> Agent[RunDeps, str | DeferredToolRequests]:
        consult_agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
            ScriptedModel([]),
            name="bot_consult",
            deps_type=RunDeps,
            output_type=[str, DeferredToolRequests],
            retries=3,
            tools=[
                _recording(tool_fn, child_executed, scenario.tool_faults, child_counts)
                for tool_fn in BOT_CONSULT_TOOLS
            ],
            prepare_tools=hide_incognito_tools,
            capabilities=[ToolErrorRepair()],
            instructions=prompts.BOT_CONSULT,
        )
        consult_agent.instructions(_context_instructions)
        consult_agent.instructions(_mcp_directory_instructions)
        return consult_agent

    async def scenario_bot_consult_runner(
        ctx: RunContext[RunDeps],
        *,
        bot_name: str,
        prompt: str,
    ) -> AskBotResult:
        # Only consume a scripted turn set if target resolution and guards will
        # actually execute the bot (we check via run_bot_consult's model_override).
        idx_holder = {"consumed": False}

        def _make_bot_model() -> ScriptedModel:
            meta = getattr(ctx, "tool_call_metadata", None)
            checkpoint = (
                meta.get("child_checkpoint")
                if isinstance(meta, dict)
                and isinstance(meta.get("child_checkpoint"), dict)
                else None
            )
            call_key = (ctx.deps.run_id or "", ctx.tool_call_id or "")
            if checkpoint is not None and call_key in bot_turns_by_call_id:
                full_turns = bot_turns_by_call_id[call_key]
                prior_responses = sum(
                    1
                    for step in (checkpoint.get("steps") or ())
                    if isinstance(step, dict) and step.get("kind") == "response"
                )
                raw_turns = list(full_turns[prior_responses:])
            else:
                idx = bot_turn_index["next"]
                bot_turn_index["next"] += 1
                idx_holder["consumed"] = True
                raw_turns = (
                    list(scenario.bot_turns[idx])
                    if idx < len(scenario.bot_turns)
                    else []
                )
                if call_key[1]:
                    bot_turns_by_call_id[call_key] = list(raw_turns)

            def _on_bot_request(messages: list[ModelMessage]) -> None:
                for msg in messages:
                    if isinstance(msg, ModelRequest):
                        for part in msg.parts:
                            if isinstance(part, ToolReturnPart):
                                rendered = part.model_response_str()
                                if rendered not in seen_child_tool_returns:
                                    seen_child_tool_returns.append(rendered)
                bot_model_calls["total"] += 1
                if (
                    scenario.abort_after_bot_calls == bot_model_calls["total"]
                    and ctx.deps.abort_event is not None
                ):
                    ctx.deps.abort_event.set()

            return ScriptedModel(
                _build_turns(raw_turns),
                on_request=_on_bot_request,
                on_instructions=bot_consult_instructions.append,
            )

        # Peek whether target bot exists and guards pass before popping bot_turns.
        from src.workflow.child_approvals import resumed_checkpoint_bot_id

        resumed_bot_id = (
            resumed_checkpoint_bot_id(getattr(ctx, "tool_call_metadata", None))
            if getattr(ctx, "tool_call_approved", False)
            else None
        )
        target = (
            await bot_store.get_owned(resumed_bot_id, ctx.deps.resource_id or "")
            if resumed_bot_id
            else await bot_store.get_by_name(ctx.deps.resource_id or "", bot_name)
        )
        from src.tools.bots import next_bot_call_chain

        will_run = False
        if target is not None:
            next_chain, _, _ = next_bot_call_chain(
                caller_bot_id=ctx.deps.bot_id,
                call_chain=ctx.deps.bot_call_chain,
                target_bot_id=target.id,
            )
            will_run = next_chain is not None and not (
                ctx.deps.abort_event is not None and ctx.deps.abort_event.is_set()
            )
        bot_model = _make_bot_model() if will_run else ScriptedModel([])
        return await run_bot_consult(
            ctx,
            bot_name=bot_name,
            prompt=prompt,
            agent_factory=_bot_consult_agent_factory,
            model_override=bot_model,
            on_child_finished=child_reports.append,
        )

    bot_store = ScenarioBotStore(scenario.bots)
    handoff_store = ScenarioHandoffStore(
        initial_consecutive=scenario.initial_consecutive_handoffs
    )
    added_bot_batches: set[int] = set()

    memory_store = _ScenarioMemoryStore(scenario.memories)
    scoped_memories = [
        row for row in memory_store.rows if row.bot_id == scenario.bot_id
    ]
    _, effective_trigger = _effective_prompt_and_trigger(scenario)
    context_instructions = (
        build_chat_instructions(
            persona=scenario.persona,
            memories=[] if scenario.incognito else scoped_memories,
            bot_name=scenario.bot_name,
            goal_objective=scenario.goal_objective,
            goal_segment=1 if scenario.goal_objective is not None else None,
            client_capabilities=scenario.client_capabilities,
            trigger=effective_trigger,
        )
        if (
            scenario.persona
            or scenario.memories
            or scenario.bot_name
            or scenario.goal_objective
            or scenario.client_capabilities
            or scenario.scheduled_trigger is not None
        )
        else ""
    )
    verifier_idx = {"next": 0}

    async def scenario_goal_verifier(
        *,
        objective: str,
        summary: str,
        evidence: str,
        usage_collector: list[dict] | None = None,
    ) -> GoalVerification:
        idx = verifier_idx["next"]
        verifier_idx["next"] += 1
        if usage_collector is not None:
            usage_collector.append(
                {
                    "agent": "goal_verifier",
                    "model": "fake-small-model",
                    "requests": 1,
                    "toolCalls": 0,
                    "tokens": {"input": 20, "output": 10},
                    "costUsd": 0.0001,
                }
            )
        if idx < len(scenario.goal_verifier_results):
            item = scenario.goal_verifier_results[idx]
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            return GoalVerification(
                verified=bool(item.get("verified", False)),
                missing=[str(m) for m in item.get("missing", [])],
            )
        return GoalVerification(verified=True, missing=[])

    todo_store = _ScenarioTodoStore(
        "scenario-thread", scenario.initial_todos, scenario.todo_store_faults
    )
    agent: Agent[Any, str | BinaryImage | DeferredToolRequests] = Agent(
        ScriptedModel([]),
        deps_type=RunDeps,
        output_type=[str, BinaryImage, DeferredToolRequests],
        retries=3,
        tools=[
            _recording(calculate, executed, scenario.tool_faults, counts),
            _recording(get_current_datetime, executed, scenario.tool_faults, counts),
            _recording(question, executed, scenario.tool_faults, counts),
            _recording(ui_prompt, executed, scenario.tool_faults, counts),
            _recording(task, executed, scenario.tool_faults, counts),
            _recording(memory, executed, scenario.tool_faults, counts),
            _recording(search_chats, executed, scenario.tool_faults, counts),
            _recording(get_chat_message, executed, scenario.tool_faults, counts),
            _recording(read_tool_output, executed, scenario.tool_faults, counts),
            _recording(todo_write, executed, scenario.tool_faults, counts),
            _recording(todo_read, executed, scenario.tool_faults, counts),
            _recording(artifact_create, executed, scenario.tool_faults, counts),
            _recording(artifact_update, executed, scenario.tool_faults, counts),
            _recording(artifact_read, executed, scenario.tool_faults, counts),
            _recording(create_file, executed, scenario.tool_faults, counts),
            _recording(list_bots, executed, scenario.tool_faults, counts),
            _recording(ask_bot, executed, scenario.tool_faults, counts),
            _recording(hand_off_to_bot, executed, scenario.tool_faults, counts),
            _recording(goal_complete, executed, scenario.tool_faults, counts),
            _recording(routine, executed, scenario.tool_faults, counts),
            _recording(schedule_follow_up, executed, scenario.tool_faults, counts),
            _recording(generic_http_fetch, executed, scenario.tool_faults, counts),
            _recording(retrieve_attachment, executed, scenario.tool_faults, counts),
            _recording(mcp_search_tools, executed, scenario.tool_faults, counts),
            _recording(mcp_call_tool, executed, scenario.tool_faults, counts),
        ],
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
    )
    agent.instructions(_context_instructions)
    agent.instructions(_mcp_directory_instructions)

    calls = {"total": 0}
    seen_interrupted: list[str] = []
    seen_interrupted_ids: set[str] = set()
    seen_tool_returns: list[str] = []
    seen_tool_return_entries: list[dict[str, str]] = []
    seen_tool_return_ids: set[str] = set()
    seen_instructions: list[str] = []
    seen_tool_descriptions: dict[str, list[str]] = {}
    seen_last_user_prompts: list[str] = []
    current: dict[str, WorkflowDeps] = {}
    snapshot: dict[str, list[ModelMessage]] = {"stored": []}

    async def persist_steps(messages: list[ModelMessage]) -> None:
        snapshot["stored"] = list(messages)

    def model_for(model_turns: list[ScriptedTurn]) -> ScriptedModel:
        def on_request(messages: list[ModelMessage]) -> None:
            calls["total"] += 1
            for batch_idx, batch in enumerate(scenario.add_bots_before_call):
                if (
                    batch_idx not in added_bot_batches
                    and int(batch.get("call", 0)) == calls["total"]
                ):
                    added_bot_batches.add(batch_idx)
                    bot_store.add_bots(list(batch.get("bots", [])))
            for call_id, tool_name in _interrupted_return_entries(messages):
                if call_id not in seen_interrupted_ids:
                    seen_interrupted_ids.add(call_id)
                    seen_interrupted.append(tool_name)
            last_user_prompt = ""
            for message in reversed(messages):
                if not isinstance(message, ModelRequest):
                    continue
                user_texts = [
                    part.content
                    if isinstance(part.content, str)
                    else "\n".join(
                        item for item in part.content if isinstance(item, str)
                    )
                    for part in message.parts
                    if isinstance(part, UserPromptPart)
                ]
                if user_texts:
                    last_user_prompt = "\n".join(user_texts)
                    break
            seen_last_user_prompts.append(last_user_prompt)
            part_seq: list[str] = []
            for message in messages:
                if isinstance(message, ModelRequest):
                    for part in message.parts:
                        if isinstance(part, UserPromptPart):
                            part_seq.append("user")
                            if (
                                not isinstance(part.content, str)
                                and isinstance(part.content, Sequence)
                                and any(
                                    isinstance(item, BinaryContent)
                                    for item in part.content
                                )
                            ):
                                run.request_has_binary = True
                        elif isinstance(part, ToolReturnPart):
                            part_seq.append("tool")
                        elif isinstance(part, RetryPromptPart):
                            part_seq.append("retry")
                elif isinstance(message, ModelResponse):
                    has_calls = any(isinstance(p, ToolCallPart) for p in message.parts)
                    part_seq.append(
                        "assistant-tool-calls" if has_calls else "assistant-text"
                    )
            run.request_part_sequence.append(part_seq)
            for message in messages:
                if not isinstance(message, ModelRequest):
                    continue
                for part in message.parts:
                    if (
                        isinstance(part, ToolReturnPart)
                        and part.tool_call_id not in seen_tool_return_ids
                    ):
                        seen_tool_return_ids.add(part.tool_call_id)
                        rendered = part.model_response_str()
                        seen_tool_returns.append(rendered)
                        seen_tool_return_entries.append(
                            {"tool": part.tool_name, "content": rendered}
                        )
            if scenario.abort_after_calls == calls["total"]:
                current["deps"].abort_event.set()

        def on_tool_defs(tool_defs: list[Any]) -> None:
            for td in tool_defs:
                seen_tool_descriptions.setdefault(str(td.name), []).append(
                    str(td.description or "")
                )

        return ScriptedModel(
            model_turns,
            on_request=on_request,
            on_instructions=seen_instructions.append,
            on_tool_defs=on_tool_defs,
        )

    raw_history = _build_history(scenario.history)
    raw_resume_messages = _build_history(scenario.resume_messages)
    result: StepLoopResult | None = None
    error: str | None = None

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch("src.tools.memory.UserMemoryRepository", memory_store)
        )
        stack.enter_context(
            patch("src.workflow.bot_consult.UserMemoryRepository", memory_store)
        )
        stack.enter_context(patch("src.tools.bots.BotRepository", bot_store))
        stack.enter_context(
            patch("src.workflow.bot_consult.BotRepository", bot_store)
        )
        routine_store = ScenarioRoutineStore(
            scenario.initial_routines,
            default_user_id="scenario-user",
            default_bot_id=scenario.bot_id or "scenario-bot",
            default_chat_id=f"chat-{scenario.bot_id or 'scenario-bot'}",
            max_routines=scenario.routine_limit,
        )

        async def _noop_defer_routine(*_args: Any, **_kwargs: Any) -> bool:
            return True

        async def _scenario_bot_chat_state(
            bot_id: str, _user_id: str
        ) -> SimpleNamespace:
            return SimpleNamespace(chat_id=f"chat-{bot_id}")

        stack.enter_context(
            patch("src.tools.routines.RoutineRepository", routine_store)
        )
        if scenario.follow_up_limit is not None:
            from src.domain.scheduled_job.models import ScheduledJobLimitError

            _follow_up_ids: set[str] = set()
            _follow_up_cap = scenario.follow_up_limit

            class _ScenarioFollowUpRepo:
                @staticmethod
                async def create(**kwargs: Any) -> bool:
                    jid = str(kwargs["job_id"])
                    if jid in _follow_up_ids:
                        return False
                    if len(_follow_up_ids) >= _follow_up_cap:
                        raise ScheduledJobLimitError(
                            f"Maximum of {_follow_up_cap} pending follow-ups per chat reached."
                        )
                    _follow_up_ids.add(jid)
                    return True

                @staticmethod
                async def delete_by_job_id(job_id: str) -> None:
                    _follow_up_ids.discard(job_id)

            async def _noop_defer_follow_up(*_args: Any, **_kwargs: Any) -> None:
                return None

            stack.enter_context(
                patch(
                    "src.tools.schedule_follow_up.ScheduledJobRepository",
                    _ScenarioFollowUpRepo,
                )
            )
            stack.enter_context(
                patch(
                    "src.tools.schedule_follow_up.defer_follow_up",
                    _noop_defer_follow_up,
                )
            )
        http_mod = importlib.import_module("src.tools.generic_http_fetch")
        http_allowlist_mod = importlib.import_module("src.tools.http_allowlist")
        if scenario.http_max_response_bytes is not None:
            stack.enter_context(
                patch.object(
                    http_mod, "MAX_RESPONSE_BYTES", scenario.http_max_response_bytes
                )
            )
        attachment_mod = importlib.import_module("src.tools.retrieve_attachment")
        scenario_http = dict(scenario.http_responses)
        if scenario_http:
            from urllib.parse import urlparse

            allowed = frozenset(
                host
                for url in scenario_http
                if (host := urlparse(url).hostname) is not None
            )
            stack.enter_context(
                patch.object(http_allowlist_mod, "ALLOWED_HOSTS", allowed)
            )
            stack.enter_context(patch.object(http_mod, "ALLOWED_HOSTS", allowed))

        def _scenario_http_handler(request: httpx.Request) -> httpx.Response:
            spec = scenario_http.get(str(request.url))
            if spec is None:
                return httpx.Response(
                    404,
                    headers={"content-type": "text/plain"},
                    text="not found",
                    request=request,
                )
            if isinstance(spec, dict):
                status = int(spec.get("status", 200))
                content_type = str(spec.get("content_type", "text/plain"))
                body = spec.get("body", "")
                if isinstance(body, (dict, list)):
                    return httpx.Response(
                        status,
                        headers={"content-type": "application/json"},
                        json=body,
                        request=request,
                    )
                return httpx.Response(
                    status,
                    headers={"content-type": content_type},
                    text=str(body),
                    request=request,
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                text=str(spec),
                request=request,
            )

        stack.enter_context(
            patch.object(
                http_mod,
                "AllowlistTransport",
                return_value=httpx.MockTransport(_scenario_http_handler),
            )
        )
        if scenario.follow_up_limit is None:
            follow_up_store = ScenarioFollowUpStore(
                scenario.initial_follow_ups,
                default_user_id="scenario-user",
                default_chat_id="scenario-thread",
            )

            async def _noop_defer_follow_up(*_args: Any, **_kwargs: Any) -> None:
                return None

            stack.enter_context(
                patch(
                    "src.tools.schedule_follow_up.ScheduledJobRepository",
                    follow_up_store,
                )
            )
            stack.enter_context(
                patch(
                    "src.tools.schedule_follow_up.defer_follow_up",
                    _noop_defer_follow_up,
                )
            )
        bot_names_by_id = {
            str(b["id"]): str(b["name"])
            for b in scenario.bots
            if b.get("id") and b.get("name")
        }
        if scenario.bot_id and scenario.bot_name:
            bot_names_by_id.setdefault(scenario.bot_id, scenario.bot_name)
        artifact_store = ScenarioArtifactStore(
            scenario.initial_artifacts,
            default_user_id="scenario-user",
            default_chat_id="scenario-thread",
            bot_names_by_id=bot_names_by_id,
        )
        stack.enter_context(
            patch("src.tools.artifact.ArtifactRepository", artifact_store)
        )
        stack.enter_context(
            patch(
                "src.tools.routines.BotRepository.get_with_chat_state",
                side_effect=_scenario_bot_chat_state,
            )
        )
        stack.enter_context(
            patch("src.tools.routines.try_defer_routine", _noop_defer_routine)
        )
        stack.enter_context(
            patch(
                "src.tools.search_chats.MessageRepository.search_chats",
                side_effect=_scenario_search_chats(scenario.searchable_chats),
            )
        )
        stack.enter_context(
            patch(
                "src.tools.get_chat_message.MessageRepository.get_readable_message_for_tool",
                side_effect=_scenario_get_chat_message(scenario.searchable_chats),
            )
        )
        stack.enter_context(
            patch.object(TodoRepository, "list_for_chat", todo_store.list_for_chat)
        )
        stack.enter_context(
            patch.object(
                TodoRepository, "replace_for_chat", todo_store.replace_for_chat
            )
        )
        stack.enter_context(
            patch.object(TodoRepository, "clear_for_chat", todo_store.clear_for_chat)
        )
        stack.enter_context(
            patch.object(
                TodoRepository,
                "reset_in_progress_for_chat",
                todo_store.reset_in_progress_for_chat,
            )
        )
        if scenario.memory_limit is not None:
            stack.enter_context(
                patch("src.tools.memory.MAX_MEMORIES_PER_USER", scenario.memory_limit)
            )
        compaction_summary = (
            scenario.compaction_summary
            if scenario.compaction_summary is not None
            else "Compacted conversation summary."
        )

        def _scenario_compaction_agent() -> Agent[None, str]:
            return Agent(
                ScriptedModel([ScriptedTurn(text=compaction_summary)]),
                name="compaction",
            )

        stack.enter_context(
            patch(
                "src.workflow.compaction.compaction_agent",
                side_effect=_scenario_compaction_agent,
            )
        )
        retrieval_models_used: list[str] = []
        retrieval_out_idx = {"next": 0}

        class _ScenarioAttachmentStorage:
            async def get(self, key: str, *, max_bytes: int | None = None) -> bytes:
                if key not in scenario.attachments:
                    raise FileNotFoundError(key)
                spec = scenario.attachments[key]
                if isinstance(spec, dict):
                    if "base64" in spec:
                        import base64 as _b64

                        data = _b64.b64decode(str(spec["base64"]))
                    elif "docx_paragraphs" in spec:
                        import io as _io
                        import zipfile as _zipfile
                        from xml.sax.saxutils import escape as _xml_escape

                        w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                        paras = "".join(
                            f"<w:p><w:r><w:t>{_xml_escape(str(p))}</w:t></w:r></w:p>"
                            for p in spec["docx_paragraphs"]
                        )
                        body_xml = f'<w:document xmlns:w="{w_ns}"><w:body>{paras}</w:body></w:document>'
                        buf = _io.BytesIO()
                        with _zipfile.ZipFile(buf, "w") as zf:
                            zf.writestr("word/document.xml", body_xml)
                        data = buf.getvalue()
                    else:
                        data = str(spec.get("text", "")).encode("utf-8")
                else:
                    data = spec.encode("utf-8")
                if max_bytes is not None and len(data) > max_bytes:
                    raise ValueError("object too large")
                return data

            async def sign(self, key: str, **_kwargs: Any) -> str:
                if key not in scenario.attachments:
                    raise FileNotFoundError(key)
                return f"https://s3.scenario.local/{key}"

        async def _scenario_key_readable(
            key: str, *, chat_id: str | None = None
        ) -> bool:
            _ = chat_id
            return key in scenario.attachments

        async def _scenario_file_metadata(
            key: str, *, chat_id: str | None = None
        ) -> tuple[str | None, str | None] | None:
            _ = chat_id
            spec = scenario.attachments.get(key)
            if spec is None:
                return None
            if isinstance(spec, dict):
                return (spec.get("filename"), spec.get("media_type"))
            return (key.rsplit("/", 1)[-1], None)

        async def _noop_reasoning_settings(
            *_args: Any, **_kwargs: Any
        ) -> None:
            return None

        def _scenario_retrieval_agent(
            model_name: str | None = None,
        ) -> Agent[None, str]:
            from src.core.chat_model import retrieval_model as _default_rm

            resolved = model_name or _default_rm()
            retrieval_models_used.append(resolved)
            idx = retrieval_out_idx["next"]
            retrieval_out_idx["next"] += 1
            if idx < len(scenario.retrieval_outputs):
                text_out = scenario.retrieval_outputs[idx]
            elif scenario.attachment_extraction_output is not None:
                text_out = scenario.attachment_extraction_output
            else:
                text_out = "Extracted attachment summary."
            return Agent(
                ScriptedModel([ScriptedTurn(text=text_out)]),
                name="retrieve_attachment",
            )

        spill_objects: dict[str, bytes] = {}
        spill_file_rows: dict[uuid.UUID, dict[str, Any]] = {}
        spill_persistence_calls = {"count": 0}

        class _ScenarioSpillStorage:
            async def put(
                self,
                key: str,
                body: bytes,
                *,
                content_type: str,
                content_disposition: str | None = None,
            ) -> None:
                spill_persistence_calls["count"] += 1
                spill_objects[key] = body

            async def get(self, key: str, *, max_bytes: int) -> bytes:
                spill_persistence_calls["count"] += 1
                if key not in spill_objects:
                    raise FileNotFoundError(key)
                data = spill_objects[key]
                if len(data) > max_bytes:
                    raise ValueError("object exceeds max_bytes")
                return data

        async def _scenario_spill_create(**kwargs: Any) -> uuid.UUID:
            spill_persistence_calls["count"] += 1
            row_id = uuid.uuid4()
            spill_file_rows[row_id] = dict(kwargs)
            return row_id

        async def _scenario_spill_attach(
            file_id: uuid.UUID,
            *,
            chat_id: str | None = None,
            message_id: str | None = None,
        ) -> None:
            spill_persistence_calls["count"] += 1
            if file_id in spill_file_rows and chat_id is not None:
                spill_file_rows[file_id]["chat_id"] = chat_id

        async def _scenario_spill_has_key(
            s3_key: str, *, chat_id: str | None = None
        ) -> bool:
            spill_persistence_calls["count"] += 1
            return any(
                row.get("s3_key") == s3_key
                and (chat_id is None or row.get("chat_id") == chat_id)
                for row in spill_file_rows.values()
            )

        async def _scenario_spill_find_key(
            *, chat_id: str, tool_call_id: str
        ) -> str | None:
            spill_persistence_calls["count"] += 1
            target_filename = f"tool-output:{tool_call_id}"
            for row in reversed(list(spill_file_rows.values())):
                if (
                    row.get("chat_id") == chat_id
                    and row.get("filename") == target_filename
                ):
                    return str(row.get("s3_key"))
            return None

        async def _scenario_find_tool_return(
            *, chat_id: str, tool_call_id: str
        ) -> tuple[str | None, Any] | None:
            spill_persistence_calls["count"] += 1
            return None

        stack.enter_context(
            patch(
                "src.core.tool_output_spill.get_storage",
                return_value=_ScenarioSpillStorage(),
            )
        )
        stack.enter_context(
            patch(
                "src.core.tool_output_spill.FileRepository.create",
                side_effect=_scenario_spill_create,
            )
        )
        stack.enter_context(
            patch(
                "src.core.tool_output_spill.FileRepository.attach",
                side_effect=_scenario_spill_attach,
            )
        )
        stack.enter_context(
            patch(
                "src.core.tool_output_spill.FileRepository.has_key",
                side_effect=_scenario_spill_has_key,
            )
        )
        stack.enter_context(
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                side_effect=_scenario_spill_find_key,
            )
        )
        stack.enter_context(
            patch(
                "src.core.tool_output_spill.MessageRepository.find_tool_return_in_chat",
                side_effect=_scenario_find_tool_return,
            )
        )

        generated_file_put_calls = {"count": 0}
        generated_file_rows: dict[str, dict[str, Any]] = {}

        class _ScenarioGeneratedStorage:
            def __init__(self) -> None:
                self.objects: dict[str, bytes] = {}

            async def put(
                self,
                key: str,
                data: bytes,
                *,
                content_type: str,
                content_disposition: str | None = None,
            ) -> None:
                generated_file_put_calls["count"] += 1
                for fault in scenario.generated_file_faults:
                    if int(fault.get("call", 1)) == generated_file_put_calls["count"]:
                        raise RuntimeError(
                            str(fault.get("error", "storage upload failed"))
                        )
                self.objects[key] = data
                generated_file_rows.setdefault(key, {})["size"] = len(data)
                generated_file_rows[key]["content_type"] = content_type
                generated_file_rows[key]["content_disposition"] = content_disposition

        class _ScenarioFileRepository:
            @classmethod
            async def create(cls, **kwargs: Any) -> str:
                row_id = f"file-row-{len(generated_file_rows) + 1}"
                generated_file_rows[kwargs["s3_key"]] = {"id": row_id, **kwargs}
                return row_id

            @classmethod
            async def attach(
                cls,
                row_id: str,
                *,
                chat_id: str | None = None,
                message_id: str | None = None,
            ) -> None:
                for meta in generated_file_rows.values():
                    if meta.get("id") == row_id:
                        meta["chat_id"] = chat_id
                        meta["message_id"] = message_id

        if scenario.max_generated_file_bytes is not None:
            stack.enter_context(
                patch(
                    "src.core.generated_files.get_max_generated_file_bytes",
                    return_value=scenario.max_generated_file_bytes,
                )
            )
        stack.enter_context(
            patch(
                "src.core.generated_files.get_storage",
                return_value=_ScenarioGeneratedStorage(),
            )
        )
        stack.enter_context(
            patch(
                "src.core.generated_files.FileRepository",
                _ScenarioFileRepository,
            )
        )
        stack.enter_context(
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_ScenarioAttachmentStorage(),
            )
        )
        stack.enter_context(
            patch(
                "src.tools.retrieve_attachment.key_is_readable",
                side_effect=_scenario_key_readable,
            )
        )
        stack.enter_context(
            patch(
                "src.tools.retrieve_attachment.readable_file_metadata",
                side_effect=_scenario_file_metadata,
            )
        )
        stack.enter_context(
            patch(
                "src.workflow.multimodal_inputs.get_storage",
                return_value=_ScenarioAttachmentStorage(),
            )
        )
        stack.enter_context(
            patch(
                "src.workflow.multimodal_inputs.key_is_readable",
                side_effect=_scenario_key_readable,
            )
        )
        stack.enter_context(
            patch(
                "src.workflow.multimodal_inputs.readable_file_metadata",
                side_effect=_scenario_file_metadata,
            )
        )
        stack.enter_context(
            patch(
                "src.tools.retrieve_attachment.resolve_reasoning_model_settings",
                side_effect=_noop_reasoning_settings,
            )
        )
        stack.enter_context(
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                side_effect=_scenario_retrieval_agent,
            )
        )
        if scenario.attachment_verbatim_limit is not None:
            stack.enter_context(
                patch.object(
                    attachment_mod,
                    "_VERBATIM_TEXT_CHARS",
                    scenario.attachment_verbatim_limit,
                )
            )
        async def _reconcile_cutoff_artifacts(
            messages_to_check: Sequence[ModelMessage],
            *,
            collector: list[dict[str, Any]],
            emit_to_queue: bool,
        ) -> dict[str, Any]:
            keys_by_call = cutoff_artifact_idempotency_keys(
                messages_to_check, run_id=run.run_id
            )
            if not keys_by_call:
                return {}
            committed_map = await artifact_store.get_by_idempotency_keys(
                list(keys_by_call.values()),
                "scenario-user",
                incognito=scenario.incognito,
            )
            reconciled: dict[str, Any] = {}
            for call_id, idem_key in keys_by_call.items():
                committed = committed_map.get(idem_key)
                if committed is None:
                    continue
                return_payload, ui_part = reconciled_artifact_mutation(
                    committed, fallback_bot_name=scenario.bot_name
                )
                reconciled[call_id] = return_payload
                record_data_part(collector, ui_part)
                if emit_to_queue:
                    await emit_artifact(
                        queue,
                        artifact_id=committed.artifact_id,
                        title=committed.title,
                        kind=committed.kind,
                        version=committed.version,
                        language=committed.language,
                        summary=committed.summary,
                        bot_id=committed.bot_id,
                        bot_name=committed.bot_name or scenario.bot_name,
                    )
            return reconciled

        if scenario.resume and (raw_history or raw_resume_messages):
            if scenario.run_compacted:
                base_history = prepare_chat_history(
                    raw_history,
                    resume=True,
                    run_compacted=True,
                )
                plan_input = raw_resume_messages or base_history
                existing_steps = (
                    list(raw_resume_messages[1:])
                    if raw_resume_messages
                    else list(base_history[1:])
                )
            elif raw_resume_messages:
                prepared_prior = prepare_chat_history(
                    raw_history,
                    resume=True,
                    run_compacted=False,
                )
                plan_input = raw_resume_messages
                base_history = [*prepared_prior, *raw_resume_messages]
                existing_steps = list(raw_resume_messages[1:])
            else:
                plan_input = raw_history
                base_history = list(raw_history)
                existing_steps = list(raw_history[1:])

            resumed_data_parts: list[dict[str, Any]] = []
            reconciled_returns = await _reconcile_cutoff_artifacts(
                plan_input,
                collector=resumed_data_parts,
                emit_to_queue=True,
            )
            plan = plan_resume(
                plan_input,
                tool_metadata=merged_tool_metadata or None,
                reconciled_tool_returns=reconciled_returns or None,
            )
            run.resumed = True
            if plan.mcp_ask_requests:
                run.status = RUN_WAITING_INPUT
                run.pending_request_kinds = [req.kind for req in plan.mcp_ask_requests]
                run.pending_request_tools = [
                    req.tool_name for req in plan.mcp_ask_requests
                ]
            elif plan.already_completed:
                run.status = COMPLETED
                run.stop_reason = STOP_END_TURN
            else:
                stored = list(base_history)
                existing = list(existing_steps)
                if plan.interrupted_request is not None:
                    stored.append(plan.interrupted_request)
                    existing.append(plan.interrupted_request)
                deps = _deps(
                    scenario,
                    run,
                    queue=queue,
                    final_text=final_text,
                    final_reasoning=final_reasoning,
                    usage=usage,
                    tool_calls=tool_calls_from_messages(stored),
                    persist_steps=persist_steps,
                    history=stored,
                    existing=existing,
                    resuming=True,
                    context_instructions=context_instructions,
                    toolsets=mcp_toolsets, mcp_registry=mcp_registry,
                    subagent_runner=scenario_subagent_runner,
                    bot_consult_runner=scenario_bot_consult_runner,
                    enqueue_bot_handoff=handoff_store.enqueue_bot_handoff,
                    goal_verifier=scenario_goal_verifier,
                    data_parts=resumed_data_parts,
                )
                current["deps"] = deps
                result, error = await _run_pass(
                    agent, model_for(turns), deps, lambda: snapshot["stored"]
                )
        else:
            initial_history = (
                prepare_chat_history(
                    raw_history,
                    resume=False,
                    run_compacted=scenario.run_compacted,
                )
                if raw_history
                else []
            )
            deps = _deps(
                scenario,
                run,
                queue=queue,
                final_text=final_text,
                final_reasoning=final_reasoning,
                usage=usage,
                tool_calls=tool_calls,
                persist_steps=persist_steps,
                history=initial_history,
                existing=[],
                resuming=False,
                context_instructions=context_instructions,
                toolsets=mcp_toolsets, mcp_registry=mcp_registry,
                subagent_runner=scenario_subagent_runner,
                bot_consult_runner=scenario_bot_consult_runner,
                enqueue_bot_handoff=handoff_store.enqueue_bot_handoff,
                goal_verifier=scenario_goal_verifier,
            )
            current["deps"] = deps
            if scenario.queue_slot is not None:
                result, error = await _run_pass_with_queue_slot(
                    scenario.queue_slot,
                    agent,
                    model_for(turns),
                    deps,
                    lambda: snapshot["stored"],
                )
            else:
                result, error = await _run_pass(
                    agent, model_for(turns), deps, lambda: snapshot["stored"]
                )
            run.interrupted_status = result.status if result else None
            run.interrupted_stop_reason = result.stop_reason if result else None
            run.interrupted_error = error
            run.persisted_kinds = [message.kind for message in snapshot["stored"]]

            if (
                scenario.answers
                and error is None
                and result is not None
                and result.status == RUN_WAITING_INPUT
                and result.pending_requests
            ):
                remaining_answers = list(scenario.answers)
                all_answered_records: list[Any] = []
                while (
                    remaining_answers
                    and error is None
                    and result is not None
                    and result.status == RUN_WAITING_INPUT
                    and result.pending_requests
                ):
                    stored = list(snapshot["stored"])
                    run.pending_request_kinds = [
                        req.kind for req in result.pending_requests
                    ]
                    run.pending_request_tools = [
                        req.tool_name for req in result.pending_requests
                    ]
                    run.all_pending_request_tools.extend(run.pending_request_tools)
                    round_records: list[Any] = []
                    invalid_error: str | None = None
                    if (
                        len(remaining_answers) == 1
                        and isinstance(remaining_answers[0], dict)
                        and remaining_answers[0].get("via") == "message"
                        and all(
                            req.kind == REQUEST_KIND_PERMISSION
                            for req in result.pending_requests
                        )
                    ):
                        msg_text = str(
                            remaining_answers[0].get("text") or ""
                        ).strip()
                        remaining_answers = []
                        if not msg_text:
                            invalid_error = "Answer text must be a non-empty string"
                        else:
                            call_names: dict[str, str] = {}
                            for msg in stored:
                                if isinstance(msg, ModelResponse):
                                    for part in msg.parts:
                                        if (
                                            isinstance(part, ToolCallPart)
                                            and part.tool_call_id
                                        ):
                                            call_names[part.tool_call_id] = (
                                                part.tool_name
                                            )
                            denial_parts = [
                                ToolReturnPart(
                                    tool_name=call_names.get(
                                        req.tool_call_id, req.tool_name
                                    ),
                                    content=(
                                        f"The user denied permission to run {req.tool_name}: "
                                        "User sent a new message instead"
                                    ),
                                    tool_call_id=req.tool_call_id,
                                )
                                for req in result.pending_requests
                            ]
                            stored.append(ModelRequest(parts=denial_parts))
                            stored.append(
                                ModelRequest(parts=[UserPromptPart(content=msg_text)])
                            )
                            snapshot["stored"] = list(stored)
                    for req in result.pending_requests:
                        if any(
                            r.tool_call_id == req.tool_call_id
                            for r in round_records
                        ):
                            continue
                        if not remaining_answers:
                            break
                        raw_answer = remaining_answers.pop(0)
                        if (
                            req.kind == REQUEST_KIND_QUESTION
                            and isinstance(raw_answer, dict)
                            and raw_answer.get("via") == "message"
                        ):
                            msg_text = str(raw_answer.get("text") or "").strip()
                            if not msg_text:
                                invalid_error = (
                                    "Answer text must be a non-empty string"
                                )
                                break
                            stored.append(
                                ModelRequest(
                                    parts=[
                                        ToolReturnPart(
                                            tool_name=req.tool_name,
                                            content=f"The user replied instead: {msg_text}",
                                            tool_call_id=req.tool_call_id,
                                        )
                                    ]
                                )
                            )
                            stored.append(
                                ModelRequest(parts=[UserPromptPart(content=msg_text)])
                            )
                            snapshot["stored"] = list(stored)
                            continue
                        try:
                            if req.kind == REQUEST_KIND_PERMISSION:
                                normalized = normalize_permission_answer(raw_answer)
                            else:
                                normalized = normalize_question_answer(
                                    req.payload, raw_answer
                                )
                        except ValueError as exc:
                            invalid_error = str(exc)
                            break
                        round_records.append(
                            SimpleNamespace(
                                kind=req.kind,
                                tool_call_id=req.tool_call_id,
                                payload=req.payload,
                                checkpoint=getattr(req, "checkpoint", None),
                                answer=normalized,
                            )
                        )
                        if (
                            req.kind == REQUEST_KIND_PERMISSION
                            and normalized.get("approved") is True
                            and normalized.get("scope") in ("chat", "bot", "server")
                        ):
                            raw_sid = (
                                req.payload.get("serverId")
                                if isinstance(req.payload, dict)
                                else None
                            )
                            if isinstance(raw_sid, str) and raw_sid:
                                scope_val = normalized.get("scope")
                                payload_bot_id = (
                                    req.payload.get("botId")
                                    if isinstance(req.payload, dict)
                                    and isinstance(req.payload.get("botId"), str)
                                    else None
                                )
                                target_bot_id = payload_bot_id or scenario.bot_id
                                if scope_val == "chat":
                                    chat_trusted_server_ids.add(raw_sid)
                                elif scope_val == "bot":
                                    if target_bot_id and not scenario.incognito:
                                        for b_row in bot_store.rows:
                                            if (
                                                b_row.id == target_bot_id
                                                and raw_sid
                                                not in b_row.approved_mcp_server_ids
                                            ):
                                                b_row.approved_mcp_server_ids.append(
                                                    raw_sid
                                                )
                                    else:
                                        chat_trusted_server_ids.add(raw_sid)
                                trust_parent_toolset = scope_val in (
                                    "chat",
                                    "server",
                                ) or (
                                    scope_val == "bot"
                                    and (
                                        target_bot_id is None
                                        or target_bot_id == scenario.bot_id
                                    )
                                )
                                all_toolsets = list(mcp_toolsets)
                                if mcp_registry is not None:
                                    for entry in mcp_registry.tools:
                                        if entry.toolset is not None:
                                            all_toolsets.append(entry.toolset)
                                for ts in all_toolsets:
                                    if (
                                        isinstance(ts, ResilientMcpToolset)
                                        and ts.server_id == raw_sid
                                    ):
                                        if scope_val == "server" and not scenario.incognito:
                                            ts.approval_policy = "allow"
                                        if trust_parent_toolset:
                                            ts.trusted_server_ids = (
                                                ts.trusted_server_ids | {raw_sid}
                                            )
                                answered_call_ids = {
                                    r.tool_call_id for r in round_records
                                }
                                for sibling in result.pending_requests:
                                    if (
                                        sibling.tool_call_id in answered_call_ids
                                        or sibling.kind != REQUEST_KIND_PERMISSION
                                    ):
                                        continue
                                    sib_payload = (
                                        sibling.payload
                                        if isinstance(sibling.payload, dict)
                                        else {}
                                    )
                                    sib_bot_id = (
                                        sib_payload.get("botId")
                                        if isinstance(sib_payload.get("botId"), str)
                                        else scenario.bot_id
                                    )
                                    same_scope_target = (
                                        scope_val in ("chat", "server")
                                        or (target_bot_id is None)
                                        or sib_bot_id == target_bot_id
                                    )
                                    if (
                                        sib_payload.get("reason")
                                        == "mcp_tool_approval"
                                        and sib_payload.get("serverId") == raw_sid
                                        and same_scope_target
                                    ):
                                        round_records.append(
                                            SimpleNamespace(
                                                kind=sibling.kind,
                                                tool_call_id=sibling.tool_call_id,
                                                payload=sibling.payload,
                                                checkpoint=getattr(
                                                    sibling, "checkpoint", None
                                                ),
                                                answer=dict(normalized),
                                            )
                                        )
                    if invalid_error is not None:
                        run.answer_outcome = "invalid_answer"
                        run.answer_error = invalid_error
                        break
                    all_answered_records.extend(round_records)
                    run.answer_outcome = "resumed"
                    responses = sum(
                        isinstance(message, ModelResponse) for message in stored
                    )
                    resumed_turns = list(turns[responses:])
                    resolved_ids = {
                        part.tool_call_id
                        for msg in stored
                        if isinstance(msg, ModelRequest)
                        for part in msg.parts
                        if isinstance(part, ToolReturnPart) and part.tool_call_id
                    }
                    deferred_results = build_deferred_tool_results(
                        all_answered_records, resolved_ids
                    )
                    effective_parent_trusted: set[str] = set(chat_trusted_server_ids)
                    if scenario.bot_id is not None:
                        for b_row in bot_store.rows:
                            if b_row.id == scenario.bot_id:
                                effective_parent_trusted.update(
                                    b_row.approved_mcp_server_ids
                                )
                    deps = _deps(
                        scenario,
                        run,
                        queue=queue,
                        final_text=final_text,
                        final_reasoning=final_reasoning,
                        usage=usage,
                        tool_calls=tool_calls_from_messages(stored),
                        persist_steps=persist_steps,
                        history=stored,
                        existing=stored[1:],
                        resuming=True,
                        context_instructions=context_instructions,
                        deferred_tool_results=deferred_results,
                        toolsets=mcp_toolsets,
                        mcp_registry=mcp_registry,
                        subagent_runner=scenario_subagent_runner,
                        bot_consult_runner=scenario_bot_consult_runner,
                        enqueue_bot_handoff=handoff_store.enqueue_bot_handoff,
                        goal_verifier=scenario_goal_verifier,
                        trusted_mcp_server_ids=(
                            frozenset(effective_parent_trusted)
                            if effective_parent_trusted
                            else None
                        ),
                    )
                    current["deps"] = deps
                    run.resumed = True
                    result, error = await _run_pass(
                        agent,
                        model_for(resumed_turns),
                        deps,
                        lambda: snapshot["stored"],
                    )
            elif scenario.resume and (error is not None or result.status != COMPLETED):
                stored = list(snapshot["stored"])
                if not stored:
                    raise ValueError(
                        f"{scenario.label}: nothing was stored, so there is nothing to resume"
                    )
                resumed_data_parts = []
                for step_msg in stored[1:]:
                    meta = getattr(step_msg, "metadata", None)
                    if isinstance(meta, dict):
                        for part in meta.get("dataParts") or ():
                            if isinstance(part, dict):
                                record_data_part(resumed_data_parts, part)
                reconciled_returns = await _reconcile_cutoff_artifacts(
                    stored,
                    collector=resumed_data_parts,
                    emit_to_queue=False,
                )
                plan = plan_resume(
                    stored,
                    tool_metadata=merged_tool_metadata or None,
                    reconciled_tool_returns=reconciled_returns or None,
                )
                if plan.already_completed or plan.mcp_ask_requests:
                    raise ValueError(
                        f"{scenario.label}: resume scenarios cover interrupted tool turns only"
                    )
                responses = sum(
                    isinstance(message, ModelResponse) for message in stored
                )
                if plan.interrupted_request is not None:
                    stored.append(plan.interrupted_request)
                resumed_turns = [
                    dataclasses.replace(turn, fault=None) for turn in turns[responses:]
                ]
                deps = _deps(
                    scenario,
                    run,
                    queue=queue,
                    final_text=final_text,
                    final_reasoning=final_reasoning,
                    usage=usage,
                    tool_calls=tool_calls_from_messages(stored),
                    persist_steps=persist_steps,
                    history=stored,
                    existing=stored[1:],
                    resuming=True,
                    context_instructions=context_instructions,
                    toolsets=mcp_toolsets, mcp_registry=mcp_registry,
                    subagent_runner=scenario_subagent_runner,
                    bot_consult_runner=scenario_bot_consult_runner,
                    enqueue_bot_handoff=handoff_store.enqueue_bot_handoff,
                    goal_verifier=scenario_goal_verifier,
                    data_parts=resumed_data_parts,
                )
                current["deps"] = deps
                run.resumed = True
                result, error = await _run_pass(
                    agent, model_for(resumed_turns), deps, lambda: snapshot["stored"]
                )

        settled_status = (
            "failed"
            if error is not None
            else (result.status if result is not None else "failed")
        )
        settled_trigger = (
            TRIGGER_SCHEDULED if scenario.scheduled_trigger is not None else TRIGGER_USER
        )
        settled_tool_calls = (
            list(current["deps"].tool_calls_collector.values())
            if "deps" in current
            else []
        )
        await settle_run_todos(
            chat_id="scenario-thread",
            run_id=run.run_id,
            run_status=settled_status,
            trigger=settled_trigger,
            tool_calls=settled_tool_calls,
            goal_active=scenario.goal_objective is not None,
            incognito=scenario.incognito,
            event_queue=queue,
        )

    run.memories = [
        row.content for row in memory_store.rows if row.bot_id == scenario.bot_id
    ]
    run.instructions_seen = list(seen_instructions)
    run.tool_descriptions_seen = {
        name: list(descs) for name, descs in seen_tool_descriptions.items()
    }
    run.last_user_prompts_seen = list(seen_last_user_prompts)

    run.model_calls = calls["total"]
    run.tools_executed = executed
    run.interrupted_tool_returns = seen_interrupted
    run.tool_returns = seen_tool_returns
    run.tool_return_entries = seen_tool_return_entries
    run.error = error
    run.child_runs_count = len(child_reports)
    run.child_parent_run_ids_match = all(
        report.parent_run_id == run.run_id for report in child_reports
    )
    run.child_agent_types = [
        report.agent_type for report in child_reports if report.agent_type is not None
    ]
    run.child_statuses = [report.status for report in child_reports]
    run.child_stop_reasons = [report.stop_reason for report in child_reports]
    run.bot_consult_models = [
        report.model_name
        for report in child_reports
        if report.trigger == TRIGGER_BOT_CONSULT and report.model_name is not None
    ]
    run.bot_consult_instructions = list(bot_consult_instructions)
    run.handoffs_queued = list(handoff_store.queued)
    run.goal_verifier_calls = verifier_idx["next"]
    if "deps" in current:
        run.goal_verified = bool(current["deps"].goal_verified)
        run.goal_completion_summary = current["deps"].goal_completion_summary
        run.data_parts = list(current["deps"].data_parts_collector)
        run.generated_files = [
            ref.to_ui_file_part()
            for ref in current["deps"].generated_files_collector
        ]
    if result is not None:
        run.segment_made_progress = segment_made_progress(result.messages)
    run.child_tools_executed = child_executed
    run.child_tool_returns = list(seen_child_tool_returns)
    child_retries: list[str] = []
    for report in child_reports:
        _, retries = _tool_names(list(report.messages))
        child_retries.extend(retries)
    run.child_retry_tools = child_retries
    run.child_questions_count = sum(len(report.questions) for report in child_reports)
    stream: list[str] = []
    run_status_events: list[dict[str, Any]] = []
    todo_events: list[dict[str, Any]] = []
    artifact_events: list[dict[str, Any]] = []
    file_events: list[dict[str, Any]] = []
    bot_call_events: list[dict[str, Any]] = []
    compaction_events: list[dict[str, Any]] = []
    while not queue.empty():
        item = queue.get_nowait()
        if item is not None:
            parsed = json.loads(item)
            stream.append(parsed["type"])
            if parsed.get("type") == "data-run-status":
                data = parsed.get("data") or {}
                entry: dict[str, Any] = {"status": data.get("status")}
                if "stopReason" in data:
                    entry["stopReason"] = data["stopReason"]
                run_status_events.append(entry)
            elif parsed.get("type") == "data-todo":
                todo_events.append(parsed["data"])
            elif parsed.get("type") == "data-artifact":
                artifact_events.append(parsed["data"])
            elif parsed.get("type") == "data-file":
                file_events.append(parsed["data"])
            elif parsed.get("type") == "data-bot-call":
                bot_call_events.append(parsed["data"])
            elif parsed.get("type") == "data-compaction":
                compaction_events.append(parsed["data"])
    run.stream_types = stream
    run.run_status_events = run_status_events
    run.todo_events = todo_events
    run.artifact_events = artifact_events
    run.file_events = file_events
    if "deps" in current:
        collected_files = list(current["deps"].generated_files_collector)
        run.generated_files_count = len(collected_files)
        run.generated_files_media_types = [f.media_type for f in collected_files]
    run.bot_call_events = bot_call_events
    run.compaction_events = compaction_events
    run.retrieval_models_used = list(retrieval_models_used)
    run.fallback_events = [
        ev["data"]
        for ev in run.data_parts
        if isinstance(ev, dict) and ev.get("type") == "data-attachment-fallback"
    ]
    run.final_todos = todo_store.snapshot("scenario-thread")
    run.final_artifacts = artifact_store.snapshot()
    run.final_text = "".join(final_text)
    if scenario.incognito and spill_persistence_calls["count"] != 0:
        raise AssertionError(
            f"Incognito scenario {scenario.id} made "
            f"{spill_persistence_calls['count']} forbidden spill persistence/repo call(s)."
        )
    run.final_reasoning = "".join(final_reasoning)
    if result is not None:
        run.persisted_reasoning = [
            part.content
            for msg in result.messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, ThinkingPart) and part.content.strip()
        ]
        run.status = result.status
        run.stop_reason = result.stop_reason
        run.message_kinds = [message.kind for message in result.messages]
        run.tool_calls, run.retry_tools = _tool_names(result.messages)
        run.persisted_has_binary = any(
            isinstance(part, FilePart)
            for msg in result.messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
        ) or any(
            part.get("part_kind") == "file"
            for msg in result.messages
            for part in dump_model_message(msg).get("parts", [])
        )
        if result.pending_requests:
            run.pending_request_kinds = [req.kind for req in result.pending_requests]
            run.pending_request_tools = [
                req.tool_name for req in result.pending_requests
            ]
    return run


def check_expectations(scenario: Scenario, run: ScenarioRun) -> list[str]:
    expect = scenario.expect
    failures: list[str] = []
    if run.error and "error_contains" not in expect:
        return [f"run raised an exception:\n{run.error}"]

    def compare(key: str, actual: Any) -> None:
        if key in expect and expect[key] != actual:
            failures.append(f"{key}: expected {expect[key]!r}, got {actual!r}")

    def contains(key: str, actual: str | None) -> None:
        if key in expect and (not actual or expect[key] not in actual):
            failures.append(
                f"{key}: expected to contain {expect[key]!r}, got {actual!r}"
            )

    compare("status", run.status)
    compare("stop_reason", run.stop_reason)
    compare("model_calls", run.model_calls)
    compare("tool_calls", run.tool_calls)
    compare("tools_executed", run.tools_executed)
    if "tools_executed_counts" in expect:
        actual_counts: dict[str, int] = {}
        for name in run.tools_executed:
            actual_counts[name] = actual_counts.get(name, 0) + 1
        compare("tools_executed_counts", actual_counts)
    compare("retry_tools", run.retry_tools)
    compare("message_kinds", run.message_kinds)
    compare("persisted_reasoning", run.persisted_reasoning)
    compare("stream_types", run.stream_types)
    compare("run_status_events", run.run_status_events)
    compare("persisted_kinds", run.persisted_kinds)
    compare("resumed", run.resumed)
    compare("answer_outcome", run.answer_outcome)
    compare("request_part_sequence", run.request_part_sequence)
    compare("interrupted_status", run.interrupted_status)
    compare("interrupted_stop_reason", run.interrupted_stop_reason)
    compare("interrupted_tool_returns", run.interrupted_tool_returns)
    compare("all_pending_request_tools", run.all_pending_request_tools)
    if "child_tool_returns_contain" in expect:
        combined_child_returns = "\n".join(run.child_tool_returns)
        for needle in expect["child_tool_returns_contain"]:
            if str(needle) not in combined_child_returns:
                failures.append(
                    f"child_tool_returns_contain: expected {needle!r} in {run.child_tool_returns!r}"
                )
    if "child_tool_returns_exclude" in expect:
        combined_child_returns = "\n".join(run.child_tool_returns)
        for needle in expect["child_tool_returns_exclude"]:
            if str(needle) in combined_child_returns:
                failures.append(
                    f"child_tool_returns_exclude: did not expect {needle!r} in {run.child_tool_returns!r}"
                )
    if "tool_returns_contain" in expect:
        combined_returns = "\n".join(run.tool_returns)
        for needle in expect["tool_returns_contain"]:
            if str(needle) not in combined_returns:
                failures.append(
                    f"tool_returns_contain: expected {needle!r} in {run.tool_returns!r}"
                )
    if "tool_returns_exclude" in expect:
        combined_returns = "\n".join(run.tool_returns)
        for needle in expect["tool_returns_exclude"]:
            if str(needle) in combined_returns:
                failures.append(
                    f"tool_returns_exclude: did not expect {needle!r} in {run.tool_returns!r}"
                )
    if "tool_call_returns_contain" in expect:
        for spec in expect["tool_call_returns_contain"]:
            tool_name = str(spec["tool"])
            matching = [
                entry["content"]
                for entry in run.tool_return_entries
                if entry["tool"] == tool_name
            ]
            call_num = spec.get("call")
            if call_num is not None:
                index = int(call_num) - 1
                if index < 0 or index >= len(matching):
                    failures.append(
                        f"tool_call_returns_contain: {tool_name} call #{call_num} "
                        f"missing (got {len(matching)} return(s))"
                    )
                    continue
                haystack = matching[index]
                label = f"{tool_name} call #{call_num}"
            else:
                haystack = "\n".join(matching)
                label = tool_name
            for needle in spec.get("contains", []):
                if str(needle) not in haystack:
                    failures.append(
                        f"tool_call_returns_contain ({label}): expected "
                        f"{needle!r} in {haystack!r}"
                    )
    compare("pending_request_kinds", run.pending_request_kinds)
    compare("pending_request_tools", run.pending_request_tools)
    compare("child_runs_count", run.child_runs_count)
    compare("child_parent_run_ids_match", run.child_parent_run_ids_match)
    compare("child_agent_types", run.child_agent_types)
    compare("child_statuses", run.child_statuses)
    compare("child_stop_reasons", run.child_stop_reasons)
    compare("child_tools_executed", run.child_tools_executed)
    compare("child_retry_tools", run.child_retry_tools)
    compare("child_questions_count", run.child_questions_count)
    compare("memories", run.memories)
    if "instructions_contain" in expect:
        if not run.instructions_seen:
            failures.append("instructions_contain: no model requests were observed")
        else:
            for req_idx, instructions in enumerate(run.instructions_seen, start=1):
                for needle in expect["instructions_contain"]:
                    if str(needle) not in instructions:
                        failures.append(
                            f"instructions_contain (request {req_idx}): expected {needle!r} in {instructions!r}"
                        )
    if "instructions_exclude" in expect:
        if not run.instructions_seen:
            failures.append("instructions_exclude: no model requests were observed")
        else:
            for req_idx, instructions in enumerate(run.instructions_seen, start=1):
                for needle in expect["instructions_exclude"]:
                    if str(needle) in instructions:
                        failures.append(
                            f"instructions_exclude (request {req_idx}): did not expect {needle!r} in {instructions!r}"
                        )
    if "tool_descriptions_contain" in expect:
        for spec in expect["tool_descriptions_contain"]:
            tool_name = str(spec["tool"])
            descs = run.tool_descriptions_seen.get(tool_name)
            if not descs:
                failures.append(
                    f"tool_descriptions_contain: tool {tool_name!r} was not exposed to the model"
                )
                continue
            for req_idx, desc in enumerate(descs, start=1):
                for needle in spec.get("contains", []):
                    if str(needle) not in desc:
                        failures.append(
                            f"tool_descriptions_contain ({tool_name}, observation {req_idx}): "
                            f"expected {needle!r} in {desc!r}"
                        )
    if "tool_descriptions_exclude" in expect:
        for spec in expect["tool_descriptions_exclude"]:
            tool_name = str(spec["tool"])
            descs = run.tool_descriptions_seen.get(tool_name)
            if not descs:
                failures.append(
                    f"tool_descriptions_exclude: tool {tool_name!r} was not exposed to the model"
                )
                continue
            for req_idx, desc in enumerate(descs, start=1):
                for needle in spec.get("excludes", []):
                    if str(needle) in desc:
                        failures.append(
                            f"tool_descriptions_exclude ({tool_name}, observation {req_idx}): "
                            f"did not expect {needle!r} in {desc!r}"
                        )
    if "last_user_prompt_contains" in expect:
        if not run.last_user_prompts_seen:
            failures.append("last_user_prompt_contains: no model requests were observed")
        else:
            for req_idx, user_prompt in enumerate(run.last_user_prompts_seen, start=1):
                for needle in expect["last_user_prompt_contains"]:
                    if str(needle) not in user_prompt:
                        failures.append(
                            f"last_user_prompt_contains (request {req_idx}): expected {needle!r} in {user_prompt!r}"
                        )
    if "last_user_prompt_excludes" in expect:
        if not run.last_user_prompts_seen:
            failures.append("last_user_prompt_excludes: no model requests were observed")
        else:
            for req_idx, user_prompt in enumerate(run.last_user_prompts_seen, start=1):
                for needle in expect["last_user_prompt_excludes"]:
                    if str(needle) in user_prompt:
                        failures.append(
                            f"last_user_prompt_excludes (request {req_idx}): did not expect {needle!r} in {user_prompt!r}"
                        )
    if "final_todos" in expect:
        actual_todos = [
            {
                "content": item["content"],
                "status": item["status"],
                "priority": item["priority"],
            }
            for item in run.final_todos
        ]
        compare("final_todos", actual_todos)
    if "todo_events_count" in expect:
        compare("todo_events_count", len(run.todo_events))
    if "compaction_events_count" in expect:
        compare(
            "compaction_events_count",
            sum(1 for ev in run.compaction_events if ev.get("status") == "end"),
        )
    if "compaction_statuses" in expect:
        compare(
            "compaction_statuses",
            [ev.get("status") for ev in run.compaction_events],
        )
    if "artifact_events_count" in expect:
        compare("artifact_events_count", len(run.artifact_events))
    if "generated_files_count" in expect:
        compare("generated_files_count", run.generated_files_count)
    if "generated_files_media_types" in expect:
        compare("generated_files_media_types", run.generated_files_media_types)
    if "file_event_statuses" in expect:
        compare(
            "file_event_statuses",
            [ev.get("status") for ev in run.file_events],
        )
    if "data_parts_count" in expect:
        compare("data_parts_count", len(run.data_parts))
    if "final_artifacts" in expect:
        actual_artifacts = [
            {
                key: item[key]
                for key in expected_item
                if key in item
            }
            for item, expected_item in zip(
                run.final_artifacts, expect["final_artifacts"], strict=False
            )
        ]
        if len(run.final_artifacts) != len(expect["final_artifacts"]):
            failures.append(
                f"final_artifacts: expected {len(expect['final_artifacts'])} artifact(s), "
                f"got {len(run.final_artifacts)} ({run.final_artifacts!r})"
            )
        else:
            compare("final_artifacts", actual_artifacts)
    if "artifact_events" in expect:
        actual_events = [
            {
                key: event.get(key)
                for key in expected_ev
            }
            for event, expected_ev in zip(
                run.artifact_events, expect["artifact_events"], strict=False
            )
        ]
        if len(run.artifact_events) != len(expect["artifact_events"]):
            failures.append(
                f"artifact_events: expected {len(expect['artifact_events'])} event(s), "
                f"got {len(run.artifact_events)} ({run.artifact_events!r})"
            )
        else:
            compare("artifact_events", actual_events)
    if "bot_call_events_count" in expect:
        compare("bot_call_events_count", len(run.bot_call_events))
    if "bot_call_statuses" in expect:
        compare(
            "bot_call_statuses",
            [ev.get("status") for ev in run.bot_call_events],
        )
    compare("bot_consult_models", run.bot_consult_models)
    compare("retrieval_models_used", run.retrieval_models_used)
    compare("persisted_has_binary", run.persisted_has_binary)
    compare("request_has_binary", run.request_has_binary)
    if "fallback_reasons" in expect:
        compare(
            "fallback_reasons",
            [ev.get("reason") for ev in run.fallback_events],
        )
    if "generated_file_media_types" in expect:
        compare(
            "generated_file_media_types",
            [item.get("mediaType") for item in run.generated_files],
        )
    if "generated_file_keys_prefix" in expect:
        prefix = str(expect["generated_file_keys_prefix"])
        if not all(
            str(item.get("url") or "").startswith(prefix)
            for item in run.generated_files
        ):
            failures.append(
                f"generated_file_keys_prefix: expected all keys to start with {prefix!r}, "
                f"got {[item.get('url') for item in run.generated_files]!r}"
            )
    if "bot_consult_instructions_contain" in expect:
        combined_bot_instr = "\n".join(run.bot_consult_instructions)
        for needle in expect["bot_consult_instructions_contain"]:
            if str(needle) not in combined_bot_instr:
                failures.append(
                    f"bot_consult_instructions_contain: expected {needle!r} in {run.bot_consult_instructions!r}"
                )
    if "bot_consult_instructions_exclude" in expect:
        combined_bot_instr = "\n".join(run.bot_consult_instructions)
        for needle in expect["bot_consult_instructions_exclude"]:
            if str(needle) in combined_bot_instr:
                failures.append(
                    f"bot_consult_instructions_exclude: did not expect {needle!r} in {run.bot_consult_instructions!r}"
                )
    if "handoffs_queued_bots" in expect:
        compare(
            "handoffs_queued_bots",
            [item["target_bot_name"] for item in run.handoffs_queued],
        )
    compare("goal_verified", run.goal_verified)
    compare("goal_verifier_calls", run.goal_verifier_calls)
    compare("segment_made_progress", run.segment_made_progress)
    compare("goal_completion_summary", run.goal_completion_summary)
    contains("error_contains", run.error)
    contains("interrupted_error_contains", run.interrupted_error)
    contains("answer_error_contains", run.answer_error)
    if (
        "final_text_contains" in expect
        and expect["final_text_contains"] not in run.final_text
    ):
        failures.append(
            f"final_text: expected to contain {expect['final_text_contains']!r}, "
            f"got {run.final_text!r}"
        )
    if (
        "final_reasoning_contains" in expect
        and expect["final_reasoning_contains"] not in run.final_reasoning
    ):
        failures.append(
            f"final_reasoning: expected to contain "
            f"{expect['final_reasoning_contains']!r}, got {run.final_reasoning!r}"
        )
    return failures


def trace_for(
    scenario: Scenario, run: ScenarioRun, failures: list[str]
) -> dict[str, Any]:
    return {
        "scenario": scenario.label,
        "description": scenario.description,
        "tags": scenario.tags,
        "run_id": run.run_id,
        "failures": failures,
        "outcome": {
            "status": run.status,
            "stop_reason": run.stop_reason,
            "model_calls": run.model_calls,
            "tool_calls": run.tool_calls,
            "tools_executed": run.tools_executed,
            "retry_tools": run.retry_tools,
            "message_kinds": run.message_kinds,
            "final_text": run.final_text,
            "final_reasoning": run.final_reasoning,
            "persisted_reasoning": run.persisted_reasoning,
            "error": run.error,
            "stream_types": run.stream_types,
            "persisted_kinds": run.persisted_kinds,
            "resumed": run.resumed,
            "answer_outcome": run.answer_outcome,
            "answer_error": run.answer_error,
            "interrupted_status": run.interrupted_status,
            "interrupted_stop_reason": run.interrupted_stop_reason,
            "interrupted_error": run.interrupted_error,
            "interrupted_tool_returns": run.interrupted_tool_returns,
            "tool_returns": run.tool_returns,
            "tool_return_entries": run.tool_return_entries,
            "pending_request_kinds": run.pending_request_kinds,
            "pending_request_tools": run.pending_request_tools,
            "child_runs_count": run.child_runs_count,
            "child_parent_run_ids_match": run.child_parent_run_ids_match,
            "child_agent_types": run.child_agent_types,
            "child_statuses": run.child_statuses,
            "child_stop_reasons": run.child_stop_reasons,
            "child_tools_executed": run.child_tools_executed,
            "child_retry_tools": run.child_retry_tools,
            "child_questions_count": run.child_questions_count,
            "memories": run.memories,
            "final_todos": run.final_todos,
            "todo_events": run.todo_events,
            "final_artifacts": run.final_artifacts,
            "artifact_events": run.artifact_events,
        },
        "expect": scenario.expect,
    }
