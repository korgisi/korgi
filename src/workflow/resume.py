"""Crash-safe resume planning and tool-call recovery helpers.

Inspects stored `ModelMessage`s of an `interrupted` run so completed tool calls
are never re-run, cut-off built-in / read-only calls are reported back as
interrupted, and cut-off non-read-only MCP calls pause as user permission asks.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from src.domain.artifact.models import ArtifactMutationRecord
from src.mcp.discovery import unwrap_mcp_call
from src.tools.idempotency import tool_idempotency_key
from src.workflow.events import (
    artifact_data_part,
    jsonable_tool_args,
    jsonable_tool_output,
)
from src.workflow.history import interrupted_tool_return_part
from src.workflow.step_decision import PendingToolRequest

MCP_TOOL_PREFIX = "mcp__"
SKIPPED_TOOL_MESSAGE = "Tool execution was skipped because the run stopped."
ARTIFACT_MUTATION_TOOLS = frozenset({"artifact_create", "artifact_update"})


@dataclass(frozen=True)
class ResumePlan:
    """What to do with the stored steps of an `interrupted` run on resume."""

    already_completed: bool = False
    interrupted_request: ModelRequest | None = None
    mcp_ask_requests: tuple[PendingToolRequest, ...] = ()


def is_mcp_tool(tool_name: str, metadata: Mapping[str, Any] | None = None) -> bool:
    """Whether a tool belongs to an MCP server (by namespace or metadata)."""
    return tool_name.startswith(MCP_TOOL_PREFIX) or bool(
        metadata and metadata.get("mcp") is True
    )


def is_read_only_tool(
    tool_name: str, metadata: Mapping[str, Any] | None = None
) -> bool:
    """Whether tool metadata explicitly marks the tool as read-only."""
    if not metadata:
        return False
    return bool(
        metadata.get("readOnlyHint") is True or metadata.get("read_only") is True
    )


def tool_calls_from_messages(
    messages: Sequence[ModelMessage],
) -> dict[str, dict[str, Any]]:
    """Rebuild the `tool_calls_collector` map from stored `ModelMessage`s."""
    collector: dict[str, dict[str, Any]] = {}
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    display_name, display_input = unwrap_mcp_call(
                        part.tool_name, jsonable_tool_args(part.args)
                    )
                    entry = collector.setdefault(
                        part.tool_call_id,
                        {
                            "toolCallId": part.tool_call_id,
                            "toolName": display_name,
                            "input": display_input,
                        },
                    )
                    entry["toolName"] = display_name
                    entry["input"] = display_input
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id
                ):
                    entry = collector.setdefault(
                        part.tool_call_id,
                        {
                            "toolCallId": part.tool_call_id,
                            "toolName": part.tool_name or "unknown",
                            "input": {},
                        },
                    )
                    entry["output"] = jsonable_tool_output(part)
    return collector


def skipped_tool_request(
    response: ModelResponse,
    collector: Mapping[str, dict[str, Any]],
    *,
    reason: str,
) -> ModelRequest | None:
    """Close any unreturned tool calls on `response` so stored history stays valid."""
    if not response.tool_calls:
        return None
    parts: list[ToolReturnPart] = []
    for call in response.tool_calls:
        existing = collector.get(call.tool_call_id)
        if existing is not None and "output" in existing:
            content: Any = existing["output"]
        else:
            content = {
                "interrupted": True,
                "error": f"tool_call_{reason}",
                "message": SKIPPED_TOOL_MESSAGE,
            }
        parts.append(
            ToolReturnPart(
                tool_name=call.tool_name,
                tool_call_id=call.tool_call_id,
                content=content,
            )
        )
    return ModelRequest(parts=parts)


def cutoff_artifact_idempotency_keys(
    run_messages: Sequence[ModelMessage],
    *,
    run_id: str | None,
    deferred_tool_call_ids: Collection[str] | None = None,
) -> dict[str, str]:
    """Map cut-off `artifact_create` / `artifact_update` `tool_call_id`s to
    their deterministic `tool_idempotency_key` so resume can reconcile versions
    that committed before the tool return was checkpointed."""
    if not run_id:
        return {}
    resolved_ids: set[str] = set(deferred_tool_call_ids or ())
    for message in run_messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id
                ):
                    resolved_ids.add(part.tool_call_id)
    keys: dict[str, str] = {}
    for message in run_messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if (
                    isinstance(part, ToolCallPart)
                    and part.tool_call_id
                    and part.tool_call_id not in resolved_ids
                    and part.tool_name in ARTIFACT_MUTATION_TOOLS
                ):
                    idem_key = tool_idempotency_key(
                        part.tool_name, run_id, part.tool_call_id
                    )
                    if idem_key is not None:
                        keys[part.tool_call_id] = idem_key
    return keys


def reconciled_artifact_mutation(
    record: ArtifactMutationRecord,
    *,
    fallback_bot_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(tool_return_payload, ui_data_part)` for an already-committed
    artifact version recovered during crash resume."""
    return_payload: dict[str, Any] = {
        "success": True,
        "artifact_id": record.artifact_id,
        "version": record.version,
        "title": record.title,
        "kind": record.kind,
        "language": record.language,
        "summary": record.summary,
    }
    ui_part = artifact_data_part(
        artifact_id=record.artifact_id,
        title=record.title,
        kind=record.kind,
        version=record.version,
        language=record.language,
        summary=record.summary,
        bot_id=record.bot_id,
        bot_name=record.bot_name or fallback_bot_name,
    )
    return return_payload, ui_part


def plan_resume(
    run_messages: Sequence[ModelMessage],
    *,
    tool_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    deferred_tool_call_ids: Collection[str] | None = None,
    reconciled_tool_returns: Mapping[str, Any] | None = None,
) -> ResumePlan:
    """Inspect a run's stored `ModelMessage`s (seq 0..N) to resume safely.

    - A tool call that already has a stored `ToolReturnPart` or `RetryPromptPart`
      is never re-run.
    - A tool call whose answer is being supplied via `deferred_tool_call_ids`
      is not treated as a cut-off crash call; pydantic-ai resolves it via
      `DeferredToolResults`.
    - A cut-off call to an MCP tool that is not marked read-only becomes a
      `permission` ask so the user decides before it can run again.
    - Any other cut-off tool call is reported back to the model as interrupted
      via a synthetic `ToolReturnPart`, never silently re-run.
    - If the last stored message is a `ModelResponse` with no unresolved tool
      calls (and no deferred tool results to feed in), the turn already
      completed before the crash.
    """
    deferred_ids = set(deferred_tool_call_ids or ())
    resolved_ids: set[str] = set(deferred_ids)
    for message in run_messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if (
                    isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id
                ):
                    resolved_ids.add(part.tool_call_id)

    cutoff_calls: list[ToolCallPart] = []
    for message in run_messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if (
                    isinstance(part, ToolCallPart)
                    and part.tool_call_id not in resolved_ids
                ):
                    cutoff_calls.append(part)

    if cutoff_calls:
        mcp_asks: list[PendingToolRequest] = []
        interrupted_parts: list[ToolReturnPart] = []
        for call in cutoff_calls:
            if reconciled_tool_returns and call.tool_call_id in reconciled_tool_returns:
                interrupted_parts.append(
                    ToolReturnPart(
                        tool_name=call.tool_name,
                        tool_call_id=call.tool_call_id,
                        content=reconciled_tool_returns[call.tool_call_id],
                    )
                )
                continue
            effective_name, effective_args = unwrap_mcp_call(
                call.tool_name, jsonable_tool_args(call.args)
            )
            meta = (tool_metadata or {}).get(effective_name)
            if is_mcp_tool(effective_name, meta) and not is_read_only_tool(
                effective_name, meta
            ):
                mcp_asks.append(
                    PendingToolRequest(
                        kind="permission",
                        tool_call_id=call.tool_call_id,
                        tool_name=effective_name,
                        payload={
                            "toolName": effective_name,
                            "toolCallId": call.tool_call_id,
                            "args": effective_args,
                            "reason": "interrupted_mcp_tool_call",
                        },
                    )
                )
            else:
                interrupted_parts.append(interrupted_tool_return_part(call))
        return ResumePlan(
            already_completed=False,
            interrupted_request=ModelRequest(parts=interrupted_parts)
            if interrupted_parts
            else None,
            mcp_ask_requests=tuple(mcp_asks),
        )

    if (
        not deferred_ids
        and run_messages
        and isinstance(run_messages[-1], ModelResponse)
    ):
        return ResumePlan(already_completed=True)

    return ResumePlan()
