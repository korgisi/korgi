"""Child-to-parent MCP approval bubbling and checkpoint resumption.

When a delegated child run (`task` sub-agent or `ask_bot` consultation) invokes
an MCP tool that requires interactive approval or schema-drift confirmation,
the child pauses cleanly at its `CallToolsNode`, captures its serialized
`ModelMessage` steps and delegation attribution, transitions its `chat_run` row
to `waiting_input`, and raises `ApprovalRequired` so the parent turn pauses and
presents the permission card in the docked composer.

When the user answers (`Allow` with `once`/`chat`/`bot`/`server` scope, or
`Deny` with an optional note), `build_deferred_tool_results` attaches the saved
checkpoint and user answer onto `DeferredToolResults.metadata[parent_call_id]`
so `run_subagent` / `run_bot_consult` resumes the child from its exact paused
step without re-running prior child LLM steps.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic_ai import (
    ApprovalRequired,
    DeferredToolResults,
    ToolApproved,
    ToolDenied,
)
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart

from src.workflow.history import dump_model_message, load_model_message
from src.workflow.run_requests import format_permission_denial_reason
from src.workflow.step_decision import PendingToolRequest


@dataclass(frozen=True)
class ResumedChildState:
    """Reconstructed state for resuming a paused child run after user decision."""

    child_run_id: str
    started_at: datetime
    usage: list[dict[str, Any]]
    existing_steps: list[ModelMessage]
    message_history: list[ModelMessage]
    deferred_tool_results: DeferredToolResults


def extract_resumed_child_state(
    *,
    tool_call_approved: bool,
    tool_call_metadata: Any,
    prompt: str,
) -> ResumedChildState | None:
    """Reconstruct a paused child run's history and `DeferredToolResults` from
    `RunContext.tool_call_metadata` when resuming an answered child approval."""
    if not tool_call_approved or not isinstance(tool_call_metadata, Mapping):
        return None
    raw_checkpoint = tool_call_metadata.get("child_checkpoint")
    if not isinstance(raw_checkpoint, Mapping):
        return None
    active_raw = raw_checkpoint.get("activeToolCallId")
    if not isinstance(active_raw, str) or not active_raw.strip():
        return None
    active_tc_id = active_raw.strip()

    raw_child_id = raw_checkpoint.get("childRunId")
    child_run_id = (
        raw_child_id.strip()
        if isinstance(raw_child_id, str) and raw_child_id.strip()
        else str(uuid.uuid4())
    )

    started_at = datetime.now(UTC).replace(tzinfo=None)
    raw_started = raw_checkpoint.get("startedAt")
    if isinstance(raw_started, str) and raw_started.strip():
        try:
            parsed = datetime.fromisoformat(raw_started.strip())
            started_at = (
                parsed.astimezone(UTC).replace(tzinfo=None)
                if parsed.tzinfo is not None
                else parsed
            )
        except ValueError:
            pass

    usage = [
        dict(item)
        for item in (raw_checkpoint.get("usage") or ())
        if isinstance(item, Mapping)
    ]
    existing_steps = [
        load_model_message(dict(item))
        for item in (raw_checkpoint.get("steps") or ())
        if isinstance(item, Mapping)
    ]
    stored_prompt = (
        raw_checkpoint["prompt"]
        if isinstance(raw_checkpoint.get("prompt"), str)
        else prompt
    )
    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=stored_prompt)]),
        *existing_steps,
    ]

    raw_answer = tool_call_metadata.get("child_answer")
    answer: dict[str, Any] = (
        dict(raw_answer) if isinstance(raw_answer, Mapping) else {}
    )
    raw_payload = tool_call_metadata.get("child_payload")
    payload: dict[str, Any] = (
        dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
    )

    nested = raw_checkpoint.get("nestedCheckpoints")
    if isinstance(nested, Mapping) and isinstance(nested.get(active_tc_id), Mapping):
        deferred = DeferredToolResults(
            approvals={active_tc_id: ToolApproved()},
            metadata={
                active_tc_id: {
                    "child_checkpoint": dict(nested[active_tc_id]),
                    "child_answer": answer,
                    "child_payload": payload,
                }
            },
        )
    else:
        approved = (
            True
            if not answer
            else (
                bool(answer.get("approved")) or answer.get("decision") == "allow"
            )
        )
        if approved:
            deferred = DeferredToolResults(
                approvals={active_tc_id: ToolApproved()}
            )
        else:
            deferred = DeferredToolResults(
                approvals={
                    active_tc_id: ToolDenied(
                        format_permission_denial_reason(payload, answer)
                    )
                }
            )

    return ResumedChildState(
        child_run_id=child_run_id,
        started_at=started_at,
        usage=usage,
        existing_steps=existing_steps,
        message_history=message_history,
        deferred_tool_results=deferred,
    )


def build_bubbled_permission_approval(
    *,
    parent_tool_call_id: str | None,
    child_run_id: str,
    prompt: str,
    started_at: datetime,
    usage: Sequence[Mapping[str, Any]],
    messages: Sequence[ModelMessage],
    pending_requests: Sequence[PendingToolRequest],
    delegated_by: Literal["subagent", "bot_consult"],
    bot_id: str | None = None,
    bot_name: str | None = None,
    subagent_type: str | None = None,
    subagent_description: str | None = None,
) -> ApprovalRequired | None:
    """Package a child's pending `permission` request and serialized step
    checkpoint into an `ApprovalRequired` exception for the parent run."""
    perm_requests = [
        req
        for req in pending_requests
        if getattr(req, "kind", None) == "permission"
    ]
    if not perm_requests:
        return None

    active = perm_requests[0]
    payload: dict[str, Any] = dict(active.payload)
    if active.tool_name:
        payload.setdefault("toolName", active.tool_name)
    if parent_tool_call_id:
        payload.setdefault("childToolCallId", active.tool_call_id)
        payload["toolCallId"] = parent_tool_call_id

    if delegated_by == "bot_consult":
        payload["delegatedBy"] = "bot_consult"
        if bot_id:
            payload.setdefault("botId", bot_id)
        if bot_name:
            payload.setdefault("botName", bot_name)
    else:
        payload.setdefault("delegatedBy", "subagent")
        if subagent_type:
            payload.setdefault("subagentType", subagent_type)
        if subagent_description:
            payload.setdefault("subagentDescription", subagent_description)
        if bot_id:
            payload.setdefault("botId", bot_id)
        if bot_name:
            payload.setdefault("botName", bot_name)

    nested_checkpoints = {
        req.tool_call_id: dict(req.checkpoint)
        for req in perm_requests
        if isinstance(getattr(req, "checkpoint", None), Mapping)
    }
    checkpoint: dict[str, Any] = {
        "kind": delegated_by,
        "childRunId": child_run_id,
        "prompt": prompt,
        "activeToolCallId": active.tool_call_id,
        "steps": [dump_model_message(msg) for msg in messages],
        "usage": [dict(item) for item in usage],
        "startedAt": started_at.isoformat(),
    }
    if nested_checkpoints:
        checkpoint["nestedCheckpoints"] = nested_checkpoints

    return ApprovalRequired(
        metadata={"payload": payload, "checkpoint": checkpoint}
    )


async def resolve_consult_trusted_servers(
    *,
    target_bot: Any,
    parent_deps: Any,
    child_run_id: str,
    get_chat: Callable[[str], Awaitable[Any]],
) -> frozenset[str]:
    """Resolve the effective trusted MCP server IDs for a consulted bot without
    leaking another caller bot's private bot-scoped trust."""
    trusted: set[str] = set(
        getattr(target_bot, "approved_mcp_server_ids", None) or ()
    )
    if (
        getattr(parent_deps, "bot_id", None) is None
        and not getattr(parent_deps, "bot_call_chain", ())
        and getattr(parent_deps, "trusted_mcp_server_ids", None)
    ):
        trusted.update(parent_deps.trusted_mcp_server_ids)
    if (
        getattr(parent_deps, "persist_child_runs", False)
        and getattr(parent_deps, "thread_id", None)
        and not getattr(parent_deps, "incognito", False)
    ):
        try:
            chat_row = await get_chat(parent_deps.thread_id)
            if chat_row is not None:
                trusted.update(
                    getattr(chat_row, "approved_mcp_server_ids", None) or ()
                )
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to load chat MCP trust for consult thread_id=%s child_run_id=%s",
                parent_deps.thread_id,
                child_run_id,
                exc_info=True,
            )
    return frozenset(trusted)
