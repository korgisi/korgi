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
    carried_questions: tuple[dict[str, Any], ...] = ()


def resumed_checkpoint_bot_id(tool_call_metadata: Any) -> str | None:
    """Return the persisted `botId` from a resumed bot-consult checkpoint, if any."""
    if not isinstance(tool_call_metadata, Mapping):
        return None
    cp = tool_call_metadata.get("child_checkpoint")
    if isinstance(cp, Mapping):
        raw_bot_id = cp.get("botId")
        if isinstance(raw_bot_id, str) and raw_bot_id.strip():
            return raw_bot_id.strip()
    payload = tool_call_metadata.get("child_payload")
    if isinstance(payload, Mapping):
        raw_bot_id = payload.get("botId")
        if isinstance(raw_bot_id, str) and raw_bot_id.strip():
            return raw_bot_id.strip()
    return None


def _extract_question_items(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_questions = payload.get("questions")
    if isinstance(raw_questions, list):
        return [dict(item) for item in raw_questions if isinstance(item, Mapping)]
    if isinstance(payload.get("question"), str):
        return [dict(payload)]
    return []


def _is_approved_answer(answer: Mapping[str, Any]) -> bool:
    if not answer:
        return True
    return bool(answer.get("approved")) or answer.get("decision") == "allow"


def _enrich_bubbled_payload(
    *,
    raw_payload: Mapping[str, Any],
    tool_name: str | None,
    child_tool_call_id: str,
    parent_tool_call_id: str | None,
    delegated_by: Literal["subagent", "bot_consult"],
    bot_id: str | None,
    bot_name: str | None,
    subagent_type: str | None,
    subagent_description: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = dict(raw_payload)
    if tool_name:
        payload.setdefault("toolName", tool_name)
    if parent_tool_call_id:
        payload.setdefault("childToolCallId", child_tool_call_id)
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
    return payload


def extract_resumed_child_state(
    *,
    tool_call_approved: bool,
    tool_call_metadata: Any,
    prompt: str,
) -> ResumedChildState | None:
    """Reconstruct a paused child run's history and `DeferredToolResults` from
    `RunContext.tool_call_metadata` when resuming an answered child approval.

    When a single child step emitted multiple parallel MCP approval requests,
    stores each user decision in `checkpoint.resolvedDecisions` and raises
    `ApprovalRequired` for the next undecided request until every pending call
    in that step has an explicit or scoped-trust decision.
    """
    if not tool_call_approved or not isinstance(tool_call_metadata, Mapping):
        return None
    raw_checkpoint = tool_call_metadata.get("child_checkpoint")
    if not isinstance(raw_checkpoint, Mapping):
        return None
    active_raw = raw_checkpoint.get("activeToolCallId")
    if not isinstance(active_raw, str) or not active_raw.strip():
        return None
    active_tc_id = active_raw.strip()

    raw_answer = tool_call_metadata.get("child_answer")
    answer: dict[str, Any] = (
        dict(raw_answer) if isinstance(raw_answer, Mapping) else {}
    )
    raw_payload = tool_call_metadata.get("child_payload")
    payload: dict[str, Any] = (
        dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
    )
    nested_raw = raw_checkpoint.get("nestedCheckpoints")
    nested: dict[str, dict[str, Any]] = (
        {
            str(k): dict(v)
            for k, v in nested_raw.items()
            if isinstance(k, str) and isinstance(v, Mapping)
        }
        if isinstance(nested_raw, Mapping)
        else {}
    )

    raw_pending = raw_checkpoint.get("pendingRequests")
    pending_entries: list[dict[str, Any]] = []
    if isinstance(raw_pending, Sequence) and not isinstance(
        raw_pending, (str, bytes)
    ):
        for entry in raw_pending:
            if not isinstance(entry, Mapping):
                continue
            tc_id = entry.get("childToolCallId")
            entry_payload = entry.get("payload")
            if isinstance(tc_id, str) and tc_id.strip():
                pending_entries.append(
                    {
                        "childToolCallId": tc_id.strip(),
                        "payload": (
                            dict(entry_payload)
                            if isinstance(entry_payload, Mapping)
                            else {}
                        ),
                    }
                )
    if not pending_entries:
        pending_entries = [
            {"childToolCallId": active_tc_id, "payload": dict(payload)}
        ]

    raw_decisions = raw_checkpoint.get("resolvedDecisions")
    resolved_decisions: dict[str, dict[str, Any]] = {}
    if isinstance(raw_decisions, Mapping):
        for k, v in raw_decisions.items():
            if isinstance(k, str) and isinstance(v, Mapping):
                resolved_decisions[k] = {
                    "answer": (
                        dict(v["answer"])
                        if isinstance(v.get("answer"), Mapping)
                        else {}
                    ),
                    "payload": (
                        dict(v["payload"])
                        if isinstance(v.get("payload"), Mapping)
                        else {}
                    ),
                }
    resolved_decisions[active_tc_id] = {
        "answer": dict(answer),
        "payload": dict(payload),
    }

    # Auto-resolve sibling MCP approvals in the same child step when the user
    # just granted scoped trust (`chat`, `bot`, or `server`) covering them.
    approved_now = _is_approved_answer(answer)
    scope_now = answer.get("scope")
    server_now = (
        payload.get("serverId").strip()
        if isinstance(payload.get("serverId"), str)
        and payload.get("serverId").strip()
        else None
    )
    if (
        approved_now
        and scope_now in ("chat", "bot", "server")
        and payload.get("reason") == "mcp_tool_approval"
        and server_now
    ):
        approved_bot_id = (
            payload.get("botId").strip()
            if isinstance(payload.get("botId"), str)
            and payload.get("botId").strip()
            else None
        )
        for item in pending_entries:
            sib_tc_id = item["childToolCallId"]
            if sib_tc_id in resolved_decisions or sib_tc_id in nested:
                continue
            sib_payload = item["payload"]
            if (
                sib_payload.get("reason") != "mcp_tool_approval"
                or sib_payload.get("serverId") != server_now
            ):
                continue
            if scope_now == "bot":
                sib_bot_id = (
                    sib_payload.get("botId").strip()
                    if isinstance(sib_payload.get("botId"), str)
                    and sib_payload.get("botId").strip()
                    else None
                )
                if sib_bot_id != approved_bot_id:
                    continue
            resolved_decisions[sib_tc_id] = {
                "answer": dict(answer),
                "payload": dict(sib_payload),
            }

    for item in pending_entries:
        next_tc_id = item["childToolCallId"]
        if next_tc_id not in resolved_decisions:
            next_checkpoint = dict(raw_checkpoint)
            next_checkpoint["activeToolCallId"] = next_tc_id
            next_checkpoint["pendingRequests"] = pending_entries
            next_checkpoint["resolvedDecisions"] = resolved_decisions
            raise ApprovalRequired(
                metadata={
                    "payload": dict(item["payload"]),
                    "checkpoint": next_checkpoint,
                }
            )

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

    all_calls: dict[str, Any] = {}
    carried_questions: list[dict[str, Any]] = []
    raw_deferred_questions = raw_checkpoint.get("deferredQuestions")
    if isinstance(raw_deferred_questions, Sequence) and not isinstance(
        raw_deferred_questions, (str, bytes)
    ):
        for q_entry in raw_deferred_questions:
            if not isinstance(q_entry, Mapping):
                continue
            q_tc_id = q_entry.get("toolCallId")
            q_payload = q_entry.get("payload")
            if isinstance(q_tc_id, str) and q_tc_id.strip():
                all_calls[q_tc_id.strip()] = (
                    "The user was prompted for tool permission first. "
                    "Your question has been recorded for the parent agent; "
                    "call `ask_parent` again only if you still need additional input."
                )
            if isinstance(q_payload, Mapping):
                carried_questions.extend(_extract_question_items(q_payload))

    all_approvals: dict[str, ToolApproved | ToolDenied] = {}
    all_metadata: dict[str, dict[str, Any]] = {}
    for item in pending_entries:
        tc_id = item["childToolCallId"]
        decision_entry = resolved_decisions[tc_id]
        item_answer = decision_entry["answer"]
        item_payload = decision_entry["payload"]
        if tc_id in nested:
            all_approvals[tc_id] = ToolApproved()
            all_metadata[tc_id] = {
                "child_checkpoint": dict(nested[tc_id]),
                "child_answer": item_answer,
                "child_payload": item_payload,
            }
        elif _is_approved_answer(item_answer):
            all_approvals[tc_id] = ToolApproved()
            if (
                item_payload.get("reason") == "mcp_tool_schema_drift"
                and "observedHash" in item_payload
            ):
                all_metadata[tc_id] = {
                    "approved_observed_hash": item_payload.get("observedHash"),
                }
        else:
            all_approvals[tc_id] = ToolDenied(
                format_permission_denial_reason(item_payload, item_answer)
            )
    deferred = DeferredToolResults(
        calls=all_calls, approvals=all_approvals, metadata=all_metadata
    )

    return ResumedChildState(
        child_run_id=child_run_id,
        started_at=started_at,
        usage=usage,
        existing_steps=existing_steps,
        message_history=message_history,
        deferred_tool_results=deferred,
        carried_questions=tuple(carried_questions),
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
    """Package a child's pending `permission` requests and serialized step
    checkpoint into an `ApprovalRequired` exception for the parent run."""
    perm_requests = [
        req
        for req in pending_requests
        if getattr(req, "kind", None) == "permission"
    ]
    if not perm_requests:
        return None

    queued_requests = [
        {
            "childToolCallId": req.tool_call_id,
            "payload": _enrich_bubbled_payload(
                raw_payload=req.payload,
                tool_name=req.tool_name,
                child_tool_call_id=req.tool_call_id,
                parent_tool_call_id=parent_tool_call_id,
                delegated_by=delegated_by,
                bot_id=bot_id,
                bot_name=bot_name,
                subagent_type=subagent_type,
                subagent_description=subagent_description,
            ),
        }
        for req in perm_requests
    ]
    active_entry = queued_requests[0]
    payload = dict(active_entry["payload"])

    deferred_questions = [
        {
            "toolCallId": req.tool_call_id,
            "payload": dict(req.payload),
        }
        for req in pending_requests
        if getattr(req, "kind", None) == "question"
        and getattr(req, "tool_call_id", None)
    ]
    nested_checkpoints = {
        req.tool_call_id: dict(req.checkpoint)
        for req in perm_requests
        if isinstance(getattr(req, "checkpoint", None), Mapping)
    }
    checkpoint: dict[str, Any] = {
        "kind": delegated_by,
        "childRunId": child_run_id,
        "prompt": prompt,
        "activeToolCallId": active_entry["childToolCallId"],
        "pendingRequests": queued_requests,
        "resolvedDecisions": {},
        "steps": [dump_model_message(msg) for msg in messages],
        "usage": [dict(item) for item in usage],
        "startedAt": started_at.isoformat(),
    }
    if bot_id:
        checkpoint["botId"] = bot_id
    if deferred_questions:
        checkpoint["deferredQuestions"] = deferred_questions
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
