"""
Turns a finished workflow run into the `RunRecord` persisted in one transaction.

Every run stores its usage and provider cost (OpenRouter's reported cost) for
display; nothing is ever charged. An `aborted` run (abort signal), an `interrupted` run (the server
shut down mid-run) and a `failed` run keep any partial assistant text.

Usage and cost are stored on `chat_run` only, never on `message` rows. Each
`message` row holds one pydantic-ai `ModelMessage`; the UI rebuilds tool cards
from the tool-call / tool-return parts, and the UI file parts of a turn ride
along in the `metadata.files` of its user request / last response.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.generated_files import GeneratedFileRef, merge_generated_files
from src.core.quotes import QUOTE_PART_TYPE
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_USER_ABORT,
    TRIGGER_USER,
    MessageRecord,
    RunRecord,
)
from src.domain.message.models import QueuedMessageRecord, QueueMode
from src.domain.run_request.models import RunRequestRecord
from src.workflow.history import (
    dump_model_message,
    with_ui_data_parts,
    with_ui_files,
)
from src.workflow.payloads import extract_generated_files

SCHEDULE_TOOL_NAME = "schedule_follow_up"


def _scheduled_job_ids(tool_calls: list[dict]) -> tuple[str, ...]:
    ids: list[str] = []
    for call in tool_calls:
        output = call.get("output")
        if (
            call.get("toolName") == SCHEDULE_TOOL_NAME
            and isinstance(output, dict)
            and output.get("success")
            and output.get("action") in (None, "create")
            and isinstance(output.get("job_id"), str)
        ):
            ids.append(output["job_id"])
    return tuple(ids)


def run_cost_usd(usage: list[dict]) -> Decimal:
    """
    Provider cost in USD of one run's usage entries. Missing, non-numeric,
    non-finite or negative entries count as 0.
    """
    total = 0.0
    for entry in usage or []:
        cost = entry.get("costUsd")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            continue
        if math.isfinite(cost) and cost > 0:
            total += float(cost)
    return Decimal(str(round(total, 8)))


def run_status(*, finish_reason: str, error: str | None, has_messages: bool) -> str:
    if error is not None:
        return RUN_FAILED
    if finish_reason == "waiting_input":
        return RUN_WAITING_INPUT
    if finish_reason == "aborted":
        return RUN_ABORTED
    if finish_reason == "interrupted":
        return RUN_INTERRUPTED
    if finish_reason == "stop" and has_messages:
        return RUN_COMPLETED
    return RUN_FAILED


def resolve_stop_reason(status: str, stop_reason: str | None) -> str | None:
    """Derive `chat_run.stop_reason` consistent with the final `status`."""
    if status in (RUN_WAITING_INPUT, RUN_INTERRUPTED):
        return None
    if status == RUN_ABORTED:
        return STOP_USER_ABORT
    if status == RUN_FAILED:
        return STOP_ERROR
    if status == RUN_COMPLETED:
        return stop_reason or STOP_END_TURN
    return None


def user_file_keys(parts: list[dict] | None) -> tuple[str, ...]:
    """S3 keys of the uploaded files among the UI parts of a user message."""
    keys: list[str] = []
    for part in parts or []:
        if not isinstance(part, dict) or part.get("type") != "file":
            continue
        key = part.get("s3Key") or part.get("url")
        if (
            isinstance(key, str)
            and key
            and not key.startswith(("http", "blob:", "data:"))
        ):
            keys.append(key)
    return tuple(dict.fromkeys(keys))


def build_user_message(
    *,
    message_id: str,
    prompt: str,
    parts: list[dict] | None,
    role: str = "user",
    is_incognito: bool = False,
) -> MessageRecord:
    """
    The run's request row (seq 0): the prompt as a `ModelRequest`, the UI file
    parts in `metadata.files`, and `metadata.isIncognito` when the run started
    in incognito mode so resumed continuations preserve effective run mode. A
    `data` row (scheduled trigger card) keeps its UI parts in
    `metadata.dataParts` and is never replayed to a model.
    """
    ui_parts = [part for part in parts or [] if isinstance(part, dict)]
    meta_dict: dict[str, Any] = {}
    if role == "data":
        if ui_parts:
            meta_dict["dataParts"] = ui_parts
    else:
        files = [part for part in ui_parts if part.get("type") == "file"]
        if files:
            meta_dict["files"] = files
        quote_data = next(
            (
                part.get("data")
                for part in ui_parts
                if part.get("type") == QUOTE_PART_TYPE
                and isinstance(part.get("data"), dict)
            ),
            None,
        )
        if quote_data:
            meta_dict["quote"] = quote_data
    if is_incognito:
        meta_dict["isIncognito"] = True
    metadata = meta_dict or None
    request = ModelRequest(parts=[UserPromptPart(content=prompt)], metadata=metadata)
    return MessageRecord(
        id=message_id,
        role=role,
        seq=0,
        content=dump_model_message(request),
        file_keys=user_file_keys(ui_parts) if role != "data" else (),
    )


def build_queued_message(
    *,
    message_id: str,
    chat_id: str,
    user_id: str,
    run_id: str,
    mode: QueueMode,
    prompt: str,
    parts: list[dict] | None,
    model_id: str | None = None,
    timezone: str | None = None,
    is_incognito: bool = False,
    target_bot_id: str | None = None,
    client_capabilities: Sequence[str] = (),
) -> QueuedMessageRecord:
    """Build a queued `message` row tied to `run_id` so it survives restarts."""
    ui_parts = [part for part in parts or [] if isinstance(part, dict)]
    files = [part for part in ui_parts if part.get("type") == "file"]
    quote_data = next(
        (
            part.get("data")
            for part in ui_parts
            if part.get("type") == QUOTE_PART_TYPE
            and isinstance(part.get("data"), dict)
        ),
        None,
    )
    metadata: dict[str, Any] = {}
    if files:
        metadata["files"] = files
    if quote_data:
        metadata["quote"] = quote_data
    queued_run: dict[str, Any] = {}
    if model_id is not None:
        queued_run["modelId"] = model_id
    if timezone is not None:
        queued_run["timezone"] = timezone
    if is_incognito:
        queued_run["isIncognito"] = True
    if client_capabilities:
        queued_run["clientCapabilities"] = list(client_capabilities)
    if queued_run:
        metadata["queuedRun"] = queued_run
    request = ModelRequest(
        parts=[UserPromptPart(content=prompt)],
        metadata=metadata or None,
    )
    return QueuedMessageRecord(
        id=message_id,
        chat_id=chat_id,
        user_id=user_id,
        run_id=run_id,
        mode=mode,
        content=dump_model_message(request),
        file_keys=user_file_keys(ui_parts),
        target_bot_id=target_bot_id,
    )


STEER_PERMISSION_DENIAL_NOTE = "User sent a new message instead"


def permission_denial_text(
    request: Any, *, note: str = STEER_PERMISSION_DENIAL_NOTE
) -> str:
    """Standard tool-return string when a pending permission request is denied."""
    payload = (
        request.payload if isinstance(getattr(request, "payload", None), dict) else {}
    )
    raw_name = payload.get("toolName") or getattr(request, "tool_name", None)
    label = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else "this tool"
    )
    return f"The user denied permission to run {label}: {note}"


def build_permission_denial_tool_message(
    *,
    message_id: str,
    requests: Sequence[Any],
    call_tool_names: Mapping[str, str] | None = None,
    note: str = STEER_PERMISSION_DENIAL_NOTE,
) -> MessageRecord | None:
    """Build the synthetic tool-return `ModelRequest` that auto-denies pending
    permission tool calls when the user sends a steering message instead."""
    names_by_id = call_tool_names or {}
    parts = [
        ToolReturnPart(
            tool_name=names_by_id.get(req.tool_call_id)
            or req.tool_name
            or "permission",
            tool_call_id=req.tool_call_id,
            content=permission_denial_text(req, note=note),
        )
        for req in requests
        if getattr(req, "tool_call_id", None)
    ]
    if not parts:
        return None
    return MessageRecord(
        id=message_id,
        role="assistant",
        seq=0,
        content=dump_model_message(ModelRequest(parts=parts)),
    )


def build_question_answer_tool_message(
    *,
    message_id: str,
    requests: Sequence[Any],
    prompt: str,
) -> MessageRecord | None:
    """Build the synthetic tool-return `ModelRequest` that resolves pending
    question tool calls when the user sends a message instead."""
    parts = [
        ToolReturnPart(
            tool_name=req.tool_name or "question",
            tool_call_id=req.tool_call_id,
            content=f"The user replied instead: {prompt}",
        )
        for req in requests
        if getattr(req, "tool_call_id", None)
    ]
    if not parts:
        return None
    return MessageRecord(
        id=message_id,
        role="assistant",
        seq=0,
        content=dump_model_message(ModelRequest(parts=parts)),
    )


def build_step_records(
    *,
    assistant_message_id: str,
    messages: Sequence[Any],
    first_seq: int = 1,
    compacted_count: int = 0,
    step_identities: Mapping[int, tuple[str, str]] | None = None,
    assistant_file_keys: Sequence[str] = (),
) -> tuple[MessageRecord, ...]:
    """One `message` row per `ModelMessage` of the agent turn. Ids and `seq`
    only depend on the position (or explicit `step_identities` for injected
    steering messages and resumed rows), so a row stored at a step boundary is
    the same row the final record carries."""
    identities = step_identities or {}
    used_ids = {msg_id for msg_id, _ in identities.values()}
    assigned_primary = any(
        msg_id == assistant_message_id
        for msg_id, role in identities.values()
        if role == "assistant"
    )
    file_keys_tuple = tuple(dict.fromkeys(assistant_file_keys))
    attached_file_keys = False
    records: list[MessageRecord] = []
    for i, message in enumerate(messages):
        if i in identities:
            msg_id, role = identities[i]
        else:
            role = "assistant"
            if not assigned_primary and assistant_message_id not in used_ids:
                msg_id = assistant_message_id
                assigned_primary = True
            else:
                msg_id = f"{assistant_message_id}:{i}"
                # Never collide with a client-supplied steering message id.
                suffix = 1
                while msg_id in used_ids:
                    msg_id = f"{assistant_message_id}:{i}:{suffix}"
                    suffix += 1
            used_ids.add(msg_id)
        row_file_keys: tuple[str, ...] = ()
        if role == "assistant" and not attached_file_keys and file_keys_tuple:
            row_file_keys = file_keys_tuple
            attached_file_keys = True
        records.append(
            MessageRecord(
                id=msg_id,
                role=role,
                seq=first_seq + i,
                content=dump_model_message(message),
                file_keys=row_file_keys,
                compacted=i < compacted_count,
            )
        )
    return tuple(records)


def build_run_record(
    *,
    run_id: str,
    chat_id: str,
    user_id: str,
    model: str | None,
    prompt: str,
    user_message: MessageRecord | None,
    assistant_message_id: str,
    final_text: str,
    tool_calls: list[dict],
    usage: list[dict],
    new_messages: list,
    finish_reason: str,
    error: str | None,
    stop_reason: str | None = None,
    started_at: datetime | None = None,
    trigger: str = TRIGGER_USER,
    completed_steps: Sequence[Any] = (),
    step_text_offset: int = 0,
    final_reasoning: str = "",
    step_reasoning_offset: int = 0,
    compacted_count: int = 0,
    step_identities: Mapping[int, tuple[str, str]] | None = None,
    pending_requests: Sequence[RunRequestRecord] = (),
    data_parts: Sequence[dict[str, Any]] = (),
    generated_files: Sequence[GeneratedFileRef | Mapping[str, Any]] = (),
) -> RunRecord:
    """`completed_steps` are the messages after the prompt that were already
    stored at step boundaries; `step_text_offset` is how much of `final_text`
    they cover. A run that did not complete keeps them and the text of the
    step it was in."""
    status = run_status(
        finish_reason=finish_reason,
        error=error,
        has_messages=bool(new_messages or completed_steps),
    )
    resolved_stop_reason = resolve_stop_reason(status, stop_reason)
    # The user row carries the prompt request (`new_messages[0]`), so the
    # assistant rows hold only what followed it.
    replies: list[Any]
    if status == RUN_COMPLETED:
        replies = list(new_messages[1:]) if new_messages else list(completed_steps)
    elif status == RUN_WAITING_INPUT:
        replies = list(completed_steps)
    else:
        replies = list(completed_steps)
        partial_reasoning = final_reasoning[step_reasoning_offset:]
        partial_text = final_text[step_text_offset:]
        # Only persist a reasoning-only partial step on terminal user aborts;
        # on `interrupted` runs with no answer text yet, leaving it out lets
        # `POST /runs/{id}/resume` re-call the model instead of treating the
        # turn as already completed.
        keep_partial_reasoning = bool(partial_reasoning.strip()) and (
            status == RUN_ABORTED or bool(partial_text)
        )
        if error is None and (keep_partial_reasoning or partial_text):
            partial_parts: list[Any] = []
            if keep_partial_reasoning:
                partial_parts.append(ThinkingPart(content=partial_reasoning))
            if partial_text:
                partial_parts.append(TextPart(content=partial_text))
            replies.append(ModelResponse(parts=partial_parts))

    files = merge_generated_files(generated_files, extract_generated_files(tool_calls))
    assistant_messages: tuple[MessageRecord, ...] = ()
    if replies and (
        final_text or final_reasoning.strip() or tool_calls or completed_steps or files
    ):
        ui_data_parts = [part for part in data_parts if isinstance(part, dict)]
        last_response = max(
            (i for i, m in enumerate(replies) if isinstance(m, ModelResponse)),
            default=None,
        )
        decorated_replies: list[Any] = []
        for i, message in enumerate(replies):
            if i == last_response:
                message = with_ui_files(message, files)
                message = with_ui_data_parts(message, ui_data_parts)
            decorated_replies.append(message)
        assistant_file_keys = user_file_keys(files)
        assistant_messages = build_step_records(
            assistant_message_id=assistant_message_id,
            messages=decorated_replies,
            compacted_count=compacted_count,
            step_identities=step_identities,
            assistant_file_keys=assistant_file_keys,
        )

    if status == RUN_FAILED:
        run_error = error or (
            f"finish_reason={finish_reason}"
            if finish_reason != "stop"
            else "run produced no messages"
        )
    else:
        run_error = None

    return RunRecord(
        id=run_id,
        chat_id=chat_id,
        user_id=user_id,
        status=status,
        stop_reason=resolved_stop_reason,
        error=run_error,
        model=model,
        usage=usage,
        provider_cost_usd=run_cost_usd(usage),
        user_message=user_message,
        assistant_messages=assistant_messages,
        scheduled_job_ids=_scheduled_job_ids(tool_calls),
        pending_requests=tuple(pending_requests) if status == RUN_WAITING_INPUT else (),
        started_at=started_at,
        trigger=trigger,
    )
