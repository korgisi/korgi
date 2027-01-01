"""
pydantic-ai message history from the shared `message` table.

Every `message` row holds exactly one pydantic-ai `ModelMessage` in
`content`: a run writes its user request (role `user`, seq 0) followed by one
row per model response / tool-return request of the agent turn (role
`assistant`). Concatenating the rows in chat order (created_at, seq, id)
therefore rebuilds the exact conversation, with each tool call next to its
result. A `data` row is a request the UI renders as a card (its UI parts in
`metadata.dataParts`): scheduled trigger cards carry the job's prompt and
compaction summary rows (`is_summary = True`) carry the compacted summary, so
both replay like any request, while legacy empty `data` rows are skipped.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

# The prompt carries a text marker per attachment so the model knows to call
# `retrieve_attachment`; the UI shows the file part instead.
ATTACHMENT_MARKER = re.compile(r"^\[ATTACHMENT: [^\n]*\]$", re.MULTILINE)

INTERRUPTED_TOOL_MESSAGE = (
    "This tool call was interrupted before its result was recorded. "
    "It may have already executed; do not assume it failed without checking, "
    "and do not silently repeat side effects."
)


def _binary_placeholder(item: BinaryContent) -> dict[str, Any]:
    return {
        "omittedBinary": True,
        "mediaType": item.media_type,
        "sizeBytes": len(item.data),
    }


def _strip_binary_value(value: Any) -> tuple[Any, bool]:
    """Recursively replace `BinaryContent` and raw byte buffers with compact
    metadata placeholders. Returns `(cleaned_value, changed)`."""
    if isinstance(value, BinaryContent):
        return _binary_placeholder(value), True
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {
            "omittedBinary": True,
            "mediaType": "application/octet-stream",
            "sizeBytes": len(value),
        }, True
    if isinstance(value, list):
        changed = False
        cleaned_list: list[Any] = []
        for item in value:
            cleaned_item, item_changed = _strip_binary_value(item)
            cleaned_list.append(cleaned_item)
            changed = changed or item_changed
        return (cleaned_list, True) if changed else (value, False)
    if isinstance(value, tuple):
        changed = False
        cleaned_items: list[Any] = []
        for item in value:
            cleaned_item, item_changed = _strip_binary_value(item)
            cleaned_items.append(cleaned_item)
            changed = changed or item_changed
        return (tuple(cleaned_items), True) if changed else (value, False)
    if isinstance(value, dict):
        changed = False
        cleaned_dict: dict[Any, Any] = {}
        for key, item in value.items():
            cleaned_item, item_changed = _strip_binary_value(item)
            cleaned_dict[key] = cleaned_item
            changed = changed or item_changed
        return (cleaned_dict, True) if changed else (value, False)
    return value, False


def strip_binary_parts(message: ModelMessage) -> ModelMessage:
    """Remove raw binary/base64 payloads from a `ModelMessage` before it is
    serialised to Postgres `message.content` JSONB.

    Generated files are persisted to S3 (`generated/{uuid}`) and referenced via
    `metadata.files`; raw bytes must never land in `message.content`.
    """
    if isinstance(message, ModelResponse):
        if not any(isinstance(part, FilePart) for part in message.parts):
            return message
        filtered = [part for part in message.parts if not isinstance(part, FilePart)]
        return replace(message, parts=filtered)

    if isinstance(message, ModelRequest):
        changed = False
        new_parts: list[Any] = []
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                cleaned_content, content_changed = _strip_binary_value(part.content)
                if content_changed:
                    new_parts.append(replace(part, content=cleaned_content))
                    changed = True
                    continue
            elif isinstance(part, UserPromptPart):
                content = part.content
                if (
                    not isinstance(content, str)
                    and isinstance(content, Sequence)
                    and any(isinstance(item, BinaryContent) for item in content)
                ):
                    cleaned_user_items = [
                        f"[omitted binary: {item.media_type}]"
                        if isinstance(item, BinaryContent)
                        else item
                        for item in content
                    ]
                    new_parts.append(replace(part, content=cleaned_user_items))
                    changed = True
                    continue
            new_parts.append(part)
        return replace(message, parts=new_parts) if changed else message

    return message


def dump_model_message(message: ModelMessage) -> dict[str, Any]:
    """`message.content` for one `ModelMessage` (always free of raw binary)."""
    sanitized = strip_binary_parts(message)
    return ModelMessagesTypeAdapter.dump_python([sanitized], mode="json")[0]


def load_model_message(content: dict[str, Any]) -> ModelMessage:
    return ModelMessagesTypeAdapter.validate_python([content])[0]


def with_ui_files(message: ModelMessage, files: list[dict[str, Any]]) -> ModelMessage:
    """Attach UI `file` parts to `metadata.files` (never sent to a model)."""
    if not files:
        return message
    return replace(message, metadata={**(message.metadata or {}), "files": files})


def with_ui_data_parts(
    message: ModelMessage, data_parts: list[dict[str, Any]]
) -> ModelMessage:
    """Attach UI `data-*` parts to `metadata.dataParts` (never sent to a model)."""
    if not data_parts:
        return message
    return replace(
        message, metadata={**(message.metadata or {}), "dataParts": data_parts}
    )


def prompt_text_from_content(content: Mapping[str, Any] | None) -> str:
    """Extract raw `user-prompt` text (including attachment markers) from a
    dumped `ModelRequest` row."""
    if not isinstance(content, Mapping):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping) or part.get("part_kind") != "user-prompt":
            continue
        value = part.get("content")
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(item for item in value if isinstance(item, str))
    return "\n".join(texts)


def user_parts_from_content(content: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """UI parts (`text` and `file`) extracted from a stored user `ModelRequest`."""
    text = ATTACHMENT_MARKER.sub("", prompt_text_from_content(content)).strip()
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    metadata = content.get("metadata") if isinstance(content, Mapping) else None
    if isinstance(metadata, Mapping):
        parts.extend(metadata.get("files") or [])
    return parts


def run_is_incognito_from_rows(rows: Sequence[Any]) -> bool:
    """Whether a run's stored request row (`seq == 0`) recorded `isIncognito`."""
    for row in rows:
        if getattr(row, "seq", None) != 0:
            continue
        content = getattr(row, "content", None)
        if not isinstance(content, Mapping):
            continue
        metadata = content.get("metadata")
        if isinstance(metadata, Mapping) and bool(metadata.get("isIncognito")):
            return True
    return False


def attribute_bot_response(message: ModelMessage, bot_name: str) -> ModelMessage:
    """Prefix the first non-empty text part of a peer bot's `ModelResponse`
    with `[Bot: <Name>]: ` so the current speaker distinguishes peer turns
    from its own."""
    if not isinstance(message, ModelResponse):
        return message
    cleaned_name = bot_name.strip()
    if not cleaned_name:
        return message
    prefix = f"[Bot: {cleaned_name}]: "
    prefixed = False
    new_parts: list[Any] = []
    for part in message.parts:
        if not prefixed and isinstance(part, TextPart) and part.content:
            content = (
                part.content
                if part.content.startswith(prefix)
                else f"{prefix}{part.content}"
            )
            new_parts.append(replace(part, content=content))
            prefixed = True
        else:
            new_parts.append(part)
    if not prefixed:
        return message
    return replace(message, parts=new_parts)


def rows_to_model_messages(
    rows: Sequence[Any],
    *,
    speaker_bot_id: str | None = None,
    attribute_other_bots: bool = False,
) -> list[ModelMessage]:
    """Rebuild pydantic-ai history from message rows (chat order).

    When `attribute_other_bots=True`, assistant `ModelResponse` rows whose
    loaded `row.run.bot_id` belongs to a different bot than `speaker_bot_id`
    are prefixed with `[Bot: <Name>]: ` so each speaker tells peer turns apart.
    """
    history: list[ModelMessage] = []
    for row in rows:
        if not row.content:
            continue
        message = load_model_message(row.content)
        if not message.parts:
            continue
        if attribute_other_bots and isinstance(message, ModelResponse):
            run = getattr(row, "run", None)
            row_bot_id = getattr(run, "bot_id", None) if run is not None else None
            if row_bot_id is not None and row_bot_id != speaker_bot_id:
                bot = getattr(run, "bot", None)
                row_bot_name = getattr(bot, "name", None) if bot is not None else None
                if isinstance(row_bot_name, str) and row_bot_name.strip():
                    message = attribute_bot_response(message, row_bot_name)
        history.append(message)
    return history


def interrupted_tool_return_part(call: ToolCallPart) -> ToolReturnPart:
    """Synthetic tool return for a `ToolCallPart` whose result was never stored."""
    return ToolReturnPart(
        tool_name=call.tool_name,
        tool_call_id=call.tool_call_id,
        content={
            "interrupted": True,
            "error": "tool_call_interrupted",
            "message": INTERRUPTED_TOOL_MESSAGE,
        },
    )


def order_tool_returns_before_user_prompts(
    messages: Sequence[ModelMessage],
) -> list[ModelMessage]:
    """Keep every tool return for an assistant `ModelResponse` ahead of any
    interleaved `UserPromptPart` in the contiguous `ModelRequest` block that
    follows it.

    A partial chat-message answer during a mixed `waiting_input` pause stores
    the answered tool return and the user's message before sibling deferred
    calls (`ui_prompt` / `permission`) resolve; strict providers require all
    tool returns for a tool-calling assistant turn to precede the next user
    message.
    """
    ordered: list[ModelMessage] = []
    total = len(messages)
    i = 0
    while i < total:
        message = messages[i]
        ordered.append(message)
        if not isinstance(message, ModelResponse):
            i += 1
            continue

        call_ids = {
            part.tool_call_id
            for part in message.parts
            if isinstance(part, ToolCallPart) and part.tool_call_id
        }
        if not call_ids:
            i += 1
            continue

        j = i + 1
        while j < total and isinstance(messages[j], ModelRequest):
            j += 1

        block = messages[i + 1 : j]
        saw_non_matching = False
        needs_reorder = False
        for req in block:
            for part in req.parts:
                is_matching = (
                    isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id in call_ids
                )
                if is_matching:
                    if saw_non_matching:
                        needs_reorder = True
                        break
                else:
                    saw_non_matching = True
            if needs_reorder:
                break

        if not needs_reorder:
            ordered.extend(block)
        else:
            tool_reqs: list[ModelRequest] = []
            other_reqs: list[ModelRequest] = []
            for req in block:
                matching = [
                    part
                    for part in req.parts
                    if isinstance(part, (ToolReturnPart, RetryPromptPart))
                    and part.tool_call_id in call_ids
                ]
                remaining = [
                    part
                    for part in req.parts
                    if not (
                        isinstance(part, (ToolReturnPart, RetryPromptPart))
                        and part.tool_call_id in call_ids
                    )
                ]
                if matching and not remaining:
                    tool_reqs.append(req)
                elif remaining and not matching:
                    other_reqs.append(req)
                else:
                    if matching:
                        tool_reqs.append(replace(req, parts=matching))
                    if remaining:
                        other_reqs.append(replace(req, parts=remaining))
            ordered.extend(tool_reqs)
            ordered.extend(other_reqs)

        i = j

    return ordered


def split_trailing_user_prompts_for_deferred_resume(
    messages: Sequence[ModelMessage],
) -> tuple[list[ModelMessage], list[ModelRequest]]:
    """Separate `UserPromptPart`s appearing after the last `ModelResponse` so
    `DeferredToolResults` appends remaining `ToolReturnPart`s directly after
    that response before re-attaching the user prompt(s)."""
    last_resp_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], ModelResponse):
            last_resp_idx = idx
            break
    if last_resp_idx < 0 or last_resp_idx == len(messages) - 1:
        return list(messages), []

    prefix = list(messages[: last_resp_idx + 1])
    kept_tail: list[ModelMessage] = []
    trailing_users: list[ModelRequest] = []
    for msg in messages[last_resp_idx + 1 :]:
        if not isinstance(msg, ModelRequest):
            kept_tail.append(msg)
            continue
        user_parts = [part for part in msg.parts if isinstance(part, UserPromptPart)]
        other_parts = [
            part for part in msg.parts if not isinstance(part, UserPromptPart)
        ]
        if not user_parts:
            kept_tail.append(msg)
        elif not other_parts:
            trailing_users.append(msg)
        else:
            kept_tail.append(replace(msg, parts=other_parts))
            trailing_users.append(replace(msg, parts=user_parts))
    return [*prefix, *kept_tail], trailing_users


def repair_orphaned_tool_calls(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Close any unresolved `ToolCallPart` in `messages` with a synthetic
    interrupted `ToolReturnPart` so the history is valid for a new turn.

    A run cut off after persisting a `ModelResponse` with tool calls — before
    its tool results are stored — leaves dangling `ToolCallPart`s. pydantic-ai
    refuses to append a new `UserPromptPart` when history has unprocessed tool
    calls, and model providers reject unpaired `tool_calls`.
    """
    messages = order_tool_returns_before_user_prompts(messages)
    repaired: list[ModelMessage] = []
    total = len(messages)
    i = 0
    while i < total:
        message = messages[i]
        repaired.append(message)
        if not isinstance(message, ModelResponse):
            i += 1
            continue

        tool_calls = [part for part in message.parts if isinstance(part, ToolCallPart)]
        if not tool_calls:
            i += 1
            continue

        resolved_ids: set[str] = set()
        pending_mixed: ModelRequest | None = None
        j = i + 1
        while j < total and isinstance(messages[j], ModelRequest):
            req = messages[j]
            tool_response_ids = [
                part.tool_call_id
                for part in req.parts
                if isinstance(part, (ToolReturnPart, RetryPromptPart))
                and part.tool_call_id
            ]
            if not tool_response_ids:
                break
            resolved_ids.update(tool_response_ids)
            has_user_prompt = any(
                isinstance(part, UserPromptPart) for part in req.parts
            )
            if has_user_prompt:
                pending_mixed = req
                j += 1
                break
            repaired.append(req)
            j += 1

        missing_parts = [
            interrupted_tool_return_part(call)
            for call in tool_calls
            if call.tool_call_id not in resolved_ids
        ]
        if missing_parts:
            repaired.append(ModelRequest(parts=missing_parts))
        if pending_mixed is not None:
            repaired.append(pending_mixed)

        i = j

    return repaired


def prepare_chat_history(
    messages: Sequence[ModelMessage],
    *,
    resume: bool = False,
    run_compacted: bool = False,
) -> list[ModelMessage]:
    """Prepare loaded chat history for a model turn.

    Repairs orphaned tool calls for new turns and for pre-run history on
    uncompacted resumes, while skipping repair on compacted resumes where
    `plan_resume` inspects the resumed run's uncompacted tail directly.
    """
    if resume and run_compacted:
        return order_tool_returns_before_user_prompts(messages)
    return repair_orphaned_tool_calls(messages)


def starts_ui_message(row: Any, previous: Any | None) -> bool:
    """
    Whether `row` opens a new UI message: the role changes, the run changes,
    or `seq` restarts (a new run whose rows carry no `run_id`, e.g. a fork).
    The rows of one agent turn — model responses and tool returns — always
    stay in the same UI message.
    """
    if previous is None:
        return True
    return (
        row.role != previous.role
        or row.run_id != previous.run_id
        or row.seq <= previous.seq
    )
