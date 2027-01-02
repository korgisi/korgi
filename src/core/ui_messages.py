"""Stored `message` rows folded into the UI's chat messages.

Every row holds exactly one pydantic-ai `ModelMessage`. A run writes its user
request (role `user`, seq 0) and then one row per model response and
tool-return request of the agent turn (role `assistant`). The UI shows one
message per user row and one per agent turn, so the consecutive rows of a turn
are folded together (`starts_ui_message` decides where a message begins).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.core.untrusted import unwrap_untrusted_for_ui
from src.db.models import Bookmark, ChatRun, Message
from src.mcp.discovery import unwrap_mcp_call
from src.workflow.history import (
    ATTACHMENT_MARKER,
    starts_ui_message,
    user_parts_from_content,
)

FINISH_REASON_BY_STATUS = {
    "completed": "stop",
    "aborted": "aborted",
    "failed": "error",
    "interrupted": "interrupted",
}


@dataclass(frozen=True)
class UiChatMessage:
    id: str
    role: str
    parts: list[dict[str, Any]]
    metadata: dict[str, Any] | None
    run_id: str | None
    is_forked: bool
    created_at: datetime | None
    bookmarked_at: datetime | None


@dataclass(frozen=True)
class UiQueuedMessage:
    id: str
    chat_id: str
    run_id: str | None
    mode: str
    parts: list[dict[str, Any]]
    created_at: datetime


def run_message_metadata(run: ChatRun | None) -> dict[str, Any] | None:
    """UI metadata of an assistant message, from the run that produced it.
    Usage and cost live only on `chat_run`."""
    if run is None:
        return None
    metadata: dict[str, Any] = {}
    finish_reason = FINISH_REASON_BY_STATUS.get(run.status)
    if finish_reason:
        metadata["finishReason"] = finish_reason
    metadata.update(
        runStatus=run.status,
        model=run.model,
        inputTokens=run.input_tokens,
        outputTokens=run.output_tokens,
        cacheReadTokens=run.cache_read_tokens,
        cacheWriteTokens=run.cache_write_tokens,
        totalTokens=run.total_tokens,
    )
    if run.stop_reason is not None:
        metadata["stopReason"] = run.stop_reason
    if run.provider_cost_usd is not None:
        metadata["cost"] = float(run.provider_cost_usd)
    bot_id = getattr(run, "bot_id", None)
    if bot_id is not None:
        metadata["botId"] = bot_id
        bot = getattr(run, "bot", None)
        if bot is not None:
            metadata["botName"] = bot.name
            metadata["botAvatar"] = bot.avatar
    return metadata


def _parts(content: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    parts = content.get("parts") if content else None
    return (
        [part for part in parts if isinstance(part, dict)]
        if isinstance(parts, list)
        else []
    )


def _metadata(content: Mapping[str, Any] | None) -> Mapping[str, Any]:
    metadata = content.get("metadata") if content else None
    return metadata if isinstance(metadata, dict) else {}


def _parse_args(args: Any) -> dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def turn_tool_calls(contents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Tool calls of an agent turn, each paired with its result."""
    calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for content in contents:
        for part in _parts(content):
            kind = part.get("part_kind")
            call_id = str(part.get("tool_call_id") or "")
            if kind == "tool-call":
                raw_name = str(part.get("tool_name") or "unknown")
                display_name, display_input = unwrap_mcp_call(
                    raw_name, _parse_args(part.get("args"))
                )
                call = {
                    "toolCallId": call_id,
                    "toolName": display_name,
                    "input": display_input if isinstance(display_input, dict) else {},
                }
                calls.append(call)
                by_id[call_id] = call
            elif kind in ("tool-return", "retry-prompt"):
                call = by_id.get(call_id)
                if call is None:
                    continue
                call["output"] = (
                    {"retry": True, "content": part.get("content")}
                    if kind == "retry-prompt"
                    else unwrap_untrusted_for_ui(part.get("content"))
                )
    return calls


def _user_parts(content: Mapping[str, Any]) -> list[dict[str, Any]]:
    return user_parts_from_content(content)


def _join_response_texts(chunks: Sequence[str]) -> str:
    result = ""
    for chunk in chunks:
        if not chunk:
            continue
        if not result:
            result = chunk
            continue
        if not result.strip() or not chunk.strip():
            result += chunk
            continue
        result = f"{result.rstrip()}\n\n{chunk.lstrip('\n')}"
    return result


def _assistant_parts(contents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    pending_step_texts: list[str] = []

    def flush_pending_texts() -> None:
        if not pending_step_texts:
            return
        joined = _join_response_texts(pending_step_texts)
        pending_step_texts.clear()
        if joined:
            parts.append({"type": "text", "text": joined})

    for content in contents:
        if content.get("kind") != "response":
            continue
        step_text_pieces: list[str] = []
        for part in _parts(content):
            part_kind = part.get("part_kind")
            if part_kind == "thinking":
                thought = str(part.get("content") or "")
                if thought.strip():
                    if step_text_pieces:
                        pending_step_texts.append("".join(step_text_pieces))
                        step_text_pieces.clear()
                    flush_pending_texts()
                    parts.append({"type": "reasoning", "text": thought})
            elif part_kind == "text":
                raw_piece = str(part.get("content") or "")
                piece = (
                    ATTACHMENT_MARKER.sub("", raw_piece).strip()
                    if ATTACHMENT_MARKER.search(raw_piece)
                    else raw_piece
                )
                if piece:
                    step_text_pieces.append(piece)
        if step_text_pieces:
            pending_step_texts.append("".join(step_text_pieces))

    flush_pending_texts()
    file_parts: list[dict[str, Any]] = []
    file_index_by_url: dict[str, int] = {}
    data_parts: list[dict[str, Any]] = []
    data_index_by_id: dict[str, int] = {}
    for content in contents:
        meta = _metadata(content)
        for file_part in meta.get("files") or []:
            if not isinstance(file_part, dict):
                continue
            file_url = file_part.get("url")
            if (
                isinstance(file_url, str)
                and file_url
                and file_url in file_index_by_url
            ):
                file_parts[file_index_by_url[file_url]] = file_part
            else:
                if isinstance(file_url, str) and file_url:
                    file_index_by_url[file_url] = len(file_parts)
                file_parts.append(file_part)
        for part in meta.get("dataParts") or []:
            if not isinstance(part, dict):
                continue
            part_id = part.get("id")
            if isinstance(part_id, str) and part_id and part_id in data_index_by_id:
                data_parts[data_index_by_id[part_id]] = part
            else:
                if isinstance(part_id, str) and part_id:
                    data_index_by_id[part_id] = len(data_parts)
                data_parts.append(part)
    parts.extend(file_parts)
    parts.extend(data_parts)
    return parts


def _assistant_metadata(
    contents: Sequence[Mapping[str, Any]], run_metadata: dict[str, Any] | None
) -> dict[str, Any] | None:
    tool_calls = turn_tool_calls(contents)
    if not tool_calls:
        return run_metadata
    return {**(run_metadata or {}), "toolCalls": tool_calls}


def to_chat_messages(
    rows: Sequence[Message],
    bookmarks: Mapping[str, datetime] | None = None,
    *,
    existing_assistant_run_ids: AbstractSet[str] | None = None,
) -> list[UiChatMessage]:
    """Fold `rows` (chat order: created_at, seq, id) into UI messages. A
    message takes the id of its first row; an assistant message gets its run's
    usage and cost as metadata (`rows` need their `run` loaded).
    `bookmarks` maps the viewer's bookmarked message ids to when."""
    groups: list[list[Message]] = []
    for index, row in enumerate(rows):
        if starts_ui_message(row, rows[index - 1] if index else None):
            groups.append([row])
        else:
            groups[-1].append(row)

    assistant_run_ids = {
        group[0].run_id
        for group in groups
        if group[0].role == "assistant" and group[0].run_id is not None
    }
    if existing_assistant_run_ids:
        assistant_run_ids.update(existing_assistant_run_ids)

    messages: list[UiChatMessage] = []
    for group in groups:
        first = group[0]
        contents = [row.content for row in group]
        metadata: dict[str, Any] | None = None
        if first.role == "user":
            parts = _user_parts(first.content)
        elif first.role == "data":
            parts = list(_metadata(first.content).get("dataParts") or [])
        else:
            parts = _assistant_parts(contents)
            metadata = _assistant_metadata(contents, run_message_metadata(first.run))
        messages.append(
            UiChatMessage(
                id=first.id,
                role=first.role,
                parts=parts,
                metadata=metadata,
                run_id=first.run_id,
                is_forked=first.is_forked,
                created_at=first.created_at,
                bookmarked_at=(bookmarks or {}).get(first.id),
            )
        )
        if (
            first.role == "user"
            and first.run is not None
            and first.run.status == "failed"
            and first.run_id is not None
            and first.run_id not in assistant_run_ids
        ):
            messages.append(
                UiChatMessage(
                    id=f"failed:{first.run_id}",
                    role="assistant",
                    parts=[],
                    metadata=run_message_metadata(first.run),
                    run_id=first.run_id,
                    is_forked=first.is_forked,
                    created_at=first.run.completed_at or first.created_at,
                    bookmarked_at=None,
                )
            )
    return messages


def to_queued_messages(rows: Sequence[Message]) -> list[UiQueuedMessage]:
    """Convert pending queued `Message` rows into UI queued-message items."""
    return [
        UiQueuedMessage(
            id=row.id,
            chat_id=row.chat_id,
            run_id=row.run_id,
            mode=row.queue_mode or "steer",
            parts=_user_parts(row.content),
            created_at=row.created_at,
        )
        for row in rows
    ]


def bookmark_to_chat_message(bookmark: Bookmark) -> UiChatMessage:
    """The UI message of a bookmark: its copied turn with the usage and cost
    captured when it was bookmarked. It keeps the original message id, so
    unbookmarking works the same from the chat and from the bookmarks list."""
    return UiChatMessage(
        id=bookmark.message_id,
        role="assistant",
        parts=_assistant_parts(bookmark.content),
        metadata=_assistant_metadata(bookmark.content, bookmark.meta),
        run_id=bookmark.run_id,
        is_forked=False,
        created_at=None,
        bookmarked_at=bookmark.created_at,
    )
