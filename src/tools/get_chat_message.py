from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.core.quotes import TOOL_MESSAGE_MAX_CHARS, quote_author_label
from src.deps import RunDeps
from src.domain.message.repository import MessageRepository


class GetChatMessageSuccess(BaseModel):
    success: Literal[True] = True
    chat_id: str
    message_id: str
    role: Literal["user", "assistant"]
    author: str
    created_at: str
    content: str
    truncated: bool


class GetChatMessageError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


def _format_utc(dt: datetime) -> str:
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.isoformat().replace("+00:00", "Z")


async def get_chat_message(
    ctx: RunContext[RunDeps],
    message_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description=(
                "The message_id of a quoted message or search_chats hit whose "
                "full verbatim text you need to read."
            ),
        ),
    ],
) -> GetChatMessageSuccess | GetChatMessageError:
    """Read the full verbatim text of a specific user or assistant message by id.

    Use this when a `<quoted_message>` in the user's prompt was truncated, or
    when a `search_chats` snippet isn't enough and you need the complete turn.
    """
    if ctx.deps.incognito:
        return GetChatMessageError(
            error="get_chat_message_disabled_in_incognito",
            message="Message lookup is disabled in incognito chats.",
        )
    user_id = ctx.deps.resource_id
    if not user_id:
        return GetChatMessageError(
            error="missing_user_id",
            message="Message lookup is unavailable without a user context.",
        )

    cleaned_id = message_id.strip()
    if not cleaned_id:
        return GetChatMessageError(
            error="empty_message_id",
            message="Provide a non-empty message_id.",
        )

    turn = await MessageRepository.get_readable_message_for_tool(
        user_id=user_id,
        message_id=cleaned_id,
        bot_id=ctx.deps.bot_id,
        thread_id=ctx.deps.thread_id,
    )
    if turn is None:
        return GetChatMessageError(
            error="message_not_found",
            message=f"No accessible message found with id '{cleaned_id}'.",
        )

    content = turn.full_text
    truncated = len(content) > TOOL_MESSAGE_MAX_CHARS
    if truncated:
        content = content[:TOOL_MESSAGE_MAX_CHARS].rstrip() + "…"

    return GetChatMessageSuccess(
        chat_id=turn.chat_id,
        message_id=turn.message_id,
        role=turn.role,
        author=quote_author_label(turn.role, turn.bot_name),
        created_at=_format_utc(turn.created_at),
        content=content,
        truncated=truncated,
    )
