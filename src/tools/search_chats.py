from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.core.quotes import strip_quote_block
from src.core.untrusted import frame_untrusted_text
from src.deps import RunDeps
from src.domain.message.repository import MessageRepository
from src.workflow.history import ATTACHMENT_MARKER

DEFAULT_SEARCH_LIMIT = 5
MAX_SEARCH_LIMIT = 10
MAX_QUERY_CHARS = 300


class ChatSearchSnippetResult(BaseModel):
    message_id: str
    role: str
    snippet: str
    created_at: str


class ChatSearchHit(BaseModel):
    chat_id: str
    title: str
    updated_at: str
    matches: list[ChatSearchSnippetResult]


class SearchChatsSuccess(BaseModel):
    success: Literal[True] = True
    query: str
    results: list[ChatSearchHit]


class SearchChatsError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


def _format_utc(dt: datetime) -> str:
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.isoformat().replace("+00:00", "Z")


def _clean_snippet(raw: str) -> str:
    cleaned = ATTACHMENT_MARKER.sub("", strip_quote_block(raw))
    return " ".join(cleaned.split())


async def search_chats(
    ctx: RunContext[RunDeps],
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARS,
            description=(
                "Full-text search query for earlier chats and messages. "
                "Supports keywords, quoted phrases, OR, and -excluded terms."
            ),
        ),
    ],
    limit: Annotated[
        int,
        Field(
            default=DEFAULT_SEARCH_LIMIT,
            ge=1,
            le=MAX_SEARCH_LIMIT,
            description="Maximum number of matching chats to return (1-10).",
        ),
    ] = DEFAULT_SEARCH_LIMIT,
    include_current_chat: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "Set true to also search earlier messages in the current chat "
                "(useful when earlier turns were compacted)."
            ),
        ),
    ] = False,
) -> SearchChatsSuccess | SearchChatsError:
    """Search the user's earlier non-incognito chats and messages by text.

    Use this when the user refers to something discussed in a past conversation
    or asks you to find earlier notes, decisions, links, or details across chats.
    """
    if ctx.deps.incognito:
        return SearchChatsError(
            error="search_chats_disabled_in_incognito",
            message="Chat search is disabled in incognito chats.",
        )
    user_id = ctx.deps.resource_id
    if not user_id:
        return SearchChatsError(
            error="missing_user_id",
            message="Missing user id.",
        )

    cleaned_query = query.strip()
    if not cleaned_query:
        return SearchChatsError(
            error="empty_query",
            message="Search query must not be empty.",
        )

    # Each bot owns a single continuous conversation, so bot-scoped search
    # always includes its canonical thread (recalling earlier compacted turns).
    exclude_chat_id = (
        None
        if (include_current_chat or ctx.deps.bot_id is not None)
        else (ctx.deps.thread_id or None)
    )
    hits = await MessageRepository.search_chats(
        user_id,
        cleaned_query,
        bot_id=ctx.deps.bot_id,
        exclude_chat_id=exclude_chat_id,
        limit=limit,
    )
    return SearchChatsSuccess(
        query=cleaned_query,
        results=[
            ChatSearchHit(
                chat_id=hit.chat_id,
                title=hit.title,
                updated_at=_format_utc(hit.updated_at),
                matches=[
                    ChatSearchSnippetResult(
                        message_id=snippet.message_id,
                        role=snippet.role,
                        snippet=frame_untrusted_text(
                            _clean_snippet(snippet.snippet),
                            source="chat_search",
                            label=f"{hit.chat_id}/{snippet.message_id}",
                        ),
                        created_at=_format_utc(snippet.created_at),
                    )
                    for snippet in hit.matches
                ],
            )
            for hit in hits
        ],
    )
