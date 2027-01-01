from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.core.secret_scrub import contains_secret_pattern
from src.deps import RunDeps
from src.domain.user_memory.models import (
    MAX_MEMORIES_PER_USER,
    MAX_MEMORY_CONTENT_CHARS,
)
from src.domain.user_memory.repository import UserMemoryRepository
from src.tools.idempotency import tool_idempotency_key


class MemorySuccess(BaseModel):
    success: Literal[True] = True
    action: Literal["add", "update", "remove"]
    memory_id: str
    content: str | None = None


class MemoryError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


async def memory(
    ctx: RunContext[RunDeps],
    action: Annotated[
        Literal["add", "update", "remove"],
        Field(
            description=(
                "Operation to perform on the user's persistent memory: "
                "'add' to save a new durable fact, 'update' to replace an "
                "existing fact by memory_id, or 'remove' to delete an outdated fact."
            )
        ),
    ],
    content: Annotated[
        str | None,
        Field(
            default=None,
            max_length=MAX_MEMORY_CONTENT_CHARS,
            description=(
                "Concise, self-contained fact about the user (required for "
                "'add' and 'update'; omit for 'remove')."
            ),
        ),
    ] = None,
    memory_id: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Identifier of an existing memory from the User memory section "
                "in your instructions (required for 'update' and 'remove')."
            ),
        ),
    ] = None,
) -> MemorySuccess | MemoryError:
    """Manage persistent facts remembered about the user across chats.

    Use this to remember durable user preferences, background, recurring
    projects, or explicit requests to remember/forget something. Keep each fact
    short and atomic. Update or remove stale facts instead of adding
    contradictory duplicates. Never store passwords, tokens, or transient
    one-off task details.
    """
    if ctx.deps.incognito:
        return MemoryError(
            error="memory_disabled_in_incognito",
            message="User memory is disabled in incognito chats.",
        )
    user_id = ctx.deps.resource_id
    if not user_id:
        return MemoryError(
            error="missing_user_id",
            message="Missing user id.",
        )

    if action == "add":
        cleaned = (content or "").strip()
        if not cleaned:
            return MemoryError(
                error="content_required",
                message="Provide non-empty content when adding a memory.",
            )
        if len(cleaned) > MAX_MEMORY_CONTENT_CHARS:
            return MemoryError(
                error="content_too_long",
                message=(
                    f"Memory content must be at most {MAX_MEMORY_CONTENT_CHARS} "
                    "characters."
                ),
            )
        if contains_secret_pattern(cleaned):
            return MemoryError(
                error="secret_content_rejected",
                message=(
                    "Cannot store passwords, API keys, tokens, or credentials "
                    "in user memory. Remove any secrets before saving."
                ),
            )
        row_id = tool_idempotency_key(
            "memory_add", ctx.deps.run_id, getattr(ctx, "tool_call_id", None)
        )
        added = await UserMemoryRepository.add_if_absent(
            user_id=user_id,
            content=cleaned,
            max_memories=MAX_MEMORIES_PER_USER,
            bot_id=ctx.deps.bot_id,
            source_chat_id=ctx.deps.thread_id or None,
            memory_id=row_id,
        )
        if added.limit_reached or added.memory is None:
            return MemoryError(
                error="memory_limit_reached",
                message=(
                    f"Memory limit ({MAX_MEMORIES_PER_USER}) reached. "
                    "Update or remove an existing memory before adding a new one."
                ),
            )
        return MemorySuccess(
            action="add",
            memory_id=added.memory.id,
            content=added.memory.content,
        )

    cleaned_id = (memory_id or "").strip()
    if not cleaned_id:
        return MemoryError(
            error="memory_id_required",
            message=f"Provide memory_id when action is '{action}'.",
        )

    if action == "update":
        cleaned = (content or "").strip()
        if not cleaned:
            return MemoryError(
                error="content_required",
                message="Provide non-empty content when updating a memory.",
            )
        if len(cleaned) > MAX_MEMORY_CONTENT_CHARS:
            return MemoryError(
                error="content_too_long",
                message=(
                    f"Memory content must be at most {MAX_MEMORY_CONTENT_CHARS} "
                    "characters."
                ),
            )
        if contains_secret_pattern(cleaned):
            return MemoryError(
                error="secret_content_rejected",
                message=(
                    "Cannot store passwords, API keys, tokens, or credentials "
                    "in user memory. Remove any secrets before saving."
                ),
            )
        updated = await UserMemoryRepository.update_owned(
            memory_id=cleaned_id,
            user_id=user_id,
            content=cleaned,
            bot_id=ctx.deps.bot_id,
        )
        if updated is None:
            return MemoryError(
                error="memory_not_found",
                message=f"No memory found with id '{cleaned_id}'.",
            )
        return MemorySuccess(
            action="update",
            memory_id=updated.id,
            content=updated.content,
        )

    deleted = await UserMemoryRepository.delete_owned(
        cleaned_id, user_id, bot_id=ctx.deps.bot_id
    )
    if not deleted:
        return MemoryError(
            error="memory_not_found",
            message=f"No memory found with id '{cleaned_id}'.",
        )
    return MemorySuccess(
        action="remove",
        memory_id=cleaned_id,
        content=None,
    )
