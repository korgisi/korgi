"""Cursor-based pagination for delivered chat messages, respecting UI-message
turn boundaries so multi-row assistant turns are never split across pages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from src.db.models import ChatRun, Message
from src.domain.message.models import QUEUE_STATUS_DELIVERED

DEFAULT_CHAT_MESSAGES_LIMIT = 50
MAX_CHAT_MESSAGES_LIMIT = 200
_MIN_BATCH_ROWS = 100
_BATCH_ROW_MULTIPLIER = 4

_CHAT_ORDER = (Message.created_at, Message.seq, Message.id)
_DELIVERED_FILTER = Message.queue_status.is_(None) | (
    Message.queue_status == QUEUE_STATUS_DELIVERED
)


@dataclass(frozen=True)
class MessagePage:
    """One chronological page of delivered `Message` rows aligned to UI-message
    boundaries."""

    rows: list[Message]
    has_more: bool
    next_cursor: str | None
    extra_assistant_run_ids: frozenset[str] = frozenset()


def starts_ui_message(row: Any, previous: Any | None) -> bool:
    """Whether `row` opens a new UI message: the role changes, the run changes,
    or `seq` restarts (a new run whose rows carry no `run_id`, e.g. a fork).
    The rows of one agent turn — model responses and tool returns — always
    stay in the same UI message."""
    if previous is None:
        return True
    return (
        row.role != previous.role
        or row.run_id != previous.run_id
        or row.seq <= previous.seq
    )


def group_message_rows(rows: Sequence[Message]) -> list[list[Message]]:
    """Fold chronological `Message` rows into UI-message groups."""
    groups: list[list[Message]] = []
    for index, row in enumerate(rows):
        if starts_ui_message(row, rows[index - 1] if index else None):
            groups.append([row])
        else:
            groups[-1].append(row)
    return groups


def slice_newest_ui_groups(
    rows: Sequence[Message],
    *,
    limit: int,
    reached_start: bool,
) -> tuple[list[Message], bool, str | None]:
    """Keep the newest `limit` UI-message groups from chronological `rows`.

    Returns `(flat_rows, has_more, next_cursor)` where `next_cursor` is the id
    of the oldest returned row when `has_more` is True.
    """
    groups = group_message_rows(rows)
    if not groups:
        return [], False, None
    if len(groups) > limit:
        selected = groups[-limit:]
        has_more = True
    else:
        selected = groups
        has_more = not reached_start
    flat_rows = [row for group in selected for row in group]
    next_cursor = selected[0][0].id if has_more and selected else None
    return flat_rows, has_more, next_cursor


async def fetch_delivered_message_page(
    session: AsyncSession,
    chat_id: str,
    *,
    limit: int = DEFAULT_CHAT_MESSAGES_LIMIT,
    before_message_id: str | None = None,
) -> MessagePage | None:
    """Fetch the newest `limit` delivered UI messages for `chat_id` (optionally
    strictly older than `before_message_id`) using reverse index-range batches.

    Returns `None` only when `before_message_id` is supplied and does not match
    a delivered message row in `chat_id`.
    """
    upper_bound: tuple[Any, Any, Any] | None = None
    if before_message_id is not None:
        cursor_row = await session.scalar(
            select(Message).where(
                Message.chat_id == chat_id,
                Message.id == before_message_id,
                _DELIVERED_FILTER,
            )
        )
        if cursor_row is None:
            return None
        upper_bound = (cursor_row.created_at, cursor_row.seq, cursor_row.id)

    batch_size = max(limit * _BATCH_ROW_MULTIPLIER, _MIN_BATCH_ROWS)
    collected_desc: list[Message] = []
    reached_start = False

    while True:
        filters: list[Any] = [Message.chat_id == chat_id, _DELIVERED_FILTER]
        if upper_bound is not None:
            filters.append(tuple_(*_CHAT_ORDER) < tuple_(*upper_bound))
        batch = list(
            await session.scalars(
                select(Message)
                .options(joinedload(Message.run).joinedload(ChatRun.bot))
                .where(*filters)
                .order_by(
                    Message.created_at.desc(),
                    Message.seq.desc(),
                    Message.id.desc(),
                )
                .limit(batch_size)
            )
        )
        if not batch:
            reached_start = True
            break
        collected_desc.extend(batch)
        if len(batch) < batch_size:
            reached_start = True
            break

        # `groups[0]` may be partial at the batch cutoff; having `limit + 1`
        # groups guarantees `groups[-limit:]` are all complete and older rows
        # exist before them.
        chronological = list(reversed(collected_desc))
        if len(group_message_rows(chronological)) >= limit + 1:
            break

        oldest = batch[-1]
        upper_bound = (oldest.created_at, oldest.seq, oldest.id)

    chronological = list(reversed(collected_desc))
    rows, has_more, next_cursor = slice_newest_ui_groups(
        chronological, limit=limit, reached_start=reached_start
    )

    page_assistant_run_ids = {
        row.run_id for row in rows if row.role == "assistant" and row.run_id is not None
    }
    failed_user_run_ids = {
        row.run_id
        for row in rows
        if row.role == "user"
        and row.run is not None
        and row.run.status == "failed"
        and row.run_id is not None
        and row.run_id not in page_assistant_run_ids
    }
    extra_assistant_run_ids: frozenset[str] = frozenset()
    if failed_user_run_ids:
        existing = await session.scalars(
            select(Message.run_id)
            .where(
                Message.chat_id == chat_id,
                Message.role == "assistant",
                Message.run_id.in_(failed_user_run_ids),
                _DELIVERED_FILTER,
            )
            .distinct()
        )
        extra_assistant_run_ids = frozenset(
            run_id for run_id in existing if run_id is not None
        )

    return MessagePage(
        rows=rows,
        has_more=has_more,
        next_cursor=next_cursor,
        extra_assistant_run_ids=extra_assistant_run_ids,
    )
