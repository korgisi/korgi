"""Cursor-based pagination for delivered chat messages, respecting UI-message
turn boundaries so multi-row assistant turns are never split across pages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.db.models import Message

DEFAULT_CHAT_MESSAGES_LIMIT = 50
MAX_CHAT_MESSAGES_LIMIT = 200
MIN_BATCH_ROWS = 100
BATCH_ROW_MULTIPLIER = 4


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


def has_complete_groups(rows: Sequence[Message], limit: int) -> bool:
    """Whether chronological `rows` hold more than `limit` UI-message groups, so
    the newest `limit` are complete (the oldest group may be cut at the batch
    edge)."""
    return len(group_message_rows(rows)) >= limit + 1


def failed_user_run_ids(rows: Sequence[Message]) -> set[str]:
    """Run ids of failed runs whose user row is on the page but whose assistant
    rows are not."""
    assistant_run_ids = {
        row.run_id for row in rows if row.role == "assistant" and row.run_id is not None
    }
    return {
        row.run_id
        for row in rows
        if row.role == "user"
        and row.run is not None
        and row.run.status == "failed"
        and row.run_id is not None
        and row.run_id not in assistant_run_ids
    }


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
