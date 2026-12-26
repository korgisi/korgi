"""Lifecycle settlement for per-chat todo lists when a run terminates.

Routine / scheduled runs are self-contained background turns, so any todo list
they write must be cleared once the run reaches a terminal state (`completed`,
`failed`, or `aborted`) instead of bleeding into subsequent user turns.

Regular non-goal user turns keep their checklist for optional follow-up
(`todo_read`), but any item still marked `in_progress` when the run terminates
is transitioned back to `pending` so no task appears actively running after a
failure, abort, or completion.

Goal Mode runs manage their checklist across segments via `goal_run.py`, so
this helper leaves goal runs untouched.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    TRIGGER_SCHEDULED,
)
from src.domain.todo.repository import TodoRepository
from src.workflow.events import emit_todo_list

logger = logging.getLogger(__name__)

_TERMINAL_RUN_STATUSES = frozenset({RUN_COMPLETED, RUN_FAILED, RUN_ABORTED})


def _run_wrote_todos(tool_calls: Iterable[Mapping[str, Any]]) -> bool:
    for call in tool_calls:
        if call.get("toolName") != "todo_write":
            continue
        output = call.get("output")
        if isinstance(output, Mapping) and output.get("success") is False:
            continue
        return True
    return False


def _serialize_todo_rows(rows: Iterable[Any]) -> list[dict[str, object]]:
    return [
        {
            "id": row.id,
            "content": row.content,
            "status": row.status,
            "priority": row.priority,
            "position": row.position,
        }
        for row in rows
    ]


async def settle_run_todos(
    *,
    chat_id: str,
    run_id: str,
    run_status: str,
    trigger: str,
    tool_calls: Iterable[Mapping[str, Any]],
    goal_active: bool,
    incognito: bool,
    event_queue: Any = None,
) -> bool:
    """Clear routine todos or demote stuck `in_progress` todos on terminal runs.

    Returns `True` when no settlement is needed or the database mutation
    committed, and `False` when the database mutation failed.
    """
    if incognito or goal_active or run_status not in _TERMINAL_RUN_STATUSES:
        return True
    if not chat_id or not _run_wrote_todos(tool_calls):
        return True

    emitted_todos: list[dict[str, object]] | None = None
    try:
        if trigger == TRIGGER_SCHEDULED:
            if await TodoRepository.clear_for_chat(chat_id, run_id=run_id):
                emitted_todos = []
        else:
            updated_rows = await TodoRepository.reset_in_progress_for_chat(
                chat_id, run_id=run_id
            )
            if updated_rows is not None:
                emitted_todos = _serialize_todo_rows(updated_rows)
    except Exception:
        logger.warning(
            "Failed to settle todos for chat_id=%s run_id=%s status=%s",
            chat_id,
            run_id,
            run_status,
            exc_info=True,
        )
        return False

    if emitted_todos is not None and event_queue is not None:
        try:
            await emit_todo_list(
                event_queue,
                chat_id=chat_id,
                run_id=run_id,
                todos=emitted_todos,
            )
        except Exception:
            logger.warning(
                "Failed to emit settled todos for chat_id=%s run_id=%s",
                chat_id,
                run_id,
                exc_info=True,
            )
    return True
