"""Per-chat todo list tools (`todo_write` / `todo_read`) for multi-step work.

The agent keeps a visible plan for longer, multi-step tasks by replacing the
chat's todo list with `todo_write` and inspecting it with `todo_read`. Every
`todo_write` persists the latest list to Postgres (`todo` table) and streams a
`data-todo` part onto the run's SSE queue so the client updates live and
reopening the chat shows the latest state.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints
from pydantic_ai import RunContext

from src.deps import RunDeps
from src.domain.todo import (
    TODO_STATUS_IN_PROGRESS,
    TODO_STATUS_PENDING,
    TodoItemRecord,
    TodoRepository,
)
from src.tools.json_args import json_list_arg
from src.workflow.events import emit_todo_list

logger = logging.getLogger(__name__)

TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]
TodoPriority = Literal["high", "medium", "low"]

MAX_TODO_ITEMS = 50
MAX_TODO_CONTENT_LENGTH = 500
_OPEN_STATUSES = frozenset({TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS})


class TodoItemInput(BaseModel):
    """One task in a `todo_write` call."""

    content: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=MAX_TODO_CONTENT_LENGTH,
        ),
    ] = Field(description="Brief, actionable description of the task.")
    status: TodoStatus = Field(
        default="pending",
        description=(
            "Current status of the task: `pending`, `in_progress`, "
            "`completed`, or `cancelled`."
        ),
    )
    priority: TodoPriority = Field(
        default="medium",
        description="Priority level: `high`, `medium`, or `low`.",
    )
    id: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
        ]
        | None
    ) = Field(
        default=None,
        description=(
            "Optional item id returned by an earlier `todo_write` or "
            "`todo_read` call to preserve item identity across updates."
        ),
    )


class TodoItemResult(BaseModel):
    """One stored todo item returned to the model."""

    id: str
    content: str
    status: TodoStatus
    priority: TodoPriority
    position: int


class TodoListSuccess(BaseModel):
    """Authoritative todo list state for the current chat."""

    success: Literal[True] = True
    todos: list[TodoItemResult]
    remaining: int
    total: int


class TodoError(BaseModel):
    """Structured error returned when reading or saving todos fails."""

    success: Literal[False] = False
    error: str
    message: str


def _to_result(rows: Sequence[Any]) -> TodoListSuccess:
    items = [
        TodoItemResult(
            id=row.id,
            content=row.content,
            status=row.status,
            priority=row.priority,
            position=row.position,
        )
        for row in rows
    ]
    remaining = sum(1 for item in items if item.status in _OPEN_STATUSES)
    return TodoListSuccess(todos=items, remaining=remaining, total=len(items))


async def todo_write(
    ctx: RunContext[RunDeps],
    todos: Annotated[
        list[TodoItemInput],
        json_list_arg("todos", "items"),
        Field(
            max_length=MAX_TODO_ITEMS,
            description=(
                "The complete updated todo list for this chat, in display order. "
                "Replaces the previous list; pass an empty list to clear it."
            ),
        ),
    ],
) -> TodoListSuccess | TodoError:
    """Create or update the chat's visible todo list for multi-step work.

    Use this tool for complex tasks that take multiple steps so the user can
    follow progress live. Keep at most one item `in_progress` when working
    sequentially, mark items `completed` (or `cancelled`) as soon as they
    finish, and pass the full updated list on each call. Do not use this for
    trivial single-step questions.
    """
    if ctx.deps.incognito:
        return TodoError(
            error="incognito_not_supported",
            message="Todo lists are disabled in incognito chats.",
        )

    chat_id = (ctx.deps.thread_id or "").strip()
    if not chat_id:
        return TodoError(error="missing_chat_id", message="Missing chat id.")

    records = [
        TodoItemRecord(
            content=item.content,
            status=item.status,
            priority=item.priority,
            id=item.id,
        )
        for item in todos
    ]
    try:
        rows = await TodoRepository.replace_for_chat(
            chat_id, records, run_id=ctx.deps.run_id
        )
    except Exception:
        logger.exception("[todo_write] failed to store todos chat_id=%s", chat_id)
        return TodoError(
            error="todo_save_failed",
            message="Failed to save the todo list.",
        )

    result = _to_result(rows)
    if ctx.deps.event_queue is not None:
        await emit_todo_list(
            ctx.deps.event_queue,
            chat_id=chat_id,
            run_id=ctx.deps.run_id,
            todos=[item.model_dump() for item in result.todos],
        )
    return result


async def todo_read(ctx: RunContext[RunDeps]) -> TodoListSuccess | TodoError:
    """Read the current chat's stored todo list.

    Use this to check remaining items and their ids before updating the list
    (for example when resuming multi-step work on a later turn).
    """
    if ctx.deps.incognito:
        return TodoError(
            error="incognito_not_supported",
            message="Todo lists are disabled in incognito chats.",
        )

    chat_id = (ctx.deps.thread_id or "").strip()
    if not chat_id:
        return TodoError(error="missing_chat_id", message="Missing chat id.")

    try:
        rows = await TodoRepository.list_for_chat(chat_id)
    except Exception:
        logger.exception("[todo_read] failed to read todos chat_id=%s", chat_id)
        return TodoError(
            error="todo_read_failed",
            message="Failed to read the todo list.",
        )

    return _to_result(rows)
