from __future__ import annotations

from dataclasses import dataclass

TODO_STATUS_PENDING = "pending"
TODO_STATUS_IN_PROGRESS = "in_progress"
TODO_STATUS_COMPLETED = "completed"
TODO_STATUS_CANCELLED = "cancelled"

TODO_PRIORITY_HIGH = "high"
TODO_PRIORITY_MEDIUM = "medium"
TODO_PRIORITY_LOW = "low"


@dataclass(frozen=True)
class TodoItemRecord:
    """One item written to a chat's todo list."""

    content: str
    status: str = TODO_STATUS_PENDING
    priority: str = TODO_PRIORITY_MEDIUM
    id: str | None = None
