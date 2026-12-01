from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol
from uuid import uuid4

from src.domain.todo.models import TodoItemRecord


class _ExistingTodoRow(Protocol):
    id: str
    content: str


def assign_todo_ids(
    existing: Sequence[_ExistingTodoRow], items: Sequence[TodoItemRecord]
) -> list[str]:
    """Assign stable per-chat todo ids for a replacement write.

    Pass 1 honours explicit ids that already belong to the chat (skipping
    duplicates and ids from other chats). Pass 2 reuses unclaimed existing ids
    whose content matches, and allocates fresh UUIDs for everything else.
    """
    existing_by_id = {row.id for row in existing}
    ids_by_content: dict[str, list[str]] = defaultdict(list)
    for row in existing:
        ids_by_content[row.content].append(row.id)

    assigned: list[str | None] = [None] * len(items)
    claimed: set[str] = set()

    for idx, item in enumerate(items):
        if (
            item.id is not None
            and item.id in existing_by_id
            and item.id not in claimed
        ):
            assigned[idx] = item.id
            claimed.add(item.id)

    for idx, item in enumerate(items):
        if assigned[idx] is not None:
            continue
        candidates = ids_by_content.get(item.content, ())
        reused = next((cid for cid in candidates if cid not in claimed), None)
        if reused is not None:
            assigned[idx] = reused
            claimed.add(reused)
        else:
            assigned[idx] = str(uuid4())

    return [row_id for row_id in assigned if row_id is not None]
