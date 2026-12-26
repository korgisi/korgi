from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import delete, select, update

from src.db.engine import session_scope
from src.db.models import Chat, Todo
from src.domain.todo.models import (
    TODO_STATUS_IN_PROGRESS,
    TODO_STATUS_PENDING,
    TodoItemRecord,
)
from src.domain.todo.utils import assign_todo_ids


class TodoRepository:
    """Reads and replaces a chat's todo list (`todo`)."""

    @staticmethod
    async def list_for_chat(chat_id: str) -> list[Todo]:
        """All todo items for `chat_id`, ordered by `position`."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Todo)
                .where(Todo.chat_id == chat_id)
                .order_by(Todo.position, Todo.created_at, Todo.id)
            )
            return list(rows)

    @staticmethod
    async def list_for_user_chat(chat_id: str, user_id: str) -> list[Todo]:
        """Todo items for `chat_id` scoped to `user_id`, ordered by `position`."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Todo)
                .join(Chat, Chat.id == Todo.chat_id)
                .where(Todo.chat_id == chat_id, Chat.user_id == user_id)
                .order_by(Todo.position, Todo.created_at, Todo.id)
            )
            return list(rows)

    @staticmethod
    async def replace_for_chat(
        chat_id: str,
        items: Sequence[TodoItemRecord],
        *,
        run_id: str | None = None,
    ) -> list[Todo]:
        """Atomically replace `chat_id`'s todo list with `items` in order.

        Reuses existing row ids belonging to `chat_id` (first by explicit id,
        then by matching content) so status transitions keep stable ids and
        `created_at` timestamps without ever letting caller-supplied ids
        collide across chats.
        """
        async with session_scope() as session:
            chat_exists = await session.scalar(
                select(Chat.id).where(Chat.id == chat_id).with_for_update()
            )
            if chat_exists is None:
                raise LookupError(f"Chat '{chat_id}' not found")

            existing = list(
                await session.scalars(
                    select(Todo)
                    .where(Todo.chat_id == chat_id)
                    .order_by(Todo.position, Todo.created_at, Todo.id)
                )
            )
            existing_by_id = {row.id: row for row in existing}
            assigned_ids = assign_todo_ids(existing, items)
            kept_ids = {row_id for row_id in assigned_ids if row_id in existing_by_id}

            removed_ids = [row.id for row in existing if row.id not in kept_ids]
            if removed_ids:
                await session.execute(
                    delete(Todo).where(
                        Todo.chat_id == chat_id, Todo.id.in_(removed_ids)
                    )
                )

            result_rows: list[Todo] = []
            for position, (row_id, item) in enumerate(
                zip(assigned_ids, items, strict=True)
            ):
                row = existing_by_id.get(row_id)
                if row is not None:
                    row.content = item.content
                    row.status = item.status
                    row.priority = item.priority
                    row.position = position
                    row.run_id = run_id
                else:
                    row = Todo(
                        id=row_id,
                        chat_id=chat_id,
                        run_id=run_id,
                        content=item.content,
                        status=item.status,
                        priority=item.priority,
                        position=position,
                    )
                    session.add(row)
                result_rows.append(row)

            await session.flush()
            for row in result_rows:
                await session.refresh(row)
            return result_rows

    @staticmethod
    async def clear_for_chat(
        chat_id: str, *, run_id: str | None = None
    ) -> bool:
        """Delete todo rows for `chat_id` (scoped to `run_id` when given).

        Returns True if any rows were removed.
        """
        async with session_scope() as session:
            stmt = delete(Todo).where(Todo.chat_id == chat_id)
            if run_id is not None:
                stmt = stmt.where(Todo.run_id == run_id)
            result = await session.execute(stmt)
            return bool(result.rowcount)

    @staticmethod
    async def reset_in_progress_for_chat(
        chat_id: str, *, run_id: str | None = None
    ) -> list[Todo] | None:
        """Demote `in_progress` todo items for `chat_id` back to `pending`.

        When `run_id` is given, only items owned by that run are demoted.
        Returns the full ordered todo list when at least one row changed, or
        `None` when no item was `in_progress`.
        """
        async with session_scope() as session:
            stmt = update(Todo).where(
                Todo.chat_id == chat_id,
                Todo.status == TODO_STATUS_IN_PROGRESS,
            )
            if run_id is not None:
                stmt = stmt.where(Todo.run_id == run_id)
            result = await session.execute(stmt.values(status=TODO_STATUS_PENDING))
            if not result.rowcount:
                return None
            rows = await session.scalars(
                select(Todo)
                .where(Todo.chat_id == chat_id)
                .order_by(Todo.position, Todo.created_at, Todo.id)
            )
            return list(rows)
