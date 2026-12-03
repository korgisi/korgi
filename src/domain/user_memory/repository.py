from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import delete, func, select, update

from src.db.engine import session_scope
from src.db.models import UserMemory
from src.domain.user_memory.models import AddMemoryResult


class UserMemoryRepository:
    """Reads and writes over the `user_memory` table, scoped by `(user_id, bot_id)`.

    `bot_id = None` holds regular-chat memories; a non-null `bot_id` holds that
    bot's isolated memories (`WHERE bot_id IS NOT DISTINCT FROM :bot_id`).
    """

    @staticmethod
    async def list_for_user(
        user_id: str,
        *,
        bot_id: str | None = None,
        newest_first: bool = False,
    ) -> list[UserMemory]:
        """All stored memories for `(user_id, bot_id)`.

        Oldest first by default so prompt instructions keep a stable prefix
        across runs; pass `newest_first=True` for user-facing list views.
        """
        order = (
            (UserMemory.created_at.desc(), UserMemory.id.desc())
            if newest_first
            else (UserMemory.created_at.asc(), UserMemory.id.asc())
        )
        async with session_scope() as session:
            rows = await session.scalars(
                select(UserMemory)
                .where(
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                )
                .order_by(*order)
            )
            return list(rows)

    @staticmethod
    async def get_owned(
        memory_id: str, user_id: str, *, bot_id: str | None = None
    ) -> UserMemory | None:
        async with session_scope() as session:
            return await session.scalar(
                select(UserMemory).where(
                    UserMemory.id == memory_id,
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                )
            )

    @staticmethod
    async def add_if_absent(
        *,
        user_id: str,
        content: str,
        max_memories: int,
        bot_id: str | None = None,
        source_chat_id: str | None = None,
        memory_id: str | None = None,
    ) -> AddMemoryResult:
        """Atomically deduplicate by normalized content (and optional
        `memory_id`), enforce `max_memories`, and insert in one transaction.

        Uses a per-(user, bot) transaction-scoped Postgres advisory lock so
        concurrent adds (including parallel tool calls) cannot create duplicate
        rows or exceed `max_memories`.
        """
        cleaned = content.strip()
        needle = cleaned.lower()
        row_id = memory_id or str(uuid4())
        now = datetime.now(UTC).replace(tzinfo=None)
        lock_key = f"user_memory:{user_id}:{bot_id or 'regular'}"
        async with session_scope() as session:
            await session.execute(
                select(func.pg_advisory_xact_lock(func.hashtext(lock_key)))
            )
            existing = await session.scalar(
                select(UserMemory)
                .where(
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                    func.lower(func.btrim(UserMemory.content)) == needle,
                )
                .limit(1)
            )
            if existing is not None:
                return AddMemoryResult(memory=existing, created=False)

            if memory_id is not None:
                by_id = await session.scalar(
                    select(UserMemory).where(
                        UserMemory.id == memory_id,
                        UserMemory.user_id == user_id,
                        UserMemory.bot_id.is_not_distinct_from(bot_id),
                    )
                )
                if by_id is not None:
                    return AddMemoryResult(memory=by_id, created=False)

            count = int(
                await session.scalar(
                    select(func.count())
                    .select_from(UserMemory)
                    .where(
                        UserMemory.user_id == user_id,
                        UserMemory.bot_id.is_not_distinct_from(bot_id),
                    )
                )
                or 0
            )
            if count >= max_memories:
                return AddMemoryResult(memory=None, limit_reached=True)

            row = UserMemory(
                id=row_id,
                user_id=user_id,
                bot_id=bot_id,
                content=cleaned,
                source_chat_id=source_chat_id,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            await session.flush()
            return AddMemoryResult(memory=row, created=True)

    @staticmethod
    async def update_owned(
        *,
        memory_id: str,
        user_id: str,
        content: str,
        bot_id: str | None = None,
    ) -> UserMemory | None:
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            return await session.scalar(
                update(UserMemory)
                .where(
                    UserMemory.id == memory_id,
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                )
                .values(content=content, updated_at=now)
                .returning(UserMemory)
            )

    @staticmethod
    async def delete_owned(
        memory_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        async with session_scope() as session:
            deleted = await session.scalar(
                delete(UserMemory)
                .where(
                    UserMemory.id == memory_id,
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                )
                .returning(UserMemory.id)
            )
            return deleted is not None

    @staticmethod
    async def delete_all_for_user(
        user_id: str, *, bot_id: str | None = None
    ) -> int:
        async with session_scope() as session:
            result = await session.execute(
                delete(UserMemory).where(
                    UserMemory.user_id == user_id,
                    UserMemory.bot_id.is_not_distinct_from(bot_id),
                )
            )
            return result.rowcount or 0
