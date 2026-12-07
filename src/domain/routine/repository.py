from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select, update

from src.db.engine import session_scope
from src.db.models import Bot, Routine
from src.domain.routine.models import (
    DueRoutine,
    MAX_ROUTINES_PER_BOT,
    RoutineLimitError,
)


class RoutineRepository:
    """Persistence for recurring bot routines."""

    @staticmethod
    async def list_for_bot(user_id: str, bot_id: str) -> list[Routine]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(Routine)
                .where(Routine.user_id == user_id, Routine.bot_id == bot_id)
                .order_by(Routine.enabled.desc(), Routine.created_at.asc())
            )
            return list(rows)

    @staticmethod
    async def get_owned(
        routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> Routine | None:
        async with session_scope() as session:
            stmt = select(Routine).where(
                Routine.id == routine_id, Routine.user_id == user_id
            )
            if bot_id is not None:
                stmt = stmt.where(Routine.bot_id == bot_id)
            return await session.scalar(stmt)

    @staticmethod
    async def create(
        *,
        user_id: str,
        bot_id: str,
        chat_id: str,
        title: str,
        instruction: str,
        cron: str,
        timezone: str,
        enabled: bool,
        next_run_at: datetime | None,
        routine_id: str | None = None,
        max_routines: int = MAX_ROUTINES_PER_BOT,
    ) -> Routine:
        async with session_scope() as session:
            if routine_id is not None:
                existing = await session.scalar(
                    select(Routine).where(
                        Routine.id == routine_id,
                        Routine.user_id == user_id,
                        Routine.bot_id == bot_id,
                    )
                )
                if existing is not None:
                    return existing

            # Serialize per-bot routine creation so the per-bot limit holds under races.
            await session.execute(
                select(Bot.id).where(Bot.id == bot_id, Bot.user_id == user_id).with_for_update()
            )
            count = await session.scalar(
                select(func.count(Routine.id)).where(
                    Routine.user_id == user_id, Routine.bot_id == bot_id
                )
            )
            if (count or 0) >= max_routines:
                raise RoutineLimitError(
                    f"Maximum of {max_routines} routines per bot reached."
                )

            row = Routine(
                id=routine_id or str(uuid4()),
                user_id=user_id,
                bot_id=bot_id,
                chat_id=chat_id,
                title=title,
                instruction=instruction,
                cron=cron,
                timezone=timezone,
                enabled=enabled,
                next_run_at=next_run_at if enabled else None,
            )
            session.add(row)
            await session.flush()
            await session.refresh(row)
            return row

    @staticmethod
    async def update_owned(
        routine_id: str,
        user_id: str,
        *,
        bot_id: str | None = None,
        fields: dict[str, Any],
    ) -> Routine | None:
        async with session_scope() as session:
            stmt = select(Routine).where(
                Routine.id == routine_id, Routine.user_id == user_id
            )
            if bot_id is not None:
                stmt = stmt.where(Routine.bot_id == bot_id)
            row = await session.scalar(stmt)
            if row is None:
                return None
            for key, value in fields.items():
                setattr(row, key, value)
            await session.flush()
            await session.refresh(row)
            return row

    @staticmethod
    async def delete_owned(
        routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        async with session_scope() as session:
            stmt = delete(Routine).where(
                Routine.id == routine_id, Routine.user_id == user_id
            )
            if bot_id is not None:
                stmt = stmt.where(Routine.bot_id == bot_id)
            result = await session.execute(stmt)
            return bool(result.rowcount)

    @staticmethod
    async def list_enabled() -> list[DueRoutine]:
        async with session_scope() as session:
            rows = await session.scalars(
                select(Routine)
                .where(Routine.enabled.is_(True))
                .order_by(Routine.next_run_at.asc())
            )
            return [
                DueRoutine(
                    id=row.id,
                    user_id=row.user_id,
                    bot_id=row.bot_id,
                    chat_id=row.chat_id,
                    title=row.title,
                    instruction=row.instruction,
                    cron=row.cron,
                    timezone=row.timezone,
                    next_run_at=row.next_run_at,
                )
                for row in rows
            ]

    @staticmethod
    async def get_runnable(routine_id: str) -> DueRoutine | None:
        async with session_scope() as session:
            row = await session.scalar(
                select(Routine).where(
                    Routine.id == routine_id, Routine.enabled.is_(True)
                )
            )
            if row is None:
                return None
            return DueRoutine(
                id=row.id,
                user_id=row.user_id,
                bot_id=row.bot_id,
                chat_id=row.chat_id,
                title=row.title,
                instruction=row.instruction,
                cron=row.cron,
                timezone=row.timezone,
                next_run_at=row.next_run_at,
            )

    @staticmethod
    async def record_run_outcome(
        routine_id: str,
        *,
        ran_at: datetime,
        status: str,
        error: str | None,
        next_run_at: datetime | None,
    ) -> Routine | None:
        """Record the latest execution result and advance `next_run_at` when still enabled."""
        async with session_scope() as session:
            row = await session.get(Routine, routine_id)
            if row is None:
                return None
            row.last_run_at = ran_at
            row.last_run_status = status
            row.last_error = error
            row.next_run_at = next_run_at if row.enabled else None
            await session.flush()
            await session.refresh(row)
            return row

    @staticmethod
    async def set_next_run_at(routine_id: str, *, next_run_at: datetime) -> bool:
        async with session_scope() as session:
            result = await session.execute(
                update(Routine)
                .where(Routine.id == routine_id, Routine.enabled.is_(True))
                .values(next_run_at=next_run_at)
            )
            return bool(result.rowcount)
