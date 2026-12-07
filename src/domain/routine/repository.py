from __future__ import annotations

from datetime import UTC, datetime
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
from src.domain.routine.schedule import compute_next_run_at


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
                select(Bot.id)
                .where(Bot.id == bot_id, Bot.user_id == user_id)
                .with_for_update()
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
        recompute_schedule: bool = False,
    ) -> Routine | None:
        """Update owned routine fields under a row lock.

        When `recompute_schedule` is true, validates the resulting `(cron, timezone)`
        and recalculates `next_run_at` atomically inside the lock so concurrent
        edits (e.g. parallel tool calls) never persist a stale timestamp.
        """
        async with session_scope() as session:
            stmt = (
                select(Routine)
                .where(Routine.id == routine_id, Routine.user_id == user_id)
                .with_for_update()
            )
            if bot_id is not None:
                stmt = stmt.where(Routine.bot_id == bot_id)
            row = await session.scalar(stmt)
            if row is None:
                return None
            for key, value in fields.items():
                setattr(row, key, value)
            if recompute_schedule:
                computed = compute_next_run_at(row.cron, row.timezone)
                row.next_run_at = computed if row.enabled else None
            await session.flush()
            await session.refresh(row)
            return row

    @staticmethod
    async def resume_owned(
        routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> Routine | None:
        """Atomically re-enable a routine and compute its next run under a row lock."""
        return await RoutineRepository.update_owned(
            routine_id,
            user_id,
            bot_id=bot_id,
            fields={"enabled": True},
            recompute_schedule=True,
        )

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
        expected_run_at: datetime,
        ran_at: datetime,
        status: str,
        error: str | None,
    ) -> tuple[Routine | None, bool]:
        """Record the latest execution result and atomically advance `next_run_at`
        only if the routine is still enabled and its scheduled slot was not
        modified while the occurrence was executing.

        Returns `(updated_row, schedule_advanced)`.
        """
        async with session_scope() as session:
            row = await session.scalar(
                select(Routine).where(Routine.id == routine_id).with_for_update()
            )
            if row is None:
                return None, False
            row.last_run_at = ran_at
            row.last_run_status = status
            row.last_error = error
            advanced = False
            expected_epoch = int(expected_run_at.astimezone(UTC).timestamp())
            current_epoch = (
                int(row.next_run_at.astimezone(UTC).timestamp())
                if row.next_run_at is not None
                else None
            )
            if row.enabled and current_epoch == expected_epoch:
                row.next_run_at = compute_next_run_at(
                    row.cron, row.timezone, after=ran_at, enforce_min_interval=False
                )
                advanced = True
            await session.flush()
            await session.refresh(row)
            return row, advanced

    @staticmethod
    async def set_next_run_at(routine_id: str, *, next_run_at: datetime) -> bool:
        async with session_scope() as session:
            result = await session.execute(
                update(Routine)
                .where(Routine.id == routine_id, Routine.enabled.is_(True))
                .values(next_run_at=next_run_at)
            )
            return bool(result.rowcount)
