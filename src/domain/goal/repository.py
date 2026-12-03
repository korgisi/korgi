from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import case, delete, select, update
from sqlalchemy.exc import IntegrityError

from src.db.engine import session_scope
from src.db.models import Goal
from src.domain.goal.models import (
    GOAL_ACTIVE,
    GOAL_ACTIVE_STATUSES,
    GOAL_CANCELLED,
    GOAL_COMPLETED,
    GOAL_FAILED,
    GOAL_NON_TERMINAL_STATUSES,
    GOAL_PAUSED,
    GOAL_WAITING_INPUT,
    GoalCaps,
    GoalChatBusyError,
    GoalSegmentStats,
)


class GoalRepository:
    """Lifecycle and cumulative counter persistence for `goal` rows."""

    @staticmethod
    async def create(
        *,
        goal_id: str,
        user_id: str,
        chat_id: str,
        bot_id: str | None,
        objective: str,
        caps: GoalCaps,
    ) -> Goal:
        """Insert a new active goal; raises `GoalChatBusyError` if the chat
        already has an `active` or `waiting_input` goal."""
        now = datetime.now(UTC).replace(tzinfo=None)
        row = Goal(
            id=goal_id,
            user_id=user_id,
            bot_id=bot_id,
            chat_id=chat_id,
            objective=objective,
            status=GOAL_ACTIVE,
            max_cost_usd=caps.max_cost_usd,
            max_steps=caps.max_steps,
            max_duration_seconds=caps.max_duration_seconds,
            started_at=now,
        )
        try:
            async with session_scope() as session:
                session.add(row)
                await session.flush()
                await session.refresh(row)
                return row
        except IntegrityError as exc:
            raise GoalChatBusyError(
                f"Chat {chat_id} already has an active goal"
            ) from exc

    @staticmethod
    async def get(goal_id: str) -> Goal | None:
        async with session_scope() as session:
            return await session.get(Goal, goal_id)

    @staticmethod
    async def get_for_user(goal_id: str, user_id: str) -> Goal | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Goal).where(Goal.id == goal_id, Goal.user_id == user_id)
            )

    @staticmethod
    async def get_active_for_chat(
        chat_id: str, user_id: str | None = None
    ) -> Goal | None:
        """Return the chat's `active`/`waiting_input` goal, or its newest
        `paused` goal if none is running/waiting."""
        filters = [
            Goal.chat_id == chat_id,
            Goal.status.in_(GOAL_NON_TERMINAL_STATUSES),
        ]
        if user_id is not None:
            filters.append(Goal.user_id == user_id)
        priority = case((Goal.status.in_(GOAL_ACTIVE_STATUSES), 0), else_=1)
        async with session_scope() as session:
            return await session.scalar(
                select(Goal)
                .where(*filters)
                .order_by(priority, Goal.updated_at.desc(), Goal.id.desc())
                .limit(1)
            )

    @staticmethod
    async def list_for_user(
        user_id: str,
        *,
        status: str | None = None,
        bot_id: str | None = None,
        chat_id: str | None = None,
    ) -> list[Goal]:
        """List goals owned by `user_id`, newest updated first."""
        filters = [Goal.user_id == user_id]
        if status is not None:
            filters.append(Goal.status == status)
        if bot_id == "none":
            filters.append(Goal.bot_id.is_(None))
        elif bot_id is not None:
            filters.append(Goal.bot_id == bot_id)
        if chat_id is not None:
            filters.append(Goal.chat_id == chat_id)
        async with session_scope() as session:
            rows = await session.scalars(
                select(Goal)
                .where(*filters)
                .order_by(Goal.updated_at.desc(), Goal.created_at.desc(), Goal.id.desc())
            )
            return list(rows)

    @staticmethod
    async def list_active_for_recovery() -> list[Goal]:
        """Return all `active` goals so startup recovery can re-queue segments."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Goal)
                .where(Goal.status == GOAL_ACTIVE)
                .order_by(Goal.updated_at, Goal.id)
            )
            return list(rows)

    @staticmethod
    async def settle_segment(
        goal_id: str,
        *,
        run_id: str,
        stats: GoalSegmentStats,
        decide_transition: Callable[
            [Goal], tuple[str | None, str | None, str | None, str | None]
        ]
        | None = None,
        count_run: bool = True,
    ) -> tuple[Goal | None, bool]:
        """Atomically roll up segment counters for `run_id` onto `goal_id`
        (idempotent on `last_settled_run_id`) and apply any status transition
        chosen by `decide_transition(row)` against the post-rollup counters.

        Returns `(goal, settled_now)`.
        """
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            row = await session.scalar(
                select(Goal).where(Goal.id == goal_id).with_for_update()
            )
            if row is None:
                return None, False
            if row.last_settled_run_id == run_id:
                return row, False

            if count_run:
                row.cost_usd = (row.cost_usd or Decimal(0)) + stats.cost_usd
                row.total_steps = (row.total_steps or 0) + max(0, stats.steps)
                row.total_tokens = (row.total_tokens or 0) + max(0, stats.tokens)
                row.elapsed_seconds = (row.elapsed_seconds or 0) + max(
                    0, stats.elapsed_seconds
                )
                row.runs_count = (row.runs_count or 0) + 1
                row.stagnant_runs = (
                    0 if stats.made_progress else (row.stagnant_runs or 0) + 1
                )
                row.last_settled_run_id = run_id

            if decide_transition is not None and row.status in GOAL_NON_TERMINAL_STATUSES:
                new_status, pause_reason, summary, last_error = decide_transition(row)
                if new_status is not None:
                    row.status = new_status
                    if new_status == GOAL_PAUSED:
                        row.pause_reason = pause_reason
                        row.last_error = last_error[:1000] if last_error else None
                    elif new_status == GOAL_COMPLETED:
                        row.pause_reason = None
                        row.last_error = None
                        row.summary = summary
                        row.completed_at = now
                    elif new_status in (GOAL_CANCELLED, GOAL_FAILED):
                        row.pause_reason = None
                        row.last_error = last_error[:1000] if last_error else None
                        row.completed_at = now
                    elif new_status in (GOAL_ACTIVE, GOAL_WAITING_INPUT):
                        row.pause_reason = None

            await session.flush()
            await session.refresh(row)
            return row, True

    @staticmethod
    async def mark_waiting_input(goal_id: str) -> Goal | None:
        async with session_scope() as session:
            return await session.scalar(
                update(Goal)
                .where(Goal.id == goal_id, Goal.status == GOAL_ACTIVE)
                .values(status=GOAL_WAITING_INPUT, pause_reason=None)
                .returning(Goal)
            )

    @staticmethod
    async def mark_active_from_waiting(goal_id: str) -> Goal | None:
        async with session_scope() as session:
            return await session.scalar(
                update(Goal)
                .where(Goal.id == goal_id, Goal.status == GOAL_WAITING_INPUT)
                .values(status=GOAL_ACTIVE, pause_reason=None)
                .returning(Goal)
            )

    @staticmethod
    async def mark_paused(
        goal_id: str,
        *,
        reason: str,
        user_id: str | None = None,
        last_error: str | None = None,
    ) -> Goal | None:
        filters = [
            Goal.id == goal_id,
            Goal.status.in_(GOAL_ACTIVE_STATUSES),
        ]
        if user_id is not None:
            filters.append(Goal.user_id == user_id)
        async with session_scope() as session:
            return await session.scalar(
                update(Goal)
                .where(*filters)
                .values(
                    status=GOAL_PAUSED,
                    pause_reason=reason,
                    last_error=last_error[:1000] if last_error else None,
                )
                .returning(Goal)
            )

    @staticmethod
    async def mark_cancelled(
        goal_id: str, *, user_id: str | None = None
    ) -> Goal | None:
        now = datetime.now(UTC).replace(tzinfo=None)
        filters = [
            Goal.id == goal_id,
            Goal.status.in_(GOAL_NON_TERMINAL_STATUSES),
        ]
        if user_id is not None:
            filters.append(Goal.user_id == user_id)
        async with session_scope() as session:
            return await session.scalar(
                update(Goal)
                .where(*filters)
                .values(
                    status=GOAL_CANCELLED,
                    pause_reason=None,
                    completed_at=now,
                )
                .returning(Goal)
            )

    @staticmethod
    async def resume_paused(
        goal_id: str,
        user_id: str,
        *,
        add_cost_usd: Decimal = Decimal(0),
        add_steps: int = 0,
        add_duration_seconds: int = 0,
    ) -> tuple[Goal, dict[str, object]] | None:
        """Transition a `paused` goal back to `active`, optionally extending
        its snapshot caps and resetting stagnation counters.

        Returns `(updated_goal, rollback_snapshot)` captured atomically under
        the row lock, including `expected_updated_at` so `restore_paused` can
        never overwrite a later lifecycle transition.
        """
        try:
            async with session_scope() as session:
                row = await session.scalar(
                    select(Goal)
                    .where(
                        Goal.id == goal_id,
                        Goal.user_id == user_id,
                        Goal.status == GOAL_PAUSED,
                    )
                    .with_for_update()
                )
                if row is None:
                    return None
                now = datetime.now(UTC).replace(tzinfo=None)
                prev_updated = row.updated_at
                next_updated = (
                    max(now, prev_updated + timedelta(microseconds=1))
                    if prev_updated is not None
                    else now
                )
                snapshot: dict[str, object] = {
                    "pause_reason": row.pause_reason,
                    "last_error": row.last_error,
                    "max_cost_usd": row.max_cost_usd,
                    "max_steps": row.max_steps,
                    "max_duration_seconds": row.max_duration_seconds,
                    "stagnant_runs": row.stagnant_runs,
                    "expected_updated_at": next_updated,
                }
                row.status = GOAL_ACTIVE
                row.pause_reason = None
                row.last_error = None
                row.stagnant_runs = 0
                row.updated_at = next_updated
                if add_cost_usd > 0:
                    row.max_cost_usd = row.max_cost_usd + add_cost_usd
                if add_steps > 0:
                    row.max_steps = row.max_steps + add_steps
                if add_duration_seconds > 0:
                    row.max_duration_seconds = (
                        row.max_duration_seconds + add_duration_seconds
                    )
                await session.flush()
                await session.refresh(row)
                return row, snapshot
        except IntegrityError as exc:
            raise GoalChatBusyError(
                "Another active goal already owns this chat"
            ) from exc

    @staticmethod
    async def restore_paused(
        goal_id: str,
        user_id: str,
        *,
        pause_reason: str | None,
        last_error: str | None,
        max_cost_usd: Decimal,
        max_steps: int,
        max_duration_seconds: int,
        stagnant_runs: int,
        expected_updated_at: datetime,
    ) -> Goal | None:
        """Roll back an `active` goal back to its prior `paused` snapshot if
        scheduling its resumed segment failed. Guards on `expected_updated_at`
        so a concurrent pause/cancel/re-resume is never overwritten."""
        async with session_scope() as session:
            return await session.scalar(
                update(Goal)
                .where(
                    Goal.id == goal_id,
                    Goal.user_id == user_id,
                    Goal.status == GOAL_ACTIVE,
                    Goal.updated_at == expected_updated_at,
                )
                .values(
                    status=GOAL_PAUSED,
                    pause_reason=pause_reason,
                    last_error=last_error,
                    max_cost_usd=max_cost_usd,
                    max_steps=max_steps,
                    max_duration_seconds=max_duration_seconds,
                    stagnant_runs=stagnant_runs,
                )
                .returning(Goal)
            )

    @staticmethod
    async def delete_unstarted(goal_id: str, user_id: str) -> bool:
        """Remove an unstarted goal row (e.g. if message admission raced with a
        duplicate message id)."""
        async with session_scope() as session:
            deleted = await session.scalar(
                delete(Goal)
                .where(
                    Goal.id == goal_id,
                    Goal.user_id == user_id,
                    Goal.runs_count == 0,
                    Goal.last_settled_run_id.is_(None),
                )
                .returning(Goal.id)
            )
            return deleted is not None
