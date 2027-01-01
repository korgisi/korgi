from datetime import datetime
from uuid import uuid4

from sqlalchemy import delete, exists, func, select
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import Chat, Notification, ScheduledJob, User
from src.domain.scheduled_job.models import (
    DEFAULT_TITLE,
    MAX_PENDING_FOLLOW_UPS,
    MAX_PENDING_FOLLOW_UPS_PER_CHAT,
    PendingScheduledJob,
    ScheduledJobLimitError,
)

__all__ = [
    "DEFAULT_TITLE",
    "MAX_PENDING_FOLLOW_UPS",
    "MAX_PENDING_FOLLOW_UPS_PER_CHAT",
    "PendingScheduledJob",
    "ScheduledJobLimitError",
    "ScheduledJobRepository",
]


class ScheduledJobRepository:
    """`scheduled_job` rows are the pending follow-ups; a row is deleted when
    its run finishes (together with the notification)."""

    @staticmethod
    async def create(
        *,
        chat_id: str,
        job_id: str,
        run_id: str | None = None,
        title: str | None = None,
        instruction: str | None = None,
        scheduled_for: datetime | None = None,
        timezone: str | None = None,
        max_per_chat: int = MAX_PENDING_FOLLOW_UPS_PER_CHAT,
        max_total: int = MAX_PENDING_FOLLOW_UPS,
    ) -> bool:
        """Insert the scheduled job idempotently. Returns False when a job (or
        finished notification) with the same `job_id` already exists. Raises
        `ScheduledJobLimitError` when pending follow-up caps are reached."""
        async with session_scope() as session:
            already_notified = await session.scalar(
                select(exists().where(Notification.job_id == job_id))
            )
            if already_notified:
                return False
            already_scheduled = await session.scalar(
                select(exists().where(ScheduledJob.job_id == job_id))
            )
            if already_scheduled:
                return False

            # Serialize pending follow-up creation per user so caps hold under races.
            owner_id = await session.scalar(
                select(User.id)
                .join(Chat, Chat.user_id == User.id)
                .where(Chat.id == chat_id)
                .with_for_update()
            )
            chat_count = await session.scalar(
                select(func.count(ScheduledJob.id)).where(
                    ScheduledJob.chat_id == chat_id
                )
            )
            if (chat_count or 0) >= max_per_chat:
                raise ScheduledJobLimitError(
                    f"Maximum of {max_per_chat} pending follow-ups per chat reached."
                )
            if owner_id is not None:
                total_count = await session.scalar(
                    select(func.count(ScheduledJob.id))
                    .join(Chat, Chat.id == ScheduledJob.chat_id)
                    .where(Chat.user_id == owner_id)
                )
                if (total_count or 0) >= max_total:
                    raise ScheduledJobLimitError(
                        f"Maximum of {max_total} pending follow-ups reached."
                    )

            inserted = await session.scalar(
                insert(ScheduledJob)
                .values(
                    id=str(uuid4()),
                    chat_id=chat_id,
                    job_id=job_id,
                    run_id=run_id,
                    title=title,
                    instruction=instruction,
                    scheduled_for=scheduled_for,
                    timezone=timezone,
                )
                .on_conflict_do_nothing(index_elements=[ScheduledJob.job_id])
                .returning(ScheduledJob.id)
            )
            return inserted is not None

    @staticmethod
    async def delete_by_job_id(job_id: str) -> None:
        async with session_scope() as session:
            await session.execute(
                delete(ScheduledJob).where(ScheduledJob.job_id == job_id)
            )

    @staticmethod
    async def get_pending(job_id: str) -> PendingScheduledJob | None:
        """The pending follow-up with this job id; none once it has run or
        was never created by the tool (no instruction)."""
        async with session_scope() as session:
            rows = await session.execute(
                select(ScheduledJob, Chat.user_id)
                .join(Chat, Chat.id == ScheduledJob.chat_id)
                .where(
                    ScheduledJob.job_id == job_id,
                    ScheduledJob.instruction.is_not(None),
                )
            )
            row = rows.first()
            return PendingScheduledJob.from_row(*row) if row else None

    @staticmethod
    async def list_pending() -> list[PendingScheduledJob]:
        """Every pending follow-up, oldest first."""
        async with session_scope() as session:
            rows = await session.execute(
                select(ScheduledJob, Chat.user_id)
                .join(Chat, Chat.id == ScheduledJob.chat_id)
                .where(ScheduledJob.instruction.is_not(None))
                .order_by(ScheduledJob.scheduled_for)
            )
            return [PendingScheduledJob.from_row(job, user_id) for job, user_id in rows]

    @staticmethod
    async def list_pending_for_chat(
        chat_id: str, user_id: str
    ) -> list[PendingScheduledJob]:
        """Pending follow-ups in one chat owned by `user_id`, soonest first."""
        async with session_scope() as session:
            rows = await session.execute(
                select(ScheduledJob, Chat.user_id)
                .join(Chat, Chat.id == ScheduledJob.chat_id)
                .where(
                    ScheduledJob.chat_id == chat_id,
                    Chat.user_id == user_id,
                    ScheduledJob.instruction.is_not(None),
                )
                .order_by(
                    ScheduledJob.scheduled_for.asc(), ScheduledJob.created_at.asc()
                )
            )
            return [
                PendingScheduledJob.from_row(job, owner_id) for job, owner_id in rows
            ]

    @staticmethod
    async def delete_owned(job_id: str, chat_id: str, user_id: str) -> bool:
        """Delete a pending follow-up owned by `(chat_id, user_id)`.
        Returns True when a row was removed."""
        async with session_scope() as session:
            owned_chat = select(Chat.id).where(
                Chat.id == chat_id,
                Chat.user_id == user_id,
            )
            deleted_id = await session.scalar(
                delete(ScheduledJob)
                .where(
                    ScheduledJob.job_id == job_id,
                    ScheduledJob.chat_id == chat_id,
                    ScheduledJob.instruction.is_not(None),
                    ScheduledJob.chat_id.in_(owned_chat),
                )
                .returning(ScheduledJob.id)
            )
            return deleted_id is not None

