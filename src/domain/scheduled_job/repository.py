from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from sqlalchemy import delete, exists, select
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import Chat, Notification, ScheduledJob


DEFAULT_TITLE = "Scheduled follow-up"


@dataclass(frozen=True)
class PendingScheduledJob:
    job_id: str
    chat_id: str
    user_id: str
    title: str
    instruction: str
    scheduled_for: datetime
    timezone: str | None

    @classmethod
    def from_row(cls, job: ScheduledJob, user_id: str) -> "PendingScheduledJob":
        return cls(
            job_id=job.job_id,
            chat_id=job.chat_id,
            user_id=user_id,
            title=job.title or DEFAULT_TITLE,
            instruction=job.instruction or "",
            scheduled_for=job.scheduled_for,
            timezone=job.timezone,
        )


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
    ) -> bool:
        """Insert the scheduled job idempotently. Returns False when a job (or
        finished notification) with the same `job_id` already exists."""
        async with session_scope() as session:
            already_notified = await session.scalar(
                select(exists().where(Notification.job_id == job_id))
            )
            if already_notified:
                return False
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

