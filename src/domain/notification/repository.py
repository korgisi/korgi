from uuid import uuid4

from sqlalchemy import case, delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert

from src.db.engine import session_scope
from src.db.models import Chat, Notification, ScheduledJob


class NotificationRepository:
    """`notification` rows of finished scheduled follow-ups (one per job)."""

    @staticmethod
    async def exists_for_job(job_id: str) -> bool:
        async with session_scope() as session:
            return bool(
                await session.scalar(
                    select(exists().where(Notification.job_id == job_id))
                )
            )

    @staticmethod
    async def get_kind_for_job(job_id: str) -> str | None:
        async with session_scope() as session:
            return await session.scalar(
                select(Notification.kind).where(Notification.job_id == job_id)
            )

    @staticmethod
    async def create_for_finished_job(
        *,
        user_id: str,
        chat_id: str,
        job_id: str,
        kind: str,
        title: str,
        body: str | None,
    ) -> Notification | None:
        """Idempotently insert the notification and drop the pending
        `scheduled_job` row, in one transaction."""
        async with session_scope() as session:
            row_id = await session.scalar(
                insert(Notification)
                .values(
                    id=str(uuid4()),
                    user_id=user_id,
                    chat_id=chat_id,
                    job_id=job_id,
                    kind=kind,
                    title=title,
                    body=body,
                )
                .on_conflict_do_nothing(index_elements=[Notification.job_id])
                .returning(Notification.id)
            )
            await session.execute(
                delete(ScheduledJob).where(ScheduledJob.job_id == job_id)
            )
            if row_id is None:
                return None
            return await session.get(Notification, row_id)

    @staticmethod
    async def create_for_goal(
        *,
        user_id: str,
        chat_id: str,
        job_id: str,
        kind: str,
        title: str,
        body: str | None,
    ) -> Notification | None:
        """Idempotently insert a goal notification keyed by `job_id`.
        Returns the created row, or None when `job_id` was already recorded."""
        async with session_scope() as session:
            row_id = await session.scalar(
                insert(Notification)
                .values(
                    id=str(uuid4()),
                    user_id=user_id,
                    chat_id=chat_id,
                    job_id=job_id,
                    kind=kind,
                    title=title,
                    body=body,
                )
                .on_conflict_do_nothing(index_elements=[Notification.job_id])
                .returning(Notification.id)
            )
            if row_id is None:
                return None
            return await session.get(Notification, row_id)

    @staticmethod
    async def create_for_routine(
        *,
        user_id: str,
        chat_id: str,
        job_id: str,
        kind: str,
        title: str,
        body: str | None,
    ) -> Notification | None:
        """Idempotently insert a routine occurrence notification keyed by `job_id`.
        Returns the created row, or None when `job_id` was already recorded."""
        async with session_scope() as session:
            row_id = await session.scalar(
                insert(Notification)
                .values(
                    id=str(uuid4()),
                    user_id=user_id,
                    chat_id=chat_id,
                    job_id=job_id,
                    kind=kind,
                    title=title,
                    body=body,
                )
                .on_conflict_do_nothing(index_elements=[Notification.job_id])
                .returning(Notification.id)
            )
            if row_id is None:
                return None
            return await session.get(Notification, row_id)

    @staticmethod
    async def list_for_user(user_id: str) -> list[Notification]:
        """The user's notifications, unread first and newest first within
        each. Incognito chats' notifications are hidden."""
        async with session_scope() as session:
            rows = await session.scalars(
                select(Notification)
                .join(Chat, Chat.id == Notification.chat_id)
                .where(Notification.user_id == user_id, Chat.is_incognito.is_(False))
                .order_by(
                    case((Notification.read_at.is_(None), 0), else_=1),
                    Notification.created_at.desc(),
                )
            )
            return list(rows)

    @staticmethod
    async def mark_read(user_id: str, ids: list[str]) -> None:
        """Already read notifications keep their read time."""
        async with session_scope() as session:
            await session.execute(
                update(Notification)
                .where(Notification.user_id == user_id, Notification.id.in_(ids))
                .values(
                    read_at=func.coalesce(Notification.read_at, func.now()),
                    updated_at=Notification.updated_at,
                )
            )
