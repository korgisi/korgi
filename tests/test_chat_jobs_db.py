"""`chat` queue repositories over the Alembic-migrated database.

Skipped when Postgres (PGHOST) is unavailable; see `shared_db_case`.
"""

import uuid
from datetime import datetime, timedelta

from shared_db_case import SharedDbTestCase
from sqlalchemy import select, text

from src.db.models import Chat, File, ScheduledJob
from src.domain.chat.repository import ChatRepository
from src.domain.file.repository import FileRepository
from src.domain.notification.repository import NotificationRepository
from src.domain.user.repository import UserRepository

NOW = datetime(2030, 1, 2)
OLD = datetime(2029, 12, 31)
CUTOFF = datetime(2030, 1, 1)


class TestNotificationRepository(SharedDbTestCase):
    async def test_create_clears_the_pending_job(self):
        async with self.Session.begin() as session:
            session.add(ScheduledJob(id="sj1", chat_id="c1", job_id="j1"))
        self.assertFalse(await NotificationRepository.exists_for_job("j1"))

        row = await NotificationRepository.create_for_finished_job(
            user_id="u1",
            chat_id="c1",
            job_id="j1",
            kind="scheduled_follow_up_completed",
            title="Check in",
            body="Hi",
        )

        self.assertEqual(row.job_id, "j1")
        self.assertIsNotNone(row.created_at)
        self.assertTrue(await NotificationRepository.exists_for_job("j1"))
        async with self.Session() as session:
            self.assertIsNone(
                await session.scalar(select(ScheduledJob).where(ScheduledJob.job_id == "j1"))
            )

    async def test_user_contact(self):
        contact = await UserRepository.get_contact("u1")
        self.assertEqual((contact.id, contact.username), ("u1", "u"))
        self.assertIsNone(await UserRepository.get_contact("nobody"))


class TestIncognitoPurge(SharedDbTestCase):
    async def test_deletes_only_stale_incognito_chats(self):
        async with self.Session.begin() as session:
            session.add_all(
                [
                    Chat(id="stale", user_id="u1", title="x", is_incognito=True, updated_at=OLD),
                    Chat(id="fresh", user_id="u1", title="x", is_incognito=True, updated_at=NOW),
                    Chat(id="normal", user_id="u1", title="x", updated_at=OLD),
                ]
            )
            await session.flush()
            await session.execute(
                text(
                    "INSERT INTO bookmark (id, user_id, message_id, chat_id, content)"
                    " VALUES ('b1', 'u1', 'm1', 'stale', '[]'::jsonb)"
                )
            )

        deleted = await ChatRepository.delete_incognito_older_than(CUTOFF, limit=500)

        self.assertEqual(deleted, 1)
        async with self.Session() as session:
            ids = set(await session.scalars(select(Chat.id)))
            self.assertNotIn("stale", ids)
            self.assertTrue({"fresh", "normal"} <= ids)
            self.assertEqual(
                (await session.execute(text("SELECT count(*) FROM bookmark"))).scalar(), 0
            )


class TestFileCleanup(SharedDbTestCase):
    async def _file(self, key: str, *, chat_id: str | None, created_at: datetime) -> uuid.UUID:
        file_id = uuid.uuid4()
        async with self.Session.begin() as session:
            session.add(
                File(
                    id=file_id,
                    s3_key=key,
                    user_id="u1",
                    chat_id=chat_id,
                    filename="a.png",
                    created_at=created_at,
                )
            )
        return file_id

    async def _keys(self) -> list[str]:
        async with self.Session() as session:
            return list(await session.scalars(select(File.s3_key)))

    async def test_removes_stale_orphans_and_only_unreferenced_objects(self):
        await self._file("uploads/abandoned", chat_id=None, created_at=OLD)
        await self._file("uploads/fresh", chat_id=None, created_at=NOW - timedelta(minutes=1))
        await self._file("uploads/shared", chat_id=None, created_at=OLD)
        await self._file("uploads/shared", chat_id="c1", created_at=OLD)
        deleted_objects: list[str] = []

        async def delete_objects(keys: list[str]) -> None:
            deleted_objects.extend(keys)

        rows, objects = await FileRepository.delete_orphaned(
            cutoff=CUTOFF, limit=500, delete_objects=delete_objects
        )

        self.assertEqual((rows, objects), (2, 1))
        self.assertEqual(deleted_objects, ["uploads/abandoned"])
        self.assertEqual(
            sorted(await self._keys()),
            ["uploads/fresh", "uploads/shared"],
        )

    async def test_keeps_rows_when_object_delete_fails(self):
        await self._file("uploads/abandoned", chat_id=None, created_at=OLD)

        async def fail(keys: list[str]) -> None:
            raise RuntimeError("s3 down")

        with self.assertRaises(RuntimeError):
            await FileRepository.delete_orphaned(cutoff=CUTOFF, limit=500, delete_objects=fail)
        self.assertEqual(await self._keys(), ["uploads/abandoned"])
