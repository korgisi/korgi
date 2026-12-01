"""Repositories behind turn admission, against the migrated shared database
(skipped when Postgres is unavailable)."""

from sqlalchemy import select, text

from src.core.chat_model import DEFAULT_CHAT_MODEL_ID
from src.db.models import Chat, File
from src.domain.chat.repository import ChatRepository
from src.domain.file.repository import FileRepository
from shared_db_case import SharedDbTestCase


class TestChatCreation(SharedDbTestCase):
    async def test_create_if_missing_is_idempotent(self) -> None:
        chat, created = await ChatRepository.create_if_missing(
            chat_id="new-chat",
            user_id="u1",
            title="New Chat",
            model_id=DEFAULT_CHAT_MODEL_ID,
            is_incognito=True,
        )
        self.assertTrue(created)
        self.assertEqual((chat.user_id, chat.title, chat.is_incognito), ("u1", "New Chat", True))
        again, created = await ChatRepository.create_if_missing(
            chat_id="new-chat",
            user_id="user-1",
            title="Other",
            model_id=None,
            is_incognito=False,
        )
        self.assertFalse(created)
        # The existing row wins; the route then rejects the foreign user.
        self.assertEqual((again.user_id, again.title), ("u1", "New Chat"))

    async def test_set_model_and_title(self) -> None:
        await ChatRepository.set_model("c1", "~anthropic/claude-haiku-latest")
        self.assertFalse(
            await ChatRepository.set_title_if_unchanged(
                "c1", placeholder="New Chat", title="Generated"
            )
        )
        async with self.engine.begin() as conn:
            await conn.execute(text("UPDATE chat SET title = 'New Chat' WHERE id = 'c1'"))
        self.assertTrue(
            await ChatRepository.set_title_if_unchanged(
                "c1", placeholder="New Chat", title="Generated"
            )
        )
        async with self.Session() as session:
            chat = await session.get(Chat, "c1")
        self.assertEqual((chat.title, chat.model_id), ("Generated", "~anthropic/claude-haiku-latest"))

    async def test_any_openrouter_model_id_is_stored(self) -> None:
        chat, _ = await ChatRepository.create_if_missing(
            chat_id="new-chat",
            user_id="u1",
            title="New Chat",
            model_id="vendor/not-in-any-catalog",
            is_incognito=False,
        )
        self.assertEqual(chat.model_id, "vendor/not-in-any-catalog")
        await ChatRepository.set_model("c1", "other-vendor/model:free")
        async with self.Session() as session:
            self.assertEqual(
                (await session.get(Chat, "c1")).model_id, "other-vendor/model:free"
            )


class TestClaimForChat(SharedDbTestCase):
    async def _rows(self, key: str):
        async with self.Session() as session:
            return (
                await session.scalars(select(File).where(File.s3_key == key).order_by(File.created_at))
            ).all()

    async def _upload(self, key: str, user_id="u1", chat_id=None):
        async with self.Session() as session:
            session.add(
                File(
                    s3_key=key,
                    user_id=user_id,
                    chat_id=chat_id,
                    filename="a.png",
                    media_type="image/png",
                    size_bytes=3,
                )
            )
            await session.commit()

    async def test_attaches_unattached_upload_once(self) -> None:
        await self._upload("uploads/a")
        for _ in range(2):
            self.assertTrue(
                await FileRepository.claim_for_chat(s3_key="uploads/a", user_id="u1", chat_id="c1")
            )
        rows = await self._rows("uploads/a")
        self.assertEqual([r.chat_id for r in rows], ["c1"])

    async def test_file_from_another_chat_gets_a_new_row(self) -> None:
        await self._upload("uploads/b", chat_id="c1")
        async with self.engine.begin() as conn:
            await conn.execute(text("INSERT INTO chat (id, user_id, title) VALUES ('c2', 'u1', 'C2')"))
        self.assertTrue(
            await FileRepository.claim_for_chat(s3_key="uploads/b", user_id="u1", chat_id="c2")
        )
        rows = await self._rows("uploads/b")
        self.assertEqual(sorted(r.chat_id for r in rows), ["c1", "c2"])
        self.assertEqual({r.filename for r in rows}, {"a.png"})

    async def test_other_users_file_is_refused(self) -> None:
        await self._upload("uploads/c", user_id="user-1")
        self.assertFalse(
            await FileRepository.claim_for_chat(s3_key="uploads/c", user_id="u1", chat_id="c1")
        )
