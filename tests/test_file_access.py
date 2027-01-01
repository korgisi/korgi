"""`file` rows as the access list, against the migrated shared schema."""

from unittest.mock import AsyncMock, patch

from sqlalchemy import select, text

from src.core.file_access import is_safe_key, key_is_readable
from src.core.messages import AttachmentNotAllowed, claim_uploads, process_attachments
from src.db.models import File
from src.domain.file.repository import FileRepository
from shared_db_case import SharedDbTestCase

FORK_SQL = "INSERT INTO chat (id, user_id, title) VALUES ('fork', 'u1', 'Fork')"


class TestFileAccess(SharedDbTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        async with self.engine.begin() as conn:
            await conn.execute(text(FORK_SQL))

    async def _add(self, chat_id: str, key: str) -> None:
        await FileRepository.create(
            s3_key=key, user_id="u1", chat_id=chat_id, filename=key.rsplit("/", 1)[-1]
        )

    async def test_a_key_is_readable_when_any_row_names_it(self):
        await self._add("c1", "uploads/a")
        self.assertTrue(await key_is_readable("uploads/a"))
        self.assertFalse(await key_is_readable("uploads/b"))

    async def test_a_key_stays_readable_through_a_fork_row(self):
        await self._add("c1", "uploads/x")
        await self._add("fork", "uploads/x")
        self.assertTrue(await key_is_readable("uploads/x"))

    async def test_chat_scoped_readability_isolates_other_chats(self):
        await self._add("c1", "uploads/c1-only")
        await self._add("fork", "uploads/fork-only")
        await FileRepository.create(
            s3_key="uploads/unattached",
            user_id="u1",
            chat_id=None,
            filename="unattached",
        )
        self.assertTrue(await key_is_readable("uploads/c1-only", chat_id="c1"))
        self.assertFalse(await key_is_readable("uploads/c1-only", chat_id="fork"))
        self.assertTrue(await key_is_readable("uploads/fork-only", chat_id="fork"))
        self.assertFalse(await key_is_readable("uploads/fork-only", chat_id="c1"))
        self.assertFalse(await key_is_readable("uploads/unattached", chat_id="c1"))
        # Unscoped reads continue to allow any key backed by a file row.
        self.assertTrue(await key_is_readable("uploads/c1-only"))
        self.assertTrue(await key_is_readable("uploads/fork-only"))

        # Explicit s3Key parts sent with a message are claimed for the chat so
        # chat-scoped (incognito) reads succeed.
        claimed = await claim_uploads(
            [
                {
                    "role": "user",
                    "parts": [
                        {
                            "type": "file",
                            "s3Key": "uploads/unattached",
                            "mediaType": "text/plain",
                        }
                    ],
                }
            ],
            "c1",
            "u1",
        )
        self.assertEqual(claimed[0]["parts"][0]["s3Key"], "uploads/unattached")
        self.assertTrue(await key_is_readable("uploads/unattached", chat_id="c1"))

    async def test_traversal_keys_are_refused_even_with_a_row(self):
        await self._add("c1", "uploads/../secret")
        self.assertFalse(await key_is_readable("uploads/../secret"))
        self.assertFalse(is_safe_key("a\\b"))
        self.assertFalse(is_safe_key(""))
        self.assertTrue(is_safe_key("uploads/0b4c"))

    async def test_process_attachments_requires_a_row_for_s3_keys(self):
        message = {
            "role": "user",
            "parts": [{"type": "file", "s3Key": "uploads/u", "mediaType": "image/png"}],
        }
        with self.assertRaises(AttachmentNotAllowed):
            await process_attachments([message], "c1", "u1")
        await self._add("c1", "uploads/u")
        [out] = await process_attachments([message], "c1", "u1")
        self.assertEqual(out["parts"][0]["_attachment"]["s3Path"], "uploads/u")

    async def test_process_attachments_records_cloned_urls(self):
        message = {
            "role": "user",
            "parts": [
                {
                    "type": "file",
                    "url": "https://files.example.com/report.pdf",
                    "mediaType": "application/pdf",
                }
            ],
        }
        with patch(
            "src.core.messages.clone_file_to_storage",
            AsyncMock(return_value="uploads/abc"),
        ):
            await process_attachments([message], "c1", "u1")
        async with self.Session() as session:
            row = await session.scalar(select(File))
        self.assertEqual(
            (row.s3_key, row.chat_id, row.user_id, row.filename, row.media_type),
            (
                "uploads/abc",
                "c1",
                "u1",
                "report.pdf",
                "application/pdf",
            ),
        )
