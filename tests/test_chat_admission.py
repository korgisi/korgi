"""Turn admission: chat titles and upload claims. Repository behaviour runs
against Postgres in `test_chat_admission_db.py`."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

from src.core import messages as messages_mod
from src.core.file_access import is_file_row_key
from src.core.messages import AttachmentNotAllowed, claim_uploads
from src.workflow import chat_title
from src.workflow.chat_title import NEW_CHAT_TITLE, clean_title, message_text


class TestChatTitle(unittest.IsolatedAsyncioTestCase):
    def test_clean_title(self) -> None:
        self.assertEqual(clean_title('\n  "**Trip to Rome.**"\nextra'), "Trip to Rome")
        self.assertEqual(clean_title("«Отчёт»"), "Отчёт")
        self.assertEqual(len(clean_title("x" * 300)), chat_title.MAX_TITLE_LENGTH)
        self.assertEqual(clean_title("  \n "), "")

    def test_message_text(self) -> None:
        parts = [
            {"type": "text", "text": "Plan"},
            {"type": "file", "url": "uploads/a"},
            {"type": "text", "text": "a trip"},
        ]
        self.assertEqual(message_text(parts), "Plan a trip")
        self.assertEqual(message_text(None), "")

    async def _generate(self, output: str, replaced: bool = True):
        agent = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(output=output)))
        with (
            patch.object(chat_title, "chat_title_agent", return_value=agent),
            patch.object(
                chat_title.ChatRepository,
                "set_title_if_unchanged",
                AsyncMock(return_value=replaced),
            ) as set_title,
            patch.object(chat_title, "publish_chat_updated") as publish,
        ):
            await chat_title.generate_chat_title(chat_id="c1", user_id="u1", text="hi")
        return set_title, publish

    async def test_replaces_placeholder_and_publishes(self) -> None:
        set_title, publish = await self._generate('"Greeting"')
        set_title.assert_awaited_once_with("c1", placeholder=NEW_CHAT_TITLE, title="Greeting")
        publish.assert_called_once_with("u1", "c1")

    async def test_renamed_chat_is_not_published(self) -> None:
        _, publish = await self._generate("Greeting", replaced=False)
        publish.assert_not_called()

    async def test_empty_title_is_skipped(self) -> None:
        set_title, _ = await self._generate("   ")
        set_title.assert_not_awaited()

    async def test_failures_are_swallowed(self) -> None:
        agent = SimpleNamespace(run=AsyncMock(side_effect=RuntimeError("down")))
        with patch.object(chat_title, "chat_title_agent", return_value=agent):
            await chat_title.generate_chat_title(chat_id="c1", user_id="u1", text="hi")


class TestClaimUploads(unittest.IsolatedAsyncioTestCase):
    def test_is_file_row_key(self) -> None:
        self.assertTrue(is_file_row_key("uploads/abc"))
        self.assertTrue(is_file_row_key("generated/abc.docx"))
        for key in (None, "", "uploads/", "other/abc", "uploads/../x", "s3://uploads/a"):
            self.assertFalse(is_file_row_key(key), key)

    async def test_claims_stored_keys_and_marks_parts(self) -> None:
        messages = [
            {
                "role": "user",
                "parts": [
                    {"type": "text", "text": "see"},
                    {"type": "file", "url": "uploads/a", "mediaType": "image/png"},
                    {"type": "file", "url": "https://x.io/b.png"},
                    {"type": "file", "url": "generated/c", "s3Key": "generated/c"},
                ],
            }
        ]
        with patch.object(
            messages_mod.FileRepository, "claim_for_chat", AsyncMock(return_value=True)
        ) as claim:
            claimed = await claim_uploads(messages, "c1", "u1")
        self.assertEqual(
            claim.await_args_list,
            [
                call(s3_key="uploads/a", user_id="u1", chat_id="c1"),
                call(s3_key="generated/c", user_id="u1", chat_id="c1"),
            ],
        )
        self.assertEqual(claimed[0]["parts"][1]["s3Key"], "uploads/a")
        self.assertNotIn("s3Key", claimed[0]["parts"][2])
        # The caller's messages are left untouched.
        self.assertNotIn("s3Key", messages[0]["parts"][1])

    async def test_rejects_unowned_or_malformed_keys(self) -> None:
        for key, owned in (("uploads/a", False), ("secrets/a", True)):
            messages = [{"role": "user", "parts": [{"type": "file", "url": key}]}]
            with patch.object(
                messages_mod.FileRepository,
                "claim_for_chat",
                AsyncMock(return_value=owned),
            ):
                with self.assertRaises(AttachmentNotAllowed):
                    await claim_uploads(messages, "c1", "u1")


if __name__ == "__main__":
    unittest.main()
