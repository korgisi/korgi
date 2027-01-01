"""DB integration tests for agent-generated files: persistence, message linking,
chat retrieval, signed URLs, branching, incognito purge, and orphan cleanup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from shared_db_case import SharedDbTestCase
from sqlalchemy import select, update

from src.api.errors import ApiError, ApiErrorCode
from src.api.services.chats import ChatsService
from src.api.services.files import FilesService
from src.core.file_access import key_is_readable
from src.core.generated_files import persist_generated_file
from src.core.mime import DOCX_MIME
from src.db.models import Chat, File, Message
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import RunStart
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.file.repository import FileRepository
from src.runs.engine import RunEngine
from src.workflow.run_record import build_run_record, build_user_message


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        _ = content_type, content_disposition
        self.objects[key] = body

    async def sign(self, key: str, *, content_disposition: str | None = None) -> str:
        _ = content_disposition
        return f"https://signed.example.test/{key}"

    async def delete(self, keys: list[str]) -> None:
        self.deleted.extend(keys)
        for key in keys:
            self.objects.pop(key, None)


class TestGeneratedFilesDb(SharedDbTestCase):
    async def test_persist_link_retrieve_chat_and_signed_url(self):
        storage = _FakeStorage()
        with patch("src.core.generated_files.get_storage", return_value=storage):
            ref = await persist_generated_file(
                data=b"PK\x03\x04fake-docx",
                filename="Summary.docx",
                media_type=DOCX_MIME,
                user_id="u1",
                chat_id="c1",
            )

        user_msg = build_user_message(
            message_id="run-gen-1",
            prompt="Write a docx summary",
            parts=None,
        )
        await ChatRunRepository.start(
            RunStart(
                id="run-gen-1",
                chat_id="c1",
                user_id="u1",
                model="openrouter:test",
                user_message=user_msg,
            )
        )

        record = build_run_record(
            run_id="run-gen-1",
            chat_id="c1",
            user_id="u1",
            model="openrouter:test",
            prompt="Write a docx summary",
            user_message=user_msg,
            assistant_message_id="assistant-gen-1",
            final_text="Done!",
            tool_calls=[],
            usage=[],
            new_messages=[
                ModelRequest(parts=[UserPromptPart(content="Write a docx summary")]),
                ModelResponse(
                    parts=[
                        TextPart(content="Done!"),
                        FilePart(
                            content=BinaryContent(
                                data=b"PK\x03\x04fake-docx", media_type=DOCX_MIME
                            )
                        ),
                    ]
                ),
            ],
            finish_reason="stop",
            error=None,
            generated_files=[ref],
        )
        await ChatRunRepository.save(record)

        # `file.message_id` is linked to the assistant message in Postgres.
        async with self.Session() as session:
            file_row = await session.scalar(
                select(File).where(File.s3_key == ref.s3_key)
            )
            msg_row = await session.scalar(
                select(Message).where(Message.id == "assistant-gen-1")
            )
        self.assertIsNotNone(file_row)
        self.assertEqual(file_row.message_id, "assistant-gen-1")
        self.assertEqual(file_row.size_bytes, len(b"PK\x03\x04fake-docx"))
        self.assertIsNotNone(msg_row)
        self.assertEqual(
            [p["part_kind"] for p in msg_row.content["parts"]],
            ["text"],
        )

        # `ChatsService.get` returns the generated file in assistant `parts`.
        chat_detail = await ChatsService(RunEngine()).get("c1", "u1")
        assistant_ui = next(m for m in chat_detail.messages if m.role == "assistant")
        file_parts = [p for p in assistant_ui.parts if p.get("type") == "file"]
        self.assertEqual(
            file_parts,
            [
                {
                    "type": "file",
                    "url": ref.s3_key,
                    "mediaType": DOCX_MIME,
                    "filename": "Summary.docx",
                    "sizeBytes": len(b"PK\x03\x04fake-docx"),
                }
            ],
        )

        # `GET /api/v1/files/url?key=generated/...` signs the key when a row exists.
        with patch("src.api.services.files.get_storage", return_value=storage):
            signed = await FilesService().signed_url(ref.s3_key, None)
            self.assertEqual(signed.url, f"https://signed.example.test/{ref.s3_key}")
            with self.assertRaises(ApiError) as ctx:
                await FilesService().signed_url("generated/does-not-exist", None)
            self.assertEqual(ctx.exception.code, ApiErrorCode.NOT_FOUND)

    async def test_branch_copies_generated_file_rows_and_survives_source_delete(self):
        storage = _FakeStorage()
        with patch("src.core.generated_files.get_storage", return_value=storage):
            ref = await persist_generated_file(
                data=b"png-bytes",
                filename="chart.png",
                media_type="image/png",
                user_id="u1",
                chat_id="c1",
            )

        user_msg = build_user_message(message_id="run-b1", prompt="hi", parts=None)
        await ChatRunRepository.start(
            RunStart(
                id="run-b1",
                chat_id="c1",
                user_id="u1",
                user_message=user_msg,
            )
        )
        record = build_run_record(
            run_id="run-b1",
            chat_id="c1",
            user_id="u1",
            model="openrouter:test",
            prompt="hi",
            user_message=user_msg,
            assistant_message_id="a-b1",
            final_text="ok",
            tool_calls=[],
            usage=[],
            new_messages=[
                ModelRequest(parts=[UserPromptPart(content="hi")]),
                ModelResponse(parts=[TextPart(content="ok")]),
            ],
            finish_reason="stop",
            error=None,
            generated_files=[ref],
        )
        await ChatRunRepository.save(record)

        source = await ChatRepository.get_owned("c1", "u1")
        self.assertIsNotNone(source)
        await ChatRepository.branch(
            source=source,
            new_chat_id="c1-branch",
            until_message_id="a-b1",
        )

        # Delete the source chat and backdate orphaned file rows so cleanup runs.
        await ChatRepository.delete_owned("c1", "u1")
        old = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=48)
        async with self.Session() as session:
            await session.execute(
                update(File).where(File.chat_id.is_(None)).values(created_at=old)
            )
            await session.commit()

        cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=24)
        deleted_rows, deleted_objects = await FileRepository.delete_orphaned(
            cutoff=cutoff, limit=100, delete_objects=storage.delete
        )
        self.assertEqual(deleted_rows, 1)
        # Branch still references `ref.s3_key`, so the S3 object is NOT deleted.
        self.assertEqual(deleted_objects, 0)
        self.assertEqual(storage.deleted, [])
        self.assertTrue(await key_is_readable(ref.s3_key))

    async def test_incognito_purge_and_file_cleanup_delete_generated_files(self):
        storage = _FakeStorage()
        old = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=48)

        await ChatRepository.create_if_missing(
            chat_id="incog-1",
            user_id="u1",
            title="Incognito",
            model_id="openrouter:test",
            is_incognito=True,
        )
        with patch("src.core.generated_files.get_storage", return_value=storage):
            incog_ref = await persist_generated_file(
                data=b"secret-image",
                filename="ephemeral.png",
                media_type="image/png",
                user_id="u1",
                chat_id="incog-1",
            )
            orphan_ref = await persist_generated_file(
                data=b"unattached",
                filename="orphan.pdf",
                media_type="application/pdf",
                user_id="u1",
                chat_id=None,
            )

        async with self.Session() as session:
            await session.execute(
                update(Chat).where(Chat.id == "incog-1").values(updated_at=old)
            )
            await session.execute(
                update(File)
                .where(File.s3_key.in_((incog_ref.s3_key, orphan_ref.s3_key)))
                .values(created_at=old)
            )
            await session.commit()

        cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=24)
        purged = await ChatRepository.delete_incognito_older_than(cutoff, limit=100)
        self.assertEqual(purged, 1)

        deleted_rows, deleted_objects = await FileRepository.delete_orphaned(
            cutoff=cutoff, limit=100, delete_objects=storage.delete
        )
        self.assertEqual(deleted_rows, 2)
        self.assertEqual(deleted_objects, 2)
        self.assertEqual(
            set(storage.deleted),
            {incog_ref.s3_key, orphan_ref.s3_key},
        )
        self.assertFalse(await key_is_readable(incog_ref.s3_key))
        self.assertFalse(await key_is_readable(orphan_ref.s3_key))

    async def test_failed_s3_upload_stays_unattached_for_orphan_cleanup(self):
        storage = _FakeStorage()

        async def failing_put(*_args, **_kwargs):
            raise RuntimeError("s3 put failed")

        storage.put = failing_put  # type: ignore[method-assign]
        with (
            patch("src.core.generated_files.get_storage", return_value=storage),
            self.assertRaisesRegex(RuntimeError, "s3 put failed"),
        ):
            await persist_generated_file(
                data=b"partial-bytes",
                filename="failed.pdf",
                media_type="application/pdf",
                user_id="u1",
                chat_id="c1",
            )

        old = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=48)
        async with self.Session() as session:
            row = await session.scalar(
                select(File).where(File.filename == "failed.pdf")
            )
            self.assertIsNotNone(row)
            self.assertIsNone(row.chat_id)
            self.assertIsNone(row.message_id)
            row.created_at = old
            await session.commit()
            failed_key = row.s3_key

        cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=24)
        deleted_rows, deleted_objects = await FileRepository.delete_orphaned(
            cutoff=cutoff, limit=100, delete_objects=storage.delete
        )
        self.assertEqual(deleted_rows, 1)
        self.assertEqual(deleted_objects, 1)
        self.assertEqual(storage.deleted, [failed_key])
        self.assertFalse(await key_is_readable(failed_key))
