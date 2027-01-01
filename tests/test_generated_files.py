"""Unit tests for the unified agent-generated files pipeline."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.generated_files import (
    DEFAULT_MAX_GENERATED_FILE_BYTES,
    GeneratedFileRef,
    GeneratedFileTooLargeError,
    configure_max_generated_file_bytes,
    get_max_generated_file_bytes,
    merge_generated_files,
    normalize_generated_media_type,
    persist_generated_file,
    record_generated_file,
    sanitize_generated_filename,
)
from src.core.mime import DOCX_MIME, PPTX_MIME, XLSX_MIME
from src.core.ui_messages import to_chat_messages
from src.workflow.events import emit_file
from src.workflow.history import (
    dump_model_message,
    load_model_message,
    strip_binary_parts,
)
from src.workflow.run_record import build_run_record, build_user_message


def _file_part(
    url: str, media_type: str, filename: str, size_bytes: int
) -> dict[str, object]:
    return {
        "type": "file",
        "url": url,
        "mediaType": media_type,
        "filename": filename,
        "sizeBytes": size_bytes,
    }


class TestGeneratedFileNamingAndMime(unittest.TestCase):
    def test_sanitize_filename_strips_traversal_and_control_chars(self):
        self.assertEqual(sanitize_generated_filename("../../etc/passwd"), "passwd")
        self.assertEqual(
            sanitize_generated_filename("C:\\Users\\demo\\report\x00\nfinal.pdf"),
            "reportfinal.pdf",
        )
        self.assertEqual(sanitize_generated_filename("...hidden.csv"), "hidden.csv")

    def test_sanitize_filename_uses_media_type_extension_for_empty_name(self):
        cases = [
            (None, "image/png", "file.png"),
            ("   ", DOCX_MIME, "file.docx"),
            ("../..", "application/zip", "file.zip"),
            ("", "application/octet-stream", "file"),
        ]
        for raw, media_type, expected in cases:
            self.assertEqual(
                sanitize_generated_filename(raw, media_type=media_type), expected
            )

    def test_sanitize_filename_truncates_preserving_extension(self):
        sanitized = sanitize_generated_filename("a" * 250 + ".xlsx")
        self.assertLessEqual(len(sanitized), 200)
        self.assertTrue(sanitized.endswith(".xlsx"))

    def test_normalize_media_type_strips_params_and_resolves_arbitrary_types(self):
        cases = [
            ("text/csv; charset=utf-8", "data.csv", "text/csv"),
            (None, "summary.docx", DOCX_MIME),
            ("application/octet-stream", "budget.xlsx", XLSX_MIME),
            ("", "deck.pptx", PPTX_MIME),
            (None, "bundle.zip", "application/zip"),
            (None, "doc.pdf", "application/pdf"),
        ]
        for media_type, filename, expected in cases:
            self.assertEqual(
                normalize_generated_media_type(media_type, filename=filename), expected
            )


class TestEmitFile(unittest.IsolatedAsyncioTestCase):
    async def test_emit_file_matches_client_data_file_contract(self):
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        await emit_file(
            queue,
            file_id="generated/abc",
            status="transferring",
            filename="chart.png",
            media_type="image/png",
        )
        await emit_file(
            queue,
            file_id="generated/abc",
            status="done",
            filename="chart.png",
            media_type="image/png",
            key="generated/abc",
            size_bytes=4096,
        )
        await emit_file(
            queue,
            file_id="generated/def",
            status="error",
            filename="broken.pdf",
            media_type="application/pdf",
            error="upload failed",
        )

        first = json.loads(queue.get_nowait())
        second = json.loads(queue.get_nowait())
        third = json.loads(queue.get_nowait())

        self.assertEqual(
            first,
            {
                "type": "data-file",
                "id": "generated/abc",
                "data": {
                    "id": "generated/abc",
                    "status": "transferring",
                    "filename": "chart.png",
                    "mediaType": "image/png",
                },
            },
        )
        self.assertEqual(
            second,
            {
                "type": "data-file",
                "id": "generated/abc",
                "data": {
                    "id": "generated/abc",
                    "status": "done",
                    "filename": "chart.png",
                    "mediaType": "image/png",
                    "key": "generated/abc",
                    "sizeBytes": 4096,
                },
            },
        )
        self.assertEqual(
            third,
            {
                "type": "data-file",
                "id": "generated/def",
                "data": {
                    "id": "generated/def",
                    "status": "error",
                    "filename": "broken.pdf",
                    "mediaType": "application/pdf",
                    "error": "upload failed",
                },
            },
        )


class TestPersistGeneratedFile(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        configure_max_generated_file_bytes(DEFAULT_MAX_GENERATED_FILE_BYTES)

    async def test_persists_row_before_s3_upload_and_emits_lifecycle_events(self):
        call_order: list[str] = []
        created_rows: list[dict] = []
        attached_rows: list[tuple] = []
        stored_objects: list[dict] = []

        async def fake_create(**kwargs):
            call_order.append("db_create")
            created_rows.append(kwargs)
            return "row-uuid-1"

        async def fake_attach(file_id, *, chat_id=None, message_id=None):
            call_order.append("db_attach")
            attached_rows.append((file_id, chat_id, message_id))

        async def fake_put(key, body, *, content_type, content_disposition=None):
            call_order.append("s3_put")
            stored_objects.append(
                {
                    "key": key,
                    "body": body,
                    "content_type": content_type,
                    "content_disposition": content_disposition,
                }
            )

        storage = SimpleNamespace(put=fake_put)
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        collector: list[GeneratedFileRef] = []

        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                side_effect=fake_create,
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                side_effect=fake_attach,
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            ref = await persist_generated_file(
                data=b"%PDF-1.7 sample",
                filename="nested/path/Q4 Report.pdf",
                media_type=None,
                user_id="u1",
                chat_id="c1",
                message_id="m1",
                run_id="r1",
                event_queue=queue,
                collector=collector,
            )

        self.assertEqual(call_order, ["db_create", "s3_put", "db_attach"])
        self.assertTrue(ref.s3_key.startswith("generated/"))
        self.assertEqual(ref.filename, "Q4 Report.pdf")
        self.assertEqual(ref.media_type, "application/pdf")
        self.assertEqual(ref.size_bytes, 15)
        self.assertEqual(collector, [ref])

        self.assertEqual(len(created_rows), 1)
        self.assertEqual(created_rows[0]["s3_key"], ref.s3_key)
        self.assertEqual(created_rows[0]["user_id"], "u1")
        self.assertIsNone(created_rows[0]["chat_id"])
        self.assertIsNone(created_rows[0]["message_id"])
        self.assertEqual(created_rows[0]["size_bytes"], 15)
        self.assertEqual(attached_rows, [("row-uuid-1", "c1", "m1")])

        self.assertEqual(len(stored_objects), 1)
        self.assertEqual(stored_objects[0]["content_type"], "application/pdf")
        self.assertIn("inline;", stored_objects[0]["content_disposition"])
        self.assertIn("Q4 Report.pdf", stored_objects[0]["content_disposition"])

        first = json.loads(queue.get_nowait())
        second = json.loads(queue.get_nowait())
        self.assertEqual(first["id"], ref.s3_key)
        self.assertEqual(first["data"]["status"], "transferring")
        self.assertNotIn("key", first["data"])
        self.assertEqual(second["id"], ref.s3_key)
        self.assertEqual(second["data"]["status"], "done")
        self.assertEqual(second["data"]["key"], ref.s3_key)
        self.assertEqual(second["data"]["sizeBytes"], 15)

    async def test_persists_async_byte_stream_for_arbitrary_types(self):
        async def chunk_stream() -> AsyncIterator[bytes]:
            yield b"col1,col2\n"
            yield b"1,2\n"

        put_mock = AsyncMock()
        create_mock = AsyncMock(return_value="row-uuid-2")
        attach_mock = AsyncMock()
        storage = SimpleNamespace(put=put_mock)

        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=create_mock,
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=attach_mock,
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            ref = await persist_generated_file(
                data=chunk_stream(),
                filename="export.csv",
                media_type="text/csv; charset=utf-8",
                user_id="u1",
                chat_id="c1",
            )

        self.assertEqual(ref.filename, "export.csv")
        self.assertEqual(ref.media_type, "text/csv")
        self.assertEqual(ref.size_bytes, 14)
        put_mock.assert_awaited_once()
        attach_mock.assert_awaited_once_with(
            "row-uuid-2", chat_id="c1", message_id=None
        )
        self.assertEqual(put_mock.await_args.args[1], b"col1,col2\n1,2\n")

    async def test_enforces_size_cap_and_emits_error_without_writing(self):
        configure_max_generated_file_bytes(10)
        self.assertEqual(get_max_generated_file_bytes(), 10)

        create_mock = AsyncMock()
        put_mock = AsyncMock()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        collector: list[GeneratedFileRef] = []

        chunks_read = 0

        async def oversized_stream() -> AsyncIterator[bytes]:
            nonlocal chunks_read
            for _ in range(5):
                chunks_read += 1
                yield b"123456"

        with (
            patch("src.core.generated_files.FileRepository.create", new=create_mock),
            patch(
                "src.core.generated_files.get_storage",
                return_value=SimpleNamespace(put=put_mock),
            ),
            self.assertRaises(GeneratedFileTooLargeError),
        ):
            await persist_generated_file(
                data=oversized_stream(),
                filename="huge.zip",
                media_type="application/zip",
                user_id="u1",
                chat_id="c1",
                event_queue=queue,
                collector=collector,
            )

        # Stopped as soon as limit was exceeded (2 * 6 = 12 > 10), not all 5 chunks.
        self.assertEqual(chunks_read, 2)
        create_mock.assert_not_awaited()
        put_mock.assert_not_awaited()
        self.assertEqual(collector, [])

        first = json.loads(queue.get_nowait())
        second = json.loads(queue.get_nowait())
        self.assertEqual(first["data"]["status"], "transferring")
        self.assertEqual(second["data"]["status"], "error")
        self.assertEqual(first["id"], second["id"])
        self.assertIn("exceeds maximum size", second["data"]["error"])

    async def test_storage_failure_emits_error_and_leaves_row_unattached(self):
        create_mock = AsyncMock(return_value="row-uuid-3")
        attach_mock = AsyncMock()
        put_mock = AsyncMock(side_effect=RuntimeError("s3 unavailable"))
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        collector: list[GeneratedFileRef] = []

        with (
            patch("src.core.generated_files.FileRepository.create", new=create_mock),
            patch("src.core.generated_files.FileRepository.attach", new=attach_mock),
            patch(
                "src.core.generated_files.get_storage",
                return_value=SimpleNamespace(put=put_mock),
            ),
            self.assertRaisesRegex(RuntimeError, "s3 unavailable"),
        ):
            await persist_generated_file(
                data=b"hello",
                filename="note.docx",
                media_type=DOCX_MIME,
                user_id="u1",
                chat_id="c1",
                event_queue=queue,
                collector=collector,
            )

        create_mock.assert_awaited_once()
        self.assertIsNone(create_mock.await_args.kwargs["chat_id"])
        attach_mock.assert_not_awaited()
        self.assertEqual(collector, [])
        first = json.loads(queue.get_nowait())
        second = json.loads(queue.get_nowait())
        self.assertEqual(first["data"]["status"], "transferring")
        self.assertEqual(second["data"]["status"], "error")
        self.assertEqual(second["data"]["error"], "s3 unavailable")


class TestDeduplicationRunRecordAndBinaryStripping(unittest.TestCase):
    def test_merge_generated_files_deduplicates_by_key_preserving_richer_metadata(self):
        collector: list[GeneratedFileRef] = []
        ref = GeneratedFileRef(
            s3_key="generated/1",
            filename="diagram.png",
            media_type="image/png",
            size_bytes=2048,
        )
        record_generated_file(collector, ref)
        record_generated_file(collector, ref)
        self.assertEqual(len(collector), 1)

        tool_extracted = [
            {
                "url": "generated/1",
                "mediaType": "application/octet-stream",
                "filename": "file",
            },
            {
                "url": "generated/2",
                "mediaType": "application/pdf",
                "filename": "report.pdf",
                "sizeBytes": 999,
            },
        ]
        merged = merge_generated_files(collector, tool_extracted)
        self.assertEqual(
            merged,
            [
                _file_part("generated/1", "image/png", "diagram.png", 2048),
                _file_part("generated/2", "application/pdf", "report.pdf", 999),
            ],
        )

    def test_build_run_record_merges_collected_and_tool_files_and_sets_file_keys(self):
        ref = GeneratedFileRef(
            s3_key="generated/abc",
            filename="chart.png",
            media_type="image/png",
            size_bytes=1234,
        )
        user_msg = build_user_message(message_id="u-msg", prompt="draw", parts=None)
        req = ModelRequest(parts=[UserPromptPart(content="draw")])
        resp = ModelResponse(parts=[TextPart(content="Here it is")])

        record = build_run_record(
            run_id="u-msg",
            chat_id="c1",
            user_id="u1",
            model="openrouter:test",
            prompt="draw",
            user_message=user_msg,
            assistant_message_id="a-msg",
            final_text="Here it is",
            tool_calls=[
                {
                    "toolCallId": "tc1",
                    "toolName": "render",
                    "input": {},
                    "output": {
                        "success": True,
                        "s3_path": "generated/abc",
                        "mime_type": "image/png",
                        "filename": "chart.png",
                    },
                }
            ],
            usage=[],
            new_messages=[req, resp],
            finish_reason="stop",
            error=None,
            generated_files=[ref],
        )

        self.assertEqual(len(record.assistant_messages), 1)
        assistant = record.assistant_messages[0]
        self.assertEqual(assistant.file_keys, ("generated/abc",))
        self.assertEqual(
            assistant.content["metadata"]["files"],
            [_file_part("generated/abc", "image/png", "chart.png", 1234)],
        )

    def test_build_run_record_persists_file_only_turn_without_binary_in_content(self):
        ref = GeneratedFileRef(
            s3_key="generated/img-only",
            filename="cat.png",
            media_type="image/png",
            size_bytes=512,
        )
        req = ModelRequest(parts=[UserPromptPart(content="make a cat")])
        resp = ModelResponse(
            parts=[
                FilePart(
                    content=BinaryContent(
                        data=b"\x89PNG\r\n\x1a\nraw-bytes", media_type="image/png"
                    )
                )
            ]
        )
        record = build_run_record(
            run_id="run-1",
            chat_id="c1",
            user_id="u1",
            model="openrouter:test",
            prompt="make a cat",
            user_message=None,
            assistant_message_id="a-1",
            final_text="",
            tool_calls=[],
            usage=[],
            new_messages=[req, resp],
            finish_reason="stop",
            error=None,
            generated_files=[ref],
        )

        self.assertEqual(len(record.assistant_messages), 1)
        dumped = record.assistant_messages[0].content
        self.assertEqual(dumped["parts"], [])
        self.assertNotIn("raw-bytes", json.dumps(dumped))
        self.assertEqual(dumped["metadata"]["files"][0]["url"], "generated/img-only")

        reloaded = load_model_message(dumped)
        self.assertIsInstance(reloaded, ModelResponse)

    def test_strip_binary_parts_sanitizes_tool_return_and_user_prompt(self):
        tool_req = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="mcp_tool",
                    tool_call_id="c1",
                    content={
                        "text": "ok",
                        "nested": [
                            BinaryContent(
                                data=b"\xff\xfe\x89PNG-secret", media_type="image/webp"
                            )
                        ],
                    },
                )
            ]
        )
        dumped_tool = dump_model_message(tool_req)
        self.assertNotIn("secret", json.dumps(dumped_tool))
        self.assertNotIn("//6J", json.dumps(dumped_tool))
        self.assertEqual(
            dumped_tool["parts"][0]["content"],
            {
                "text": "ok",
                "nested": [
                    {"omittedBinary": True, "mediaType": "image/webp", "sizeBytes": 13}
                ],
            },
        )

        user_req = ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        "look",
                        BinaryContent(data=b"raw-pdf", media_type="application/pdf"),
                    ]
                )
            ]
        )
        cleaned = strip_binary_parts(user_req)
        dumped_user = dump_model_message(cleaned)
        self.assertEqual(
            dumped_user["parts"][0]["content"],
            ["look", "[omitted binary: application/pdf]"],
        )

    def test_to_chat_messages_deduplicates_files_across_steps(self):
        now = datetime.now(UTC).replace(tzinfo=None)
        f1 = _file_part("generated/1", "image/png", "a.png", 100)
        f2 = _file_part("generated/2", "application/pdf", "b.pdf", 200)
        step1 = SimpleNamespace(
            id="a1",
            role="assistant",
            run_id="r1",
            seq=1,
            is_forked=False,
            created_at=now,
            run=None,
            content={
                "kind": "response",
                "parts": [{"part_kind": "text", "content": "Step 1"}],
                "metadata": {"files": [f1]},
            },
        )
        step2 = SimpleNamespace(
            id="a1:1",
            role="assistant",
            run_id="r1",
            seq=2,
            is_forked=False,
            created_at=now,
            run=None,
            content={
                "kind": "response",
                "parts": [{"part_kind": "text", "content": "Step 2"}],
                "metadata": {"files": [f1, f2]},
            },
        )

        [ui_msg] = to_chat_messages([step1, step2])
        file_parts = [p for p in ui_msg.parts if p.get("type") == "file"]
        self.assertEqual(file_parts, [f1, f2])


if __name__ == "__main__":
    unittest.main()
