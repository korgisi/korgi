"""Tests for the generated-file tool/sidecar contract and `create_file` tool."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai.tools import RunContext

from src.core.generated_files import (
    GeneratedFileInput,
    GeneratedFileRef,
    GeneratedFileToolResult,
    persist_generated_file_for_run,
    persist_generated_files_batch,
)
from src.core.mime import DOCX_MIME, XLSX_MIME
from src.deps import RunDeps
from src.tools.create_file import create_file
from src.workflow.payloads import extract_generated_files


class _FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str, str | None]] = {}

    async def put(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        self.objects[key] = (data, content_type, content_disposition)


def _ctx() -> tuple[RunContext[RunDeps], asyncio.Queue[str | None], list[GeneratedFileRef]]:
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    collector: list[GeneratedFileRef] = []
    deps = RunDeps(
        thread_id="chat-42",
        resource_id="user-42",
        run_id="run-42",
        event_queue=queue,
        generated_files_collector=collector,
    )
    ctx = RunContext(
        deps=deps,
        model=MagicMock(),
        usage=MagicMock(),
        prompt="export",
        tool_call_id="tc-42",
    )
    return ctx, queue, collector


def _drain_file_events(queue: asyncio.Queue[str | None]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        raw = queue.get_nowait()
        if raw is None:
            continue
        parsed = json.loads(raw)
        if parsed.get("type") == "data-file":
            events.append(parsed["data"])
    return events


class TestGeneratedFileContractAndCreateFile(unittest.IsolatedAsyncioTestCase):
    def test_to_tool_output_and_extract_generated_files_recognize_media_type(self) -> None:
        ref = GeneratedFileRef(
            s3_key="generated/abc-123",
            filename="report.pdf",
            media_type="application/pdf",
            size_bytes=512,
        )
        tool_out = ref.to_tool_output()
        self.assertEqual(
            tool_out,
            {
                "success": True,
                "s3_path": "generated/abc-123",
                "filename": "report.pdf",
                "media_type": "application/pdf",
                "size_bytes": 512,
            },
        )
        result = GeneratedFileToolResult.from_ref(ref)
        self.assertEqual(result.model_dump(exclude_none=True), tool_out)

        extracted = extract_generated_files([{"toolName": "create_file", "output": tool_out}])
        self.assertEqual(
            extracted,
            [
                {
                    "url": "generated/abc-123",
                    "mediaType": "application/pdf",
                    "filename": "report.pdf",
                    "sizeBytes": 512,
                }
            ],
        )

    async def test_persist_for_run_and_batch_for_arbitrary_sidecar_outputs(self) -> None:
        storage = _FakeStorage()
        ctx, queue, collector = _ctx()
        items = [
            GeneratedFileInput(data=b"%PDF-1.7", filename="summary.pdf", media_type="application/pdf"),
            GeneratedFileInput(data=b"PK\x03\x04docx", filename="memo.docx", media_type=DOCX_MIME),
            GeneratedFileInput(data=b"PK\x03\x04xlsx", filename="budget.xlsx", media_type=XLSX_MIME),
            GeneratedFileInput(data=b"PK\x03\x04zip", filename="bundle.zip", media_type="application/zip"),
        ]
        with (
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(side_effect=["r1", "r2", "r3", "r4", "r5"]),
            ),
            patch(
                "src.core.generated_files.FileRepository.attach",
                new=AsyncMock(),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            single = await persist_generated_file_for_run(
                ctx.deps,
                data=b"a,b\n1,2\n",
                filename="single.csv",
                media_type="text/csv",
            )
            refs = await persist_generated_files_batch(ctx.deps, items)

        self.assertEqual(single.media_type, "text/csv")
        self.assertEqual(len(refs), 4)
        self.assertEqual(len(collector), 5)
        self.assertEqual(
            [r.filename for r in collector],
            ["single.csv", "summary.pdf", "memo.docx", "budget.xlsx", "bundle.zip"],
        )
        self.assertEqual(len(_drain_file_events(queue)), 10)

    async def test_create_file_infers_media_type_and_persists_common_formats(self) -> None:
        cases = [
            ("metrics.csv", "k,v\na,1\n", "text/csv"),
            ("notes.md", "# Title\n\nBody", "text/markdown"),
            ("data.json", '{"ok": true}', "application/json"),
            ("page.html", "<h1>Hello</h1>", "text/html"),
        ]
        for filename, content, expected_mime in cases:
            with self.subTest(filename=filename):
                storage = _FakeStorage()
                ctx, queue, collector = _ctx()
                with (
                    patch(
                        "src.core.generated_files.FileRepository.create",
                        new=AsyncMock(return_value="row-1"),
                    ),
                    patch(
                        "src.core.generated_files.FileRepository.attach",
                        new=AsyncMock(),
                    ),
                    patch("src.core.generated_files.get_storage", return_value=storage),
                ):
                    res = await create_file(ctx, filename=filename, content=content)

                self.assertTrue(res.success)
                self.assertEqual(res.filename, filename)
                self.assertEqual(res.media_type, expected_mime)
                self.assertEqual(res.size_bytes, len(content.encode("utf-8")))
                assert res.s3_path is not None
                self.assertTrue(res.s3_path.startswith("generated/"))
                self.assertEqual(storage.objects[res.s3_path][0], content.encode("utf-8"))
                self.assertEqual(len(collector), 1)
                self.assertEqual(
                    [e["status"] for e in _drain_file_events(queue)],
                    ["transferring", "done"],
                )

    async def test_create_file_handles_blank_filename_and_size_limit(self) -> None:
        ctx, queue, collector = _ctx()
        blank_res = await create_file(ctx, filename="   ", content="hello")
        self.assertFalse(blank_res.success)
        self.assertIn("empty", blank_res.error or "")
        self.assertEqual(collector, [])

        storage = _FakeStorage()
        with (
            patch(
                "src.core.generated_files.get_max_generated_file_bytes",
                return_value=5,
            ),
            patch(
                "src.core.generated_files.FileRepository.create",
                new=AsyncMock(side_effect=AssertionError("must not create row")),
            ),
            patch("src.core.generated_files.get_storage", return_value=storage),
        ):
            big_res = await create_file(ctx, filename="big.txt", content="0123456789")

        self.assertFalse(big_res.success)
        self.assertIn("exceeds maximum size", big_res.error or "")
        self.assertEqual(collector, [])
        self.assertEqual(
            [e["status"] for e in _drain_file_events(queue)],
            ["transferring", "error"],
        )
