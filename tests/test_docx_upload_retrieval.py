"""Tests for DOCX & text/data upload acceptance and local DOCX extraction."""

from __future__ import annotations

import io
import unittest
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import UploadFile
from pydantic_ai import RunContext
from starlette.datastructures import Headers

from src.api.errors import ApiError
from src.api.services.files import FilesService
from src.core.docx import DocxExtractionError, extract_docx_text
from src.core.mime import DOCX_MIME
from src.core.uploads import ACCEPTED_FILE_TYPES
from src.deps import RunDeps
from src.tools.retrieve_attachment import _VERBATIM_TEXT_CHARS, retrieve_attachment


def _build_docx_bytes(
    *,
    body_xml: str,
    header_xml: str | None = None,
    footer_xml: str | None = None,
    footnotes_xml: str | None = None,
    include_document: bool = True,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        if header_xml is not None:
            zf.writestr("word/header1.xml", header_xml)
        if include_document:
            zf.writestr("word/document.xml", body_xml)
        if footnotes_xml is not None:
            zf.writestr("word/footnotes.xml", footnotes_xml)
        if footer_xml is not None:
            zf.writestr("word/footer1.xml", footer_xml)
    return buf.getvalue()


_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _doc_xml(inner: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{_W}"><w:body>{inner}</w:body></w:document>'


def _upload(name: str, data: bytes, content_type: str) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename=name,
        headers=Headers({"content-type": content_type}),
    )


def _ctx() -> RunContext[RunDeps]:
    return RunContext(
        deps=RunDeps(thread_id="thread-docx", resource_id="user-1"),
        model=MagicMock(),
        usage=MagicMock(),
        prompt="read docx",
        tool_call_id="tc-docx",
    )


class TestUploadsParity(unittest.IsolatedAsyncioTestCase):
    def test_accepted_file_types_include_docx_and_common_data_formats(self) -> None:
        for mime in (
            DOCX_MIME,
            "text/markdown",
            "text/csv",
            "text/tab-separated-values",
            "text/html",
            "application/json",
            "application/xml",
            "application/yaml",
            "application/x-yaml",
        ):
            self.assertIn(mime, ACCEPTED_FILE_TYPES)

    async def test_files_service_accepts_docx_and_octet_stream_extension_fallback(
        self,
    ) -> None:
        storage = MagicMock()
        storage.put = AsyncMock()
        storage.sign = AsyncMock(return_value="https://signed.example/file")

        with (
            patch("src.api.services.files.FileRepository.create", new=AsyncMock()),
            patch("src.api.services.files.get_storage", return_value=storage),
        ):
            uploaded = await FilesService().upload(
                [
                    _upload("memo.docx", b"PK\x03\x04doc", DOCX_MIME),
                    _upload("fallback.docx", b"PK\x03\x04doc", "application/octet-stream"),
                    _upload("data.csv", b"a,b\n1,2\n", "application/octet-stream"),
                    _upload("notes.md", b"# Hi", "text/markdown"),
                    _upload("config.json", b"{}", "application/json"),
                ],
                "user-1",
            )

        self.assertEqual(
            [item.content_type for item in uploaded],
            [DOCX_MIME, DOCX_MIME, "text/csv", "text/markdown", "application/json"],
        )

    async def test_files_service_still_rejects_executables(self) -> None:
        with self.assertRaises(ApiError):
            await FilesService().upload(
                [_upload("bad.exe", b"MZ", "application/x-msdownload")],
                "user-1",
            )


class TestDocxExtractionAndRetrieval(unittest.IsolatedAsyncioTestCase):
    def test_extracts_headers_paragraphs_tables_breaks_and_footers(self) -> None:
        raw = _build_docx_bytes(
            header_xml=f'<w:hdr xmlns:w="{_W}"><w:p><w:r><w:t>Header Title</w:t></w:r></w:p></w:hdr>',
            body_xml=_doc_xml(
                "<w:p><w:r><w:t>First</w:t><w:tab/><w:t>Line</w:t><w:br/><w:t>Second</w:t></w:r></w:p>"
                "<w:tbl>"
                "<w:tr><w:tc><w:p><w:r><w:t>Col A</w:t></w:r></w:p></w:tc>"
                "<w:tc><w:p><w:r><w:t>Col B</w:t></w:r></w:p></w:tc></w:tr>"
                "<w:tr><w:tc><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc>"
                "<w:tc><w:p><w:r><w:t>2</w:t></w:r></w:p></w:tc></w:tr>"
                "</w:tbl>"
            ),
            footnotes_xml=f'<w:footnotes xmlns:w="{_W}"><w:footnote><w:p><w:r><w:t>Note 1</w:t></w:r></w:p></w:footnote></w:footnotes>',
            footer_xml=f'<w:ftr xmlns:w="{_W}"><w:p><w:r><w:t>Footer Page 1</w:t></w:r></w:p></w:ftr>',
        )
        text = extract_docx_text(raw)
        self.assertEqual(
            text,
            "Header Title\n\nFirst\tLine\nSecond\nCol A | Col B\n1 | 2\n\nNote 1\n\nFooter Page 1",
        )

    def test_rejects_corrupt_missing_document_and_oversized_xml(self) -> None:
        with self.assertRaises(DocxExtractionError):
            extract_docx_text(b"not a zip")

        missing_doc = _build_docx_bytes(body_xml="", include_document=False)
        with self.assertRaises(DocxExtractionError):
            extract_docx_text(missing_doc)

        big_doc = _build_docx_bytes(body_xml=_doc_xml(f"<w:p><w:r><w:t>{'x' * 5000}</w:t></w:r></w:p>"))
        with self.assertRaises(DocxExtractionError):
            extract_docx_text(big_doc, max_uncompressed_bytes=512)

    async def test_retrieve_attachment_reads_short_docx_verbatim_without_presign(
        self,
    ) -> None:
        docx_bytes = _build_docx_bytes(
            body_xml=_doc_xml("<w:p><w:r><w:t>Quarterly summary</w:t></w:r></w:p>")
        )
        storage = MagicMock()
        storage.get = AsyncMock(return_value=docx_bytes)
        storage.sign = AsyncMock(side_effect=AssertionError("must not presign docx"))
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=AssertionError("must not call retrieval agent"))

        with (
            patch(
                "src.tools.retrieve_attachment.key_is_readable",
                new=AsyncMock(return_value=True),
            ),
            patch("src.tools.retrieve_attachment.get_storage", return_value=storage),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            res = await retrieve_attachment(
                _ctx(),
                "uploads/thread-docx/report.docx",
                "extract all text",
                mime_type="application/octet-stream",
            )

        self.assertTrue(res.success)
        self.assertEqual(res.mime_type, DOCX_MIME)
        self.assertIn("Quarterly summary", res.content or "")
        self.assertIn('<untrusted_data id="', res.content or "")

    async def test_retrieve_attachment_condenses_long_docx_via_agent(self) -> None:
        long_text = "word " * ((_VERBATIM_TEXT_CHARS // 5) + 500)
        docx_bytes = _build_docx_bytes(
            body_xml=_doc_xml(f"<w:p><w:r><w:t>{long_text}</w:t></w:r></w:p>")
        )
        storage = MagicMock()
        storage.get = AsyncMock(return_value=docx_bytes)
        storage.sign = AsyncMock(side_effect=AssertionError("must not presign docx"))
        agent_result = MagicMock(output="Condensed DOCX summary")
        agent_result.new_messages = MagicMock(return_value=[])
        agent_result.usage = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(return_value=agent_result)

        with (
            patch(
                "src.tools.retrieve_attachment.key_is_readable",
                new=AsyncMock(return_value=True),
            ),
            patch("src.tools.retrieve_attachment.get_storage", return_value=storage),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            res = await retrieve_attachment(
                _ctx(),
                "uploads/thread-docx/long.docx",
                "summarize",
                mime_type=DOCX_MIME,
            )

        self.assertTrue(res.success)
        self.assertIn("Condensed DOCX summary", res.content or "")
        agent.run.assert_awaited_once()

    async def test_retrieve_attachment_returns_failure_for_corrupt_docx(self) -> None:
        storage = MagicMock()
        storage.get = AsyncMock(return_value=b"corrupt")
        with (
            patch(
                "src.tools.retrieve_attachment.key_is_readable",
                new=AsyncMock(return_value=True),
            ),
            patch("src.tools.retrieve_attachment.get_storage", return_value=storage),
        ):
            res = await retrieve_attachment(
                _ctx(),
                "uploads/thread-docx/broken.docx",
                "read it",
                mime_type=DOCX_MIME,
            )
        self.assertFalse(res.success)
        self.assertIn("Invalid DOCX", res.error or "")
