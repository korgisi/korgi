"""Tests for `retrieve_attachment`, with an emphasis on the text path.

The bug this file exists to prevent: a plain `.txt` attachment used to be
wrapped in a `DocumentUrl`, which hands the model provider a presigned S3
URL to fetch *server-side*. Google refused it —

    "Cannot fetch content from the provided URL ... Vertex AI respects
     robots.txt rules ... URL_ERROR-ERROR_NOT_FOUND"  -> 403

— so reading a text file failed for reasons entirely unrelated to the file.
Text is now read by us, decoded by us, and (when short) returned without a
model call at all. The tests below pin all three of those properties, plus
the tool's overriding contract: it never raises.
"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import DocumentUrl, RunContext

from src.core.untrusted import frame_untrusted_text
from src.deps import RunDeps
from src.tools.retrieve_attachment import (
    _MODEL_TEXT_CHARS,
    _VERBATIM_TEXT_CHARS,
    retrieve_attachment,
)

THREAD = "thread-1"
TXT_PATH = f"uploads/{THREAD}/notes.txt"
PDF_PATH = f"uploads/{THREAD}/report.pdf"


def _ctx(thread_id: str = THREAD) -> RunContext[RunDeps]:
    deps = RunDeps(thread_id=thread_id, resource_id="user-1")
    return RunContext(
        deps=deps,
        model=MagicMock(),
        usage=MagicMock(),
        prompt="test",
        tool_call_id="call-1",
    )


def _storage(get=None, sign=None) -> MagicMock:
    storage = MagicMock()
    storage.get = get or AsyncMock(side_effect=AssertionError("unexpected read"))
    storage.sign = sign or AsyncMock(side_effect=AssertionError("unexpected sign"))
    return storage


def _agent_returning(output: str) -> MagicMock:
    agent = MagicMock()
    agent.run = AsyncMock(return_value=MagicMock(output=output))
    return agent

from file_rows import prefix_file_rows


def setUpModule():
    global _create_file_row, _stop_file_rows
    _create_file_row, _stop_file_rows = prefix_file_rows()


def tearDownModule():
    _stop_file_rows()


class TestTextAttachments(unittest.IsolatedAsyncioTestCase):
    async def test_small_text_returned_verbatim_without_model_or_presign(
        self,
    ) -> None:
        """The whole point: no URL is minted and no model is billed."""
        body = "Line one\nLine two\n"
        agent = _agent_returning("should not be used")

        with (
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(get=AsyncMock(return_value=body.encode("utf-8")), sign=AsyncMock(side_effect=AssertionError("must not presign text"))),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            ctx = _ctx()
            result = await retrieve_attachment(ctx, TXT_PATH, "extract all text")

        self.assertEqual(
            {
                "success": result.success,
                "content": result.content,
                "mime_type": result.mime_type,
                "error": result.error,
            },
            {
                "success": True,
                "content": frame_untrusted_text(
                    body, source="attachment", label=TXT_PATH
                ),
                "mime_type": "text/plain",
                "error": None,
            },
        )
        agent.run.assert_not_awaited()
        self.assertEqual(ctx.deps.usage_collector, [])

    async def test_cp1252_text_is_decoded_not_mangled(self) -> None:
        """Legacy Windows `.txt` files are often cp1252; UTF-8 would raise."""
        body = "Müller & Søn — café report"

        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value=body.encode("cp1252"))),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "extract")

        self.assertEqual(
            result.content,
            frame_untrusted_text(body, source="attachment", label=TXT_PATH),
        )

    async def test_utf8_bom_is_stripped(self) -> None:
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value="\ufeffHello".encode("utf-8"))),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "extract")

        self.assertEqual(
            result.content,
            frame_untrusted_text("Hello", source="attachment", label=TXT_PATH),
        )

    async def test_markdown_extension_takes_the_text_path(self) -> None:
        """`mimetypes` returns None for `.md`; without the extension table
        it fell through to octet-stream and `DocumentUrl` rejected it."""
        path = f"uploads/{THREAD}/readme.md"

        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value=b"# Title")),
        ):
            result = await retrieve_attachment(_ctx(), path, "extract")

        self.assertEqual(
            (result.success, result.content, result.mime_type),
            (
                True,
                frame_untrusted_text("# Title", source="attachment", label=path),
                "text/markdown",
            ),
        )

    async def test_large_text_is_condensed_by_the_agent_as_inline_text(self) -> None:
        body = "x" * (_VERBATIM_TEXT_CHARS + 1)
        agent = _agent_returning("A summary.")

        with (
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(get=AsyncMock(return_value=body.encode("utf-8")), sign=AsyncMock(side_effect=AssertionError("must not presign text"))),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "summarize")

        self.assertEqual(
            (result.success, result.content),
            (
                True,
                frame_untrusted_text("A summary.", source="attachment", label=TXT_PATH),
            ),
        )
        sent = agent.run.await_args.args[0][1]
        # Inline text, never a URL wrapper.
        self.assertIsInstance(sent, str)
        self.assertEqual(
            sent,
            frame_untrusted_text(body, source="attachment", label=TXT_PATH),
        )

    async def test_oversized_text_is_truncated_with_a_visible_notice(self) -> None:
        overflow = 10
        body = "y" * (_MODEL_TEXT_CHARS + overflow)
        agent = _agent_returning("Summary.")

        with (
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(get=AsyncMock(return_value=body.encode("utf-8"))),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            await retrieve_attachment(_ctx(), TXT_PATH, "summarize")

        sent = agent.run.await_args.args[0][1]
        self.assertIn(f'<untrusted_data source="attachment" label="{TXT_PATH}">\n' + "y" * 100, sent)
        self.assertIn(f"[truncated: {overflow} more characters]", sent)
        self.assertTrue(sent.endswith("\n</untrusted_data>"))

    async def test_empty_text_file_reports_no_content_rather_than_success(
        self,
    ) -> None:
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value=b"   \n  ")),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "extract")

        self.assertEqual(
            (result.success, result.content, result.error),
            (False, None, "Extraction returned no content"),
        )

    async def test_s3_read_failure_returns_a_result_and_does_not_raise(self) -> None:
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(side_effect=ValueError("object too large"))),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "extract")

        self.assertEqual(
            (result.success, result.content, result.error),
            (False, None, "object too large"),
        )


class TestBinaryAttachmentsStillUseUrls(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_is_presigned_and_wrapped_as_a_document_url(self) -> None:
        agent = _agent_returning("Extracted PDF text.")

        with (
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(get=AsyncMock(side_effect=AssertionError("binary must not be read")), sign=AsyncMock(return_value="https://s3.example/report.pdf?sig=abc")),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            result = await retrieve_attachment(_ctx(), PDF_PATH, "extract")

        self.assertEqual(
            (result.success, result.content),
            (
                True,
                frame_untrusted_text(
                    "Extracted PDF text.", source="attachment", label=PDF_PATH
                ),
            ),
        )
        sent = agent.run.await_args.args[0][1]
        self.assertIsInstance(sent, DocumentUrl)
        self.assertEqual(sent.url, "https://s3.example/report.pdf?sig=abc")


class TestAccessControlUnchanged(unittest.IsolatedAsyncioTestCase):
    async def test_text_path_does_not_bypass_the_thread_acl(self) -> None:
        """The text branch runs after the ACL checks — prove it stays there."""
        foreign = "uploads/unregistered/secrets.txt"

        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(side_effect=AssertionError("ACL must run first"))),
        ):
            result = await retrieve_attachment(_ctx(), foreign, "extract")

        self.assertEqual(
            (result.success, result.error),
            (False, "Access denied: unknown attachment"),
        )


if __name__ == "__main__":
    unittest.main()
