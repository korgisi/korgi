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

import os
import re
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import DocumentUrl, RunContext

from src.deps import RunDeps
from src.tools.retrieve_attachment import (
    _MODEL_TEXT_CHARS,
    _VERBATIM_TEXT_CHARS,
    retrieve_attachment,
)

THREAD = "thread-1"
TXT_PATH = f"uploads/{THREAD}/notes.txt"
PDF_PATH = f"uploads/{THREAD}/report.pdf"
_UNTRUSTED_RE = re.compile(
    r'^<untrusted_data id="([0-9a-f]{8})" source="attachment" label="([^"]+)">\n'
    r"(.*)\n"
    r'</untrusted_data id="\1">$',
    re.DOTALL,
)


def _unwrap_attachment(framed: str | None, expected_path: str) -> str:
    assert framed is not None
    match = _UNTRUSTED_RE.match(framed)
    assert match is not None, f"not framed: {framed!r}"
    assert match.group(2) == expected_path
    return match.group(3)


def _ctx(thread_id: str = THREAD, *, incognito: bool = False) -> RunContext[RunDeps]:
    deps = RunDeps(thread_id=thread_id, resource_id="user-1", incognito=incognito)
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
                "content": _unwrap_attachment(result.content, TXT_PATH),
                "mime_type": result.mime_type,
                "error": result.error,
            },
            {
                "success": True,
                "content": body,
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

        self.assertEqual(_unwrap_attachment(result.content, TXT_PATH), body)

    async def test_utf8_bom_is_stripped(self) -> None:
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value="\ufeffHello".encode("utf-8"))),
        ):
            result = await retrieve_attachment(_ctx(), TXT_PATH, "extract")

        self.assertEqual(_unwrap_attachment(result.content, TXT_PATH), "Hello")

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
            (result.success, _unwrap_attachment(result.content, path), result.mime_type),
            (True, "# Title", "text/markdown"),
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
            (result.success, _unwrap_attachment(result.content, TXT_PATH)),
            (True, "A summary."),
        )
        sent = agent.run.await_args.args[0][1]
        # Inline text, never a URL wrapper.
        self.assertIsInstance(sent, str)
        self.assertEqual(_unwrap_attachment(sent, TXT_PATH), body)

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
        unwrapped = _unwrap_attachment(sent, TXT_PATH)
        self.assertTrue(unwrapped.startswith("y" * 100))
        self.assertIn(f"[truncated: {overflow} more characters]", unwrapped)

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
            (result.success, _unwrap_attachment(result.content, PDF_PATH)),
            (True, "Extracted PDF text."),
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

    async def test_incognito_cannot_read_attachments_from_other_chats(self) -> None:
        other_chat_file = "uploads/other-thread/secret.txt"
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(
                get=AsyncMock(side_effect=AssertionError("ACL must block foreign chat"))
            ),
        ):
            denied = await retrieve_attachment(
                _ctx(thread_id=THREAD, incognito=True), other_chat_file, "extract"
            )
        self.assertEqual(
            (denied.success, denied.error),
            (False, "Access denied: unknown attachment"),
        )

        # Same chat's own attachment remains readable in incognito.
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=_storage(get=AsyncMock(return_value=b"incognito note")),
        ):
            allowed = await retrieve_attachment(
                _ctx(thread_id=THREAD, incognito=True), TXT_PATH, "extract"
            )
        self.assertEqual(
            (allowed.success, _unwrap_attachment(allowed.content, TXT_PATH)),
            (True, "incognito note"),
        )

        # Empty thread_id in incognito cannot fall back to unscoped access.
        empty_storage = _storage(
            get=AsyncMock(side_effect=AssertionError("ACL must block missing thread"))
        )
        with patch(
            "src.tools.retrieve_attachment.get_storage",
            return_value=empty_storage,
        ):
            denied_empty = await retrieve_attachment(
                _ctx(thread_id="", incognito=True), TXT_PATH, "extract"
            )
        self.assertEqual(
            (denied_empty.success, denied_empty.error),
            (False, "Access denied: unknown attachment"),
        )
        empty_storage.get.assert_not_awaited()


class TestErrorScrubbing(unittest.IsolatedAsyncioTestCase):
    async def test_agent_failure_scrubs_presigned_url_and_api_key(self) -> None:
        presigned = (
            "https://s3.example/bucket/report.pdf"
            "?X-Amz-Signature=deadbeef9999&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE"
        )
        agent = MagicMock()
        agent.run = AsyncMock(
            side_effect=RuntimeError(
                f"Cannot fetch {presigned} with key sk-or-v1-secretkey998877665544"
            )
        )
        with (
            patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "sk-or-v1-secretkey998877665544"},
            ),
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(sign=AsyncMock(return_value=presigned)),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=agent,
            ),
        ):
            result = await retrieve_attachment(_ctx(), PDF_PATH, "extract")

        self.assertFalse(result.success)
        assert result.error is not None
        self.assertNotIn("deadbeef9999", result.error)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", result.error)
        self.assertNotIn("sk-or-v1-secretkey998877665544", result.error)
        self.assertIn("[REDACTED]", result.error)

    async def test_presign_failure_scrubs_s3_credentials(self) -> None:
        with (
            patch.dict(
                os.environ,
                {"S3_SECRET_ACCESS_KEY": "s3-super-secret-access-key-value"},
            ),
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(
                    sign=AsyncMock(
                        side_effect=RuntimeError(
                            "Invalid signature for s3-super-secret-access-key-value"
                        )
                    )
                ),
            ),
        ):
            result = await retrieve_attachment(_ctx(), PDF_PATH, "extract")

        self.assertFalse(result.success)
        assert result.error is not None
        self.assertNotIn("s3-super-secret-access-key-value", result.error)
        self.assertIn("[REDACTED]", result.error)


class TestRetrieveAttachmentCountsTowardRunCostLimit(unittest.IsolatedAsyncioTestCase):
    async def test_subagent_cost_triggers_max_cost_stop_in_step_loop(self) -> None:
        import asyncio
        from decimal import Decimal

        from evals.harness.scripted import ScriptedModel, ScriptedTurn
        from pydantic_ai import Agent
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
        from pydantic_ai.usage import RunUsage

        from src.core.run_limits import RunLimits
        from src.domain.chat_run.models import STOP_BUDGET
        from src.workflow.loop import run_step_loop
        from src.workflow.state import WorkflowDeps

        # Retrieval sub-agent reports an OpenRouter cost of $0.06, exceeding
        # the parent run's $0.05 cap.
        subagent_response = ModelResponse(
            parts=[TextPart(content="Extracted summary.")],
            provider_details={"cost": 0.06},
            usage=RunUsage(input_tokens=100, output_tokens=20, requests=1),
        )
        fake_subagent_result = MagicMock()
        fake_subagent_result.output = "Extracted summary."
        fake_subagent_result.usage.return_value = RunUsage(
            input_tokens=100, output_tokens=20, requests=1
        )
        fake_subagent_result.new_messages.return_value = [subagent_response]
        fake_subagent = MagicMock()
        fake_subagent.run = AsyncMock(return_value=fake_subagent_result)

        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="retrieve_attachment",
                            args={
                                "s3_path": PDF_PATH,
                                "instruction": "summarize",
                            },
                            tool_call_id="tc-att-1",
                        )
                    ]
                ),
                # Should never be reached once the sub-agent pushes cost >= $0.05.
                ScriptedTurn(text="Should not run another step"),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(
            model, deps_type=RunDeps, tools=[retrieve_attachment]
        )
        usage_collector: list[dict] = []
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="t1",
            resource_id="u1",
            prompt="Read the file",
            context_instructions="",
            final_text_collector=[],
            usage_collector=usage_collector,
            limits=RunLimits(max_steps=10, max_cost_usd=Decimal("0.05")),
        )

        with (
            patch(
                "src.tools.retrieve_attachment.key_is_readable",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.tools.retrieve_attachment.get_storage",
                return_value=_storage(
                    sign=AsyncMock(return_value="https://s3.example/report.pdf?sig=abc")
                ),
            ),
            patch(
                "src.tools.retrieve_attachment._get_retrieval_agent",
                return_value=fake_subagent,
            ),
        ):
            loop_result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt="Read the file",
                usage_agent_name="chat",
                usage_model_name="openrouter:test/model",
            )

        self.assertEqual(loop_result.stop_reason, STOP_BUDGET)
        retrieval_entries = [
            entry for entry in usage_collector if entry.get("agent") == "retrieve_attachment"
        ]
        self.assertEqual(len(retrieval_entries), 1)
        self.assertAlmostEqual(retrieval_entries[0]["costUsd"], 0.06)


if __name__ == "__main__":
    unittest.main()
