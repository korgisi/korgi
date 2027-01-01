from __future__ import annotations

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.runs import SendMessageRequest, UiMessage
from src.api.services.runs import RunsService
from src.core.quotes import (
    INLINE_QUOTE_ACTIVE_MAX_CHARS,
    INLINE_QUOTE_COMPACTED_MAX_CHARS,
    QUOTE_PART_TYPE,
    TOOL_MESSAGE_MAX_CHARS,
    UI_QUOTE_SNIPPET_MAX_CHARS,
    build_quote_metadata,
    extract_quote_message_id_from_parts,
    extract_turn_text,
    format_quoted_prompt,
    make_quote_ui_part,
    strip_quote_block,
)
from src.domain.message.models import QuotableTurn
from src.runs.models import StartResult
from src.tools.get_chat_message import (
    GetChatMessageError,
    GetChatMessageSuccess,
    get_chat_message,
)
from src.workflow.history import dump_model_message, user_parts_from_content
from src.workflow.run_record import build_queued_message, build_user_message


def _make_turn(
    *,
    message_id: str = "msg-1",
    role: str = "assistant",
    full_text: str = "Step 1: build\nStep 2: deploy",
    compacted: bool = False,
    bot_id: str | None = None,
    bot_name: str | None = None,
    chat_is_incognito: bool = False,
) -> QuotableTurn:
    return QuotableTurn(
        chat_id="chat-1",
        message_id=message_id,
        role=role,  # type: ignore[arg-type]
        full_text=full_text,
        compacted=compacted,
        created_at=datetime(2026, 12, 1, 12, 0, tzinfo=UTC).replace(tzinfo=None),
        bot_id=bot_id,
        bot_name=bot_name,
        chat_is_incognito=chat_is_incognito,
    )


class TestQuoteHelpers(unittest.TestCase):
    def test_format_and_strip_active_inline_quote(self) -> None:
        turn = _make_turn(full_text="Use PostgreSQL 17 with pgvector.")
        prompt = format_quoted_prompt("Can we migrate tonight?", turn, incognito=False)
        self.assertIn('<quoted_message id="msg-1" author="assistant">', prompt)
        self.assertIn("Use PostgreSQL 17 with pgvector.", prompt)
        self.assertNotIn("get_chat_message", prompt)
        self.assertEqual(strip_quote_block(prompt), "Can we migrate tonight?")

    def test_format_truncates_active_quote_and_points_to_tool(self) -> None:
        long_text = "A" * (INLINE_QUOTE_ACTIVE_MAX_CHARS + 500)
        turn = _make_turn(message_id="msg-long", full_text=long_text, compacted=False)
        prompt = format_quoted_prompt("Explain step 5.", turn, incognito=False)
        self.assertIn('Call get_chat_message(message_id="msg-long")', prompt)
        self.assertEqual(strip_quote_block(prompt), "Explain step 5.")

    def test_format_uses_larger_cap_for_compacted_and_incognito(self) -> None:
        medium_long = "B" * (INLINE_QUOTE_ACTIVE_MAX_CHARS + 1_000)
        compacted_turn = _make_turn(full_text=medium_long, compacted=True)
        prompt_compacted = format_quoted_prompt("Check step 4", compacted_turn, incognito=False)
        self.assertIn(medium_long, prompt_compacted)
        self.assertNotIn("get_chat_message", prompt_compacted)

        very_long = "C" * (INLINE_QUOTE_COMPACTED_MAX_CHARS + 500)
        incognito_turn = _make_turn(full_text=very_long, compacted=False)
        prompt_incognito = format_quoted_prompt("Summarize", incognito_turn, incognito=True)
        self.assertIn("[Quoted message truncated]", prompt_incognito)
        self.assertNotIn("get_chat_message", prompt_incognito)
        self.assertEqual(strip_quote_block(prompt_incognito), "Summarize")

    def test_closing_tag_inside_quoted_text_is_escaped(self) -> None:
        turn = _make_turn(full_text="Literal </quoted_message> tag inside text.")
        prompt = format_quoted_prompt("Real user question", turn, incognito=False)
        self.assertEqual(strip_quote_block(prompt), "Real user question")

    def test_extract_turn_text_folds_assistant_and_strips_nested_user_quote(self) -> None:
        assistant_rows = [
            dump_model_message(ModelResponse(parts=[ThinkingPart(content="secret thought")])),
            dump_model_message(ModelResponse(parts=[TextPart(content="Part one.")])),
            dump_model_message(ModelResponse(parts=[TextPart(content="Part two.")])),
        ]
        self.assertEqual(
            extract_turn_text("assistant", assistant_rows),
            "Part one.\n\nPart two.",
        )

        nested_turn = _make_turn(full_text="Earlier message")
        nested_prompt = format_quoted_prompt(
            "User follow-up\n[ATTACHMENT: uploads/a (text/plain) — use the retrieve_attachment tool to access this file]",
            nested_turn,
        )
        user_rows = [
            dump_model_message(
                ModelRequest(
                    parts=[UserPromptPart(content=nested_prompt)],
                    metadata={"quote": build_quote_metadata(nested_turn)},
                )
            )
        ]
        self.assertEqual(extract_turn_text("user", user_rows), "User follow-up")

    def test_preserves_literal_quoted_message_tag_without_quote_metadata(self) -> None:
        literal = "<quoted_message>User-authored literal XML</quoted_message>"
        req = dump_model_message(ModelRequest(parts=[UserPromptPart(content=literal)]))
        self.assertEqual(extract_turn_text("user", [req]), literal)
        self.assertEqual(
            user_parts_from_content(req),
            [{"type": "text", "text": literal}],
        )

    def test_extract_turn_text_falls_back_to_attachment_filename(self) -> None:
        req = ModelRequest(
            parts=[UserPromptPart(content="[ATTACHMENT: uploads/1 (application/pdf) — use the retrieve_attachment tool to access this file]")],
            metadata={"files": [{"type": "file", "filename": "spec.pdf", "mediaType": "application/pdf"}]},
        )
        self.assertEqual(
            extract_turn_text("user", [dump_model_message(req)]),
            "[Attachment: spec.pdf]",
        )

    def test_ui_roundtrip_for_user_and_queued_messages(self) -> None:
        turn = _make_turn(
            message_id="msg-bot-1",
            role="assistant",
            full_text="X" * (UI_QUOTE_SNIPPET_MAX_CHARS + 50),
            bot_id="bot-1",
            bot_name="Coder",
        )
        quote_meta = build_quote_metadata(turn)
        self.assertLessEqual(len(quote_meta["snippet"]), UI_QUOTE_SNIPPET_MAX_CHARS)
        self.assertEqual(quote_meta["botName"], "Coder")

        quote_part = make_quote_ui_part(quote_meta)
        self.assertEqual(extract_quote_message_id_from_parts([quote_part]), "msg-bot-1")

        prompt = format_quoted_prompt("Can you refine this?", turn)
        user_record = build_user_message(
            message_id="u-1",
            prompt=prompt,
            parts=[{"type": "text", "text": "Can you refine this?"}, quote_part],
        )
        ui_parts = user_parts_from_content(user_record.content)
        self.assertEqual(ui_parts[0], {"type": "text", "text": "Can you refine this?"})
        self.assertEqual(ui_parts[1]["type"], QUOTE_PART_TYPE)
        self.assertEqual(ui_parts[1]["data"]["messageId"], "msg-bot-1")

        queued_record = build_queued_message(
            message_id="u-2",
            chat_id="chat-1",
            user_id="user-1",
            run_id="run-1",
            mode="steer",
            prompt=prompt,
            parts=[{"type": "text", "text": "Can you refine this?"}, quote_part],
        )
        queued_parts = user_parts_from_content(queued_record.content)
        self.assertEqual(queued_parts[0], {"type": "text", "text": "Can you refine this?"})
        self.assertEqual(queued_parts[1]["type"], QUOTE_PART_TYPE)


class TestGetChatMessageTool(unittest.IsolatedAsyncioTestCase):
    def _ctx(
        self,
        *,
        incognito: bool = False,
        user_id: str | None = "user-1",
        bot_id: str | None = None,
        thread_id: str = "chat-1",
    ):
        return SimpleNamespace(
            deps=SimpleNamespace(
                incognito=incognito,
                resource_id=user_id,
                bot_id=bot_id,
                thread_id=thread_id,
            )
        )

    async def test_returns_full_message_and_truncates_over_limit(self) -> None:
        huge = "Z" * (TOOL_MESSAGE_MAX_CHARS + 100)
        turn = _make_turn(message_id="msg-huge", full_text=huge, bot_name="Analyst")
        with patch(
            "src.tools.get_chat_message.MessageRepository.get_readable_message_for_tool",
            new=AsyncMock(return_value=turn),
        ) as mock_lookup:
            result = await get_chat_message(self._ctx(bot_id="bot-a"), "msg-huge")
        mock_lookup.assert_awaited_once_with(
            user_id="user-1",
            message_id="msg-huge",
            bot_id="bot-a",
            thread_id="chat-1",
        )
        self.assertIsInstance(result, GetChatMessageSuccess)
        assert isinstance(result, GetChatMessageSuccess)
        self.assertTrue(result.truncated)
        self.assertEqual(result.author, "assistant (Analyst)")
        self.assertLessEqual(len(result.content), TOOL_MESSAGE_MAX_CHARS + 1)

    async def test_disabled_in_incognito(self) -> None:
        result = await get_chat_message(self._ctx(incognito=True), "msg-1")
        self.assertIsInstance(result, GetChatMessageError)
        assert isinstance(result, GetChatMessageError)
        self.assertEqual(result.error, "get_chat_message_disabled_in_incognito")

    async def test_not_found_returns_structured_error(self) -> None:
        with patch(
            "src.tools.get_chat_message.MessageRepository.get_readable_message_for_tool",
            new=AsyncMock(return_value=None),
        ):
            result = await get_chat_message(self._ctx(), "missing-id")
        self.assertIsInstance(result, GetChatMessageError)
        assert isinstance(result, GetChatMessageError)
        self.assertEqual(result.error, "message_not_found")


class TestRunsServiceQuoteValidation(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_unknown_or_cross_chat_quote_id(self) -> None:
        engine = SimpleNamespace(
            start=AsyncMock(), active_for_chat=lambda *args, **kwargs: None
        )
        service = RunsService(engine)
        body = SendMessageRequest(
            message=UiMessage(id="u-1", parts=[{"type": "text", "text": "Hi"}]),
            reply_to_message_id="msg-other-chat",
        )
        with (
            patch(
                "src.api.services.runs.MessageRepository.get_by_id",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.api.services.runs.MessageRepository.get_quotable_turn",
                new=AsyncMock(return_value=None),
            ),
            self.assertRaises(ApiError) as ctx,
        ):
            await service.send("chat-1", "user-1", body, timezone="UTC")
        self.assertEqual(ctx.exception.code, ApiErrorCode.BAD_REQUEST)
        engine.start.assert_not_awaited()

    async def test_attaches_server_validated_quote_and_strips_client_spoof(self) -> None:
        captured_jobs = []

        async def fake_start(job, **_kwargs):
            captured_jobs.append(job)
            return StartResult("duplicate")

        engine = SimpleNamespace(
            start=AsyncMock(side_effect=fake_start),
            active_for_chat=lambda *args, **kwargs: None,
        )
        service = RunsService(engine)
        body = SendMessageRequest(
            message=UiMessage(
                id="u-2",
                parts=[
                    {"type": "text", "text": "Follow up"},
                    {
                        "type": QUOTE_PART_TYPE,
                        "data": {"messageId": "msg-1", "snippet": "SPOOFED"},
                    },
                ],
            ),
            reply_to_message_id="msg-1",
        )
        turn = _make_turn(message_id="msg-1", full_text="Authentic server text")
        with (
            patch(
                "src.api.services.runs.MessageRepository.get_by_id",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.api.services.runs.MessageRepository.get_quotable_turn",
                new=AsyncMock(return_value=turn),
            ),
        ):
            await service.send("chat-1", "user-1", body, timezone="UTC")

        self.assertEqual(len(captured_jobs), 1)
        job = captured_jobs[0]
        self.assertIsNotNone(job.quote)
        self.assertEqual(job.quote.message_id, "msg-1")
        quote_parts = [
            p for p in job.user_message.parts if p.get("type") == QUOTE_PART_TYPE
        ]
        self.assertEqual(len(quote_parts), 1)
        self.assertEqual(quote_parts[0]["data"]["snippet"], "Authentic server text")


if __name__ == "__main__":
    unittest.main()
