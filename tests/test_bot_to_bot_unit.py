"""Unit tests for bot-to-bot guards, history attribution, UI metadata,
`data-bot-call` SSE events, and `bot_consult_agent` configuration."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace

from unittest.mock import MagicMock, patch

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)

from src.core.ui_messages import run_message_metadata
from src.domain.bot.models import MAX_BOT_CALL_DEPTH
from src.tools.bots import next_bot_call_chain
from src.workflow import bot_consult
from src.workflow.bot_consult import BOT_CONSULT_TOOLS, bot_consult_agent
from src.workflow.events import emit_bot_call
from src.workflow.history import (
    attribute_bot_response,
    dump_model_message,
    rows_to_model_messages,
)


class TestBotCallGuards(unittest.TestCase):
    def test_regular_chat_allows_up_to_max_depth_then_blocks(self) -> None:
        chain, code, _ = next_bot_call_chain(
            caller_bot_id=None, call_chain=(), target_bot_id="b1"
        )
        self.assertEqual((chain, code), (("b1",), None))

        chain, code, _ = next_bot_call_chain(
            caller_bot_id="b1", call_chain=chain, target_bot_id="b2"
        )
        self.assertEqual((chain, code), (("b1", "b2"), None))

        chain, code, _ = next_bot_call_chain(
            caller_bot_id="b2", call_chain=chain, target_bot_id="b3"
        )
        self.assertEqual((chain, code), (("b1", "b2", "b3"), None))
        self.assertEqual(len(chain), MAX_BOT_CALL_DEPTH)

        blocked, code, msg = next_bot_call_chain(
            caller_bot_id="b3", call_chain=chain, target_bot_id="b4"
        )
        self.assertIsNone(blocked)
        self.assertEqual(code, "max_bot_call_depth_exceeded")
        self.assertIn(str(MAX_BOT_CALL_DEPTH), msg or "")

    def test_self_call_and_cycles_are_rejected(self) -> None:
        blocked, code, _ = next_bot_call_chain(
            caller_bot_id="b1", call_chain=(), target_bot_id="b1"
        )
        self.assertIsNone(blocked)
        self.assertEqual(code, "self_call_not_allowed")

        chain, code, _ = next_bot_call_chain(
            caller_bot_id="b1", call_chain=(), target_bot_id="b2"
        )
        self.assertEqual((chain, code), (("b1", "b2"), None))

        blocked, code, _ = next_bot_call_chain(
            caller_bot_id="b2", call_chain=chain, target_bot_id="b1"
        )
        self.assertIsNone(blocked)
        self.assertEqual(code, "bot_call_cycle")


class TestHistoryBotAttribution(unittest.TestCase):
    def test_prefixes_only_other_bots_and_does_not_double_prefix(self) -> None:
        msg = ModelResponse(
            parts=[
                ToolCallPart(tool_name="calculate", args={"expression": "1+1"}, tool_call_id="c1"),
                TextPart(content="Hello from Researcher."),
            ]
        )
        attributed = attribute_bot_response(msg, "Researcher")
        self.assertEqual(
            attributed.parts[1].content, "[Bot: Researcher]: Hello from Researcher."
        )
        # Idempotent: applying again does not double-prefix.
        twice = attribute_bot_response(attributed, "Researcher")
        self.assertEqual(
            twice.parts[1].content, "[Bot: Researcher]: Hello from Researcher."
        )

    def test_rows_to_model_messages_distinguishes_self_peer_and_regular(self) -> None:
        bot_a = SimpleNamespace(id="bot-a", name="Researcher")
        bot_b = SimpleNamespace(id="bot-b", name="Critic")
        rows = [
            SimpleNamespace(
                content=dump_model_message(
                    ModelRequest(parts=[UserPromptPart(content="Debate Rust")])
                ),
                run=SimpleNamespace(bot_id=None, bot=None),
            ),
            SimpleNamespace(
                content=dump_model_message(
                    ModelResponse(parts=[TextPart(content="Regular intro.")])
                ),
                run=SimpleNamespace(bot_id=None, bot=None),
            ),
            SimpleNamespace(
                content=dump_model_message(
                    ModelResponse(parts=[TextPart(content="Rust prevents memory bugs.")])
                ),
                run=SimpleNamespace(bot_id="bot-a", bot=bot_a),
            ),
            SimpleNamespace(
                content=dump_model_message(
                    ModelResponse(parts=[TextPart(content="Compile times are slower.")])
                ),
                run=SimpleNamespace(bot_id="bot-b", bot=bot_b),
            ),
        ]

        # From Critic's perspective: Researcher is prefixed, Critic's own turn is not.
        for_critic = rows_to_model_messages(
            rows, speaker_bot_id="bot-b", attribute_other_bots=True
        )
        self.assertEqual(for_critic[1].parts[0].content, "Regular intro.")
        self.assertEqual(
            for_critic[2].parts[0].content,
            "[Bot: Researcher]: Rust prevents memory bugs.",
        )
        self.assertEqual(for_critic[3].parts[0].content, "Compile times are slower.")

        # From regular Korgi's perspective: both bots are prefixed.
        for_regular = rows_to_model_messages(
            rows, speaker_bot_id=None, attribute_other_bots=True
        )
        self.assertEqual(for_regular[1].parts[0].content, "Regular intro.")
        self.assertEqual(
            for_regular[2].parts[0].content,
            "[Bot: Researcher]: Rust prevents memory bugs.",
        )
        self.assertEqual(
            for_regular[3].parts[0].content,
            "[Bot: Critic]: Compile times are slower.",
        )


class TestUiMetadataAndEvents(unittest.TestCase):
    def test_run_message_metadata_includes_bot_fields_when_present(self) -> None:
        base_run = SimpleNamespace(
            status="completed",
            model="openrouter:anthropic/claude-sonnet-4",
            input_tokens=10,
            output_tokens=20,
            cache_read_tokens=0,
            cache_write_tokens=0,
            total_tokens=30,
            stop_reason="end_turn",
            provider_cost_usd=None,
            bot_id=None,
            bot=None,
        )
        regular_meta = run_message_metadata(base_run)
        self.assertNotIn("botId", regular_meta)
        self.assertNotIn("botName", regular_meta)
        self.assertNotIn("botAvatar", regular_meta)

        bot_run = SimpleNamespace(
            **{
                **base_run.__dict__,
                "bot_id": "bot-coder",
                "bot": SimpleNamespace(id="bot-coder", name="Coder", avatar="💻"),
            }
        )
        bot_meta = run_message_metadata(bot_run)
        self.assertEqual(bot_meta["botId"], "bot-coder")
        self.assertEqual(bot_meta["botName"], "Coder")
        self.assertEqual(bot_meta["botAvatar"], "💻")

    def test_emit_bot_call_payload_shape(self) -> None:
        async def _run() -> dict:
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            await emit_bot_call(
                queue,
                run_id="child-1",
                parent_run_id="parent-1",
                bot_id="bot-coder",
                bot_name="Coder",
                bot_avatar="💻",
                prompt="Review this PR",
                status="completed",
                answer="Looks clean.",
                stop_reason="end_turn",
            )
            return json.loads(await queue.get())

        payload = asyncio.run(_run())
        self.assertEqual(payload["type"], "data-bot-call")
        self.assertEqual(payload["id"], "child-1")
        self.assertEqual(
            payload["data"],
            {
                "id": "child-1",
                "runId": "child-1",
                "parentRunId": "parent-1",
                "botId": "bot-coder",
                "botName": "Coder",
                "botAvatar": "💻",
                "prompt": "Review this PR",
                "status": "completed",
                "answer": "Looks clean.",
                "stopReason": "end_turn",
            },
        )

    def test_bot_consult_agent_toolset(self) -> None:
        tool_names = {fn.__name__ for fn in BOT_CONSULT_TOOLS}
        self.assertEqual(
            tool_names,
            {
                "calculate",
                "get_current_datetime",
                "generic_http_fetch",
                "read_tool_output",
                "retrieve_attachment",
                "memory",
                "search_chats",
                "artifact_create",
                "artifact_update",
                "artifact_read",
                "list_bots",
                "ask_bot",
                "ask_parent",
                "mcp_search_tools",
                "mcp_call_tool",
            },
        )
        self.assertNotIn("question", tool_names)
        self.assertNotIn("hand_off_to_bot", tool_names)
        self.assertNotIn("task", tool_names)
        captured: dict[str, object] = {}

        def fake_agent(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return MagicMock(name=kwargs.get("name"))

        previous = bot_consult._bot_consult_agent_singleton
        bot_consult._bot_consult_agent_singleton = None
        try:
            with patch("src.workflow.bot_consult.Agent", side_effect=fake_agent):
                bot_consult_agent()
        finally:
            bot_consult._bot_consult_agent_singleton = previous
        self.assertEqual(captured["kwargs"]["name"], "bot_consult")
        self.assertEqual(
            {fn.__name__ for fn in captured["kwargs"]["tools"]},
            tool_names,
        )
