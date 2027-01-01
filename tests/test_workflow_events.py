"""
Unit tests for `src.workflow.events` — the pure helpers the graph nodes use
to shape SSE payloads and normalise pydantic_ai tool-call data.

Each test is written as INPUT → OUTPUT: we construct a concrete input (a
queue, a fact list, a `ToolReturnPart`, …), run the helper once, and assert
on the exact resulting value / enqueued JSON string.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock

from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from src.workflow.events import (
    emit_data,
    jsonable_tool_args,
    jsonable_tool_output,
    step_marker,
    stream_tool_events,
)


def _drain(queue: asyncio.Queue) -> list[dict]:
    """Pull everything currently on an asyncio.Queue and JSON-decode it."""
    out: list[dict] = []
    while not queue.empty():
        out.append(json.loads(queue.get_nowait()))
    return out


class TestEmitData(unittest.IsolatedAsyncioTestCase):
    async def test_envelope_shape(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        await emit_data(queue, "plan", {"markdown": "- do a thing"})

        events = _drain(queue)
        self.assertEqual(
            events,
            [{"type": "data-plan", "data": {"markdown": "- do a thing"}}],
        )

    async def test_empty_data_still_produces_event(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        await emit_data(queue, "ping", {})

        events = _drain(queue)
        self.assertEqual(events, [{"type": "data-ping", "data": {}}])

    async def test_blocks_when_queue_is_full(self) -> None:
        """A bounded queue must backpressure the producer (see runner.EVENT_QUEUE_MAXSIZE)."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        await emit_data(queue, "first", {})

        with self.assertRaises(asyncio.TimeoutError):
            # Second put should block because the queue is full.
            await asyncio.wait_for(emit_data(queue, "second", {}), timeout=0.05)


class TestStepMarker(unittest.IsolatedAsyncioTestCase):
    async def test_emits_start_and_end_around_block(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        async with step_marker(queue, "executor"):
            pass

        events = _drain(queue)
        self.assertEqual(
            events,
            [
                {
                    "type": "data-step",
                    "data": {"step": "executor", "status": "start"},
                },
                {
                    "type": "data-step",
                    "data": {"step": "executor", "status": "end"},
                },
            ],
        )

    async def test_emits_end_even_when_block_raises(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        with self.assertRaises(RuntimeError):
            async with step_marker(queue, "chat"):
                raise RuntimeError("boom")

        events = _drain(queue)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["data"]["status"], "start")
        # Critical: the UI must never see a step stuck "in progress".
        self.assertEqual(events[-1]["data"]["status"], "end")


class TestJsonableToolArgs(unittest.TestCase):
    def test_none_becomes_empty_dict(self) -> None:
        self.assertEqual(jsonable_tool_args(None), {})

    def test_dict_is_passed_through(self) -> None:
        payload = {"query": "amsterdam"}

        self.assertIs(jsonable_tool_args(payload), payload)

    def test_json_string_is_parsed(self) -> None:
        self.assertEqual(
            jsonable_tool_args('{"query": "amsterdam"}'),
            {"query": "amsterdam"},
        )

    def test_malformed_json_string_is_returned_raw(self) -> None:
        """We'd rather surface broken args to the UI than silently drop them."""
        self.assertEqual(
            jsonable_tool_args('{"query": broken'),
            '{"query": broken',
        )


class TestJsonableToolOutput(unittest.TestCase):
    def test_retry_prompt_wraps_message(self) -> None:
        part = RetryPromptPart(
            content="args didn't validate",
            tool_name="web_search",
            tool_call_id="call_1",
        )

        result = jsonable_tool_output(part)

        self.assertIsInstance(result, dict)
        assert isinstance(result, dict)  # narrow for type checkers
        self.assertTrue(result["retry"])
        # `model_response()` appends a canned "Fix the errors and try again.",
        # so we just assert the original message is in there.
        self.assertIn("args didn't validate", result["content"])

    def test_scalar_string_content_unwraps_to_string(self) -> None:
        part = ToolReturnPart(
            tool_name="weather",
            content="sunny, 22C",
            tool_call_id="call_1",
        )

        self.assertEqual(jsonable_tool_output(part), "sunny, 22C")

    def test_single_item_dict_content_unwraps_to_dict(self) -> None:
        part = ToolReturnPart(
            tool_name="web_search",
            content={"results": ["a", "b"]},
            tool_call_id="call_1",
        )

        self.assertEqual(jsonable_tool_output(part), {"results": ["a", "b"]})

    def test_list_content_stays_as_list(self) -> None:
        part = ToolReturnPart(
            tool_name="web_search",
            content=["a", "b", "c"],
            tool_call_id="call_1",
        )

        self.assertEqual(jsonable_tool_output(part), ["a", "b", "c"])

    def test_result_is_json_serialisable(self) -> None:
        """The downstream SSE encoder calls json.dumps — it must not raise."""
        part = ToolReturnPart(
            tool_name="t",
            content={"nested": {"list": [1, 2, 3]}},
            tool_call_id="call_1",
        )

        json.dumps(jsonable_tool_output(part))  # should not raise


class TestStreamToolEvents(unittest.IsolatedAsyncioTestCase):
    async def test_call_and_result_events_are_forwarded_and_merged(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        collector: dict[str, dict] = {}

        call_event = FunctionToolCallEvent(
            part=ToolCallPart(
                tool_name="web_search",
                args={"query": "amsterdam"},
                tool_call_id="call_1",
            )
        )
        result_event = FunctionToolResultEvent(
            result=ToolReturnPart(
                tool_name="web_search",
                content={"results": ["a", "b"]},
                tool_call_id="call_1",
            )
        )

        # Fake CallToolsNode: its `stream(ctx)` is an async context manager
        # yielding an async iterator over the two events.
        async def fake_events():
            yield call_event
            yield result_event

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=fake_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        fake_node = MagicMock()
        fake_node.stream = MagicMock(return_value=stream_cm)

        await stream_tool_events(
            fake_node, run_ctx=None, queue=queue, collector=collector
        )

        # --- assert the SSE stream ---
        events = _drain(queue)
        self.assertEqual(
            events,
            [
                {
                    "type": "tool-input-available",
                    "toolCallId": "call_1",
                    "toolName": "web_search",
                    "input": {"query": "amsterdam"},
                },
                {
                    "type": "tool-output-available",
                    "toolCallId": "call_1",
                    "output": {"results": ["a", "b"]},
                },
            ],
        )

        # --- assert the DB-meta collector ---
        self.assertEqual(
            collector,
            {
                "call_1": {
                    "toolCallId": "call_1",
                    "toolName": "web_search",
                    "input": {"query": "amsterdam"},
                    "output": {"results": ["a", "b"]},
                }
            },
        )

    async def test_result_before_call_still_merges_on_id(self) -> None:
        """
        Defensive: if we ever receive a result without a prior call event
        (provider reorders, or we re-enter mid-run), the collector should
        still end up with a coherent record rather than two half-records.
        """
        queue: asyncio.Queue = asyncio.Queue()
        collector: dict[str, dict] = {}

        result_event = FunctionToolResultEvent(
            result=ToolReturnPart(
                tool_name="weather",
                content="sunny",
                tool_call_id="call_X",
            )
        )

        async def fake_events():
            yield result_event

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=fake_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        fake_node = MagicMock()
        fake_node.stream = MagicMock(return_value=stream_cm)

        await stream_tool_events(
            fake_node, run_ctx=None, queue=queue, collector=collector
        )

        self.assertEqual(
            collector,
            {
                "call_X": {
                    "toolCallId": "call_X",
                    "toolName": "weather",
                    "input": {},
                    "output": "sunny",
                }
            },
        )

    async def test_unknown_event_types_are_ignored(self) -> None:
        """Future pydantic_ai event kinds shouldn't crash the stream loop."""
        queue: asyncio.Queue = asyncio.Queue()
        collector: dict[str, dict] = {}

        async def fake_events():
            yield object()  # not a FunctionTool*Event

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=fake_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        fake_node = MagicMock()
        fake_node.stream = MagicMock(return_value=stream_cm)

        await stream_tool_events(
            fake_node, run_ctx=None, queue=queue, collector=collector
        )

        self.assertEqual(_drain(queue), [])
        self.assertEqual(collector, {})


class TestUiUntrustedUnwrap(unittest.TestCase):
    def test_jsonable_tool_output_and_turn_tool_calls_unwrap_for_ui(self) -> None:
        from pydantic_ai.messages import ToolReturn

        from src.core.ui_messages import turn_tool_calls
        from src.core.untrusted import (
            frame_untrusted_text,
            frame_untrusted_value,
            unwrap_untrusted_for_ui,
        )

        mcp_search = frame_untrusted_value(
            {"results": [{"url": "https://swift.org", "title": "Swift"}]},
            source="mcp_tool",
            label="mcp__tavily__search",
        )
        mcp_err = frame_untrusted_value(
            {"success": False, "error": "rate limit"},
            source="mcp_tool",
            label="mcp__ci__status",
        )
        assert isinstance(mcp_err, ToolReturn)
        http_payload = {
            "ok": True,
            "status": 200,
            "body": frame_untrusted_text(
                '{"status": "ok"}', source="http_fetch", label="https://api.github.com"
            ),
        }
        attachment_payload = {
            "success": True,
            "content": frame_untrusted_text(
                "Invoice total $42", source="attachment", label="uploads/inv.txt"
            ),
        }

        self.assertEqual(
            jsonable_tool_output(
                ToolReturnPart(
                    tool_name="mcp__tavily__search",
                    content=mcp_search,
                    tool_call_id="tc-1",
                )
            ),
            {"results": [{"url": "https://swift.org", "title": "Swift"}]},
        )
        self.assertEqual(
            jsonable_tool_output(
                ToolReturnPart(
                    tool_name="mcp__ci__status",
                    content=mcp_err.return_value,
                    tool_call_id="tc-2",
                    metadata=mcp_err.metadata,
                )
            ),
            {"success": False, "error": "rate limit"},
        )
        self.assertEqual(
            jsonable_tool_output(
                ToolReturnPart(
                    tool_name="generic_http_fetch",
                    content=http_payload,
                    tool_call_id="tc-3",
                )
            ),
            {"ok": True, "status": 200, "body": '{"status": "ok"}'},
        )
        self.assertEqual(
            jsonable_tool_output(
                ToolReturnPart(
                    tool_name="retrieve_attachment",
                    content=attachment_payload,
                    tool_call_id="tc-4",
                )
            ),
            {"success": True, "content": "Invoice total $42"},
        )

        calls = turn_tool_calls(
            [
                {
                    "kind": "response",
                    "parts": [
                        {
                            "part_kind": "tool-call",
                            "tool_call_id": "tc-1",
                            "tool_name": "mcp__tavily__search",
                            "args": {"query": "swift"},
                        }
                    ],
                },
                {
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "tool-return",
                            "tool_call_id": "tc-1",
                            "tool_name": "mcp__tavily__search",
                            "content": mcp_search,
                        }
                    ],
                },
            ]
        )
        self.assertEqual(
            calls[0]["output"],
            {"results": [{"url": "https://swift.org", "title": "Swift"}]},
        )
        self.assertEqual(unwrap_untrusted_for_ui("plain text"), "plain text")


if __name__ == "__main__":
    unittest.main()
