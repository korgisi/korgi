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
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
)

from src.workflow.events import (
    emit_data,
    jsonable_tool_args,
    jsonable_tool_output,
    step_marker,
    stream_model_text,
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

        self.assertEqual(
            jsonable_tool_output(part), {"results": ["a", "b"]}
        )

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

        await stream_tool_events(fake_node, run_ctx=None, queue=queue, collector=collector)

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

        await stream_tool_events(fake_node, run_ctx=None, queue=queue, collector=collector)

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

        await stream_tool_events(fake_node, run_ctx=None, queue=queue, collector=collector)

        self.assertEqual(_drain(queue), [])
        self.assertEqual(collector, {})


class TestStreamModelText(unittest.IsolatedAsyncioTestCase):
    def _fake_node(self, events: list[object]) -> MagicMock:
        async def fake_events():
            for ev in events:
                yield ev

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=fake_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        fake_node = MagicMock()
        fake_node.stream = MagicMock(return_value=stream_cm)
        return fake_node

    async def test_streams_thinking_and_text_parts_in_order(self) -> None:
        emitted: list[tuple[str, str, str | None]] = []
        collected: list[str] = []
        events = [
            PartStartEvent(index=0, part=ThinkingPart(content="Step 1: ")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="check data.")),
            PartEndEvent(
                index=0,
                part=ThinkingPart(content="Step 1: check data."),
                next_part_kind="text",
            ),
            PartStartEvent(index=1, part=TextPart(content="Final "), previous_part_kind="thinking"),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta="answer.")),
            PartEndEvent(index=1, part=TextPart(content="Final answer.")),
        ]

        async def on_text_start(pid: str) -> None:
            emitted.append(("text-start", pid, None))

        async def on_text_delta(pid: str, delta: str) -> None:
            emitted.append(("text-delta", pid, delta))

        async def on_text_end(pid: str) -> None:
            emitted.append(("text-end", pid, None))

        async def on_reasoning_start(pid: str) -> None:
            emitted.append(("reasoning-start", pid, None))

        async def on_reasoning_delta(pid: str, delta: str) -> None:
            emitted.append(("reasoning-delta", pid, delta))

        async def on_reasoning_end(pid: str) -> None:
            emitted.append(("reasoning-end", pid, None))

        await stream_model_text(
            self._fake_node(events),
            run_ctx=None,
            abort_event=asyncio.Event(),
            on_text_start=on_text_start,
            on_text_delta=on_text_delta,
            on_text_end=on_text_end,
            on_reasoning_start=on_reasoning_start,
            on_reasoning_delta=on_reasoning_delta,
            on_reasoning_end=on_reasoning_end,
            collected=collected,
            debounce_by=0,
        )

        types = [item[0] for item in emitted]
        self.assertEqual(
            types,
            [
                "reasoning-start",
                "reasoning-delta",
                "reasoning-delta",
                "reasoning-end",
                "text-start",
                "text-delta",
                "text-delta",
                "text-end",
            ],
        )
        reasoning_text = "".join(
            item[2] or "" for item in emitted if item[0] == "reasoning-delta"
        )
        answer_text = "".join(
            item[2] or "" for item in emitted if item[0] == "text-delta"
        )
        self.assertEqual(reasoning_text, "Step 1: check data.")
        self.assertEqual(answer_text, "Final answer.")
        self.assertEqual("".join(collected), "Final answer.")

    async def test_skips_encrypted_or_empty_thinking_parts(self) -> None:
        emitted: list[str] = []
        events = [
            PartStartEvent(index=0, part=ThinkingPart(content="", signature="enc_sig_1")),
            PartDeltaEvent(
                index=0,
                delta=ThinkingPartDelta(content_delta=None, signature_delta="enc_sig_2"),
            ),
            PartEndEvent(
                index=0,
                part=ThinkingPart(content="", signature="enc_sig_1enc_sig_2"),
                next_part_kind="text",
            ),
            PartStartEvent(index=1, part=TextPart(content="Hello")),
            PartEndEvent(index=1, part=TextPart(content="Hello")),
        ]

        async def record_start(kind: str):
            async def _cb(_pid: str) -> None:
                emitted.append(kind)

            return _cb

        async def record_delta(kind: str):
            async def _cb(_pid: str, _delta: str) -> None:
                emitted.append(kind)

            return _cb

        await stream_model_text(
            self._fake_node(events),
            run_ctx=None,
            abort_event=asyncio.Event(),
            on_text_start=await record_start("text-start"),
            on_text_delta=await record_delta("text-delta"),
            on_text_end=await record_start("text-end"),
            on_reasoning_start=await record_start("reasoning-start"),
            on_reasoning_delta=await record_delta("reasoning-delta"),
            on_reasoning_end=await record_start("reasoning-end"),
            debounce_by=0,
        )

        self.assertEqual(emitted, ["text-start", "text-delta", "text-end"])

    async def test_debounces_rapid_deltas_and_flushes_on_part_end(self) -> None:
        deltas: list[str] = []
        now = [100.0]
        events = [
            PartStartEvent(index=0, part=ThinkingPart(content="A")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="B")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="C")),
            PartEndEvent(index=0, part=ThinkingPart(content="ABC")),
        ]

        async def on_reasoning_delta(_pid: str, delta: str) -> None:
            deltas.append(delta)

        await stream_model_text(
            self._fake_node(events),
            run_ctx=None,
            abort_event=asyncio.Event(),
            on_reasoning_delta=on_reasoning_delta,
            debounce_by=0.015,
            clock=lambda: now[0],
        )

        # First chunk flushes immediately (0 ms TTFT), B and C coalesce until PartEndEvent.
        self.assertEqual(deltas, ["A", "BC"])

    async def test_abort_mid_reasoning_closes_started_part(self) -> None:
        abort_event = asyncio.Event()
        events_seen: list[str] = []
        events = [
            PartStartEvent(index=0, part=ThinkingPart(content="Thinking...")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="more")),
        ]

        async def on_reasoning_start(_pid: str) -> None:
            events_seen.append("reasoning-start")

        async def on_reasoning_delta(_pid: str, _delta: str) -> None:
            events_seen.append("reasoning-delta")
            abort_event.set()

        async def on_reasoning_end(_pid: str) -> None:
            events_seen.append("reasoning-end")

        with self.assertRaises(asyncio.CancelledError):
            await stream_model_text(
                self._fake_node(events),
                run_ctx=None,
                abort_event=abort_event,
                on_reasoning_start=on_reasoning_start,
                on_reasoning_delta=on_reasoning_delta,
                on_reasoning_end=on_reasoning_end,
                debounce_by=0,
            )

        self.assertEqual(
            events_seen, ["reasoning-start", "reasoning-delta", "reasoning-end"]
        )


if __name__ == "__main__":
    unittest.main()
