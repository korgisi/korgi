"""Unit tests for `src.workflow.streaming`."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock

from pydantic_ai.messages import (
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)

from src.workflow.streaming import (
    collect_response_text,
    emit_text_notice,
    stream_model_text,
)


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
            PartDeltaEvent(
                index=0, delta=ThinkingPartDelta(content_delta="check data.")
            ),
            PartEndEvent(
                index=0,
                part=ThinkingPart(content="Step 1: check data."),
                next_part_kind="text",
            ),
            PartStartEvent(
                index=1,
                part=TextPart(content="Final "),
                previous_part_kind="thinking",
            ),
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
            PartStartEvent(
                index=0, part=ThinkingPart(content="", signature="enc_sig_1")
            ),
            PartDeltaEvent(
                index=0,
                delta=ThinkingPartDelta(
                    content_delta=None, signature_delta="enc_sig_2"
                ),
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

    async def test_skips_whitespace_only_thinking_but_preserves_leading_whitespace(
        self,
    ) -> None:
        emitted: list[tuple[str, str | None]] = []
        whitespace_only = [
            PartStartEvent(index=0, part=ThinkingPart(content="  \n")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="\t ")),
            PartEndEvent(index=0, part=ThinkingPart(content="  \n\t ")),
            PartStartEvent(index=1, part=TextPart(content="Answer")),
            PartEndEvent(index=1, part=TextPart(content="Answer")),
        ]

        async def on_r_start(_pid: str) -> None:
            emitted.append(("r-start", None))

        async def on_r_delta(_pid: str, delta: str) -> None:
            emitted.append(("r-delta", delta))

        async def on_r_end(_pid: str) -> None:
            emitted.append(("r-end", None))

        async def on_t_delta(_pid: str, delta: str) -> None:
            emitted.append(("t-delta", delta))

        collected_reasoning: list[str] = []
        await stream_model_text(
            self._fake_node(whitespace_only),
            run_ctx=None,
            abort_event=asyncio.Event(),
            on_text_delta=on_t_delta,
            on_reasoning_start=on_r_start,
            on_reasoning_delta=on_r_delta,
            on_reasoning_end=on_r_end,
            collected_reasoning=collected_reasoning,
            debounce_by=0,
        )
        self.assertEqual(emitted, [("t-delta", "Answer")])
        self.assertEqual(collected_reasoning, [])

        # Leading whitespace followed by real thinking text flushes intact.
        emitted.clear()
        leading_ws = [
            PartStartEvent(index=0, part=ThinkingPart(content="\n  ")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="Step 1")),
            PartEndEvent(index=0, part=ThinkingPart(content="\n  Step 1")),
        ]
        await stream_model_text(
            self._fake_node(leading_ws),
            run_ctx=None,
            abort_event=asyncio.Event(),
            on_reasoning_start=on_r_start,
            on_reasoning_delta=on_r_delta,
            on_reasoning_end=on_r_end,
            collected_reasoning=collected_reasoning,
            debounce_by=0.015,
        )
        self.assertEqual(
            emitted,
            [("r-start", None), ("r-delta", "\n  Step 1"), ("r-end", None)],
        )
        self.assertEqual(collected_reasoning, ["\n  Step 1"])

    async def test_flushes_debounced_buffer_before_closing_on_abort(
        self,
    ) -> None:
        abort_event = asyncio.Event()
        collected_text: list[str] = []
        flushed_text: list[str] = []
        now = [10.0]

        async def fake_events():
            yield PartStartEvent(index=0, part=TextPart(content="A"))
            yield PartDeltaEvent(index=0, delta=TextPartDelta(content_delta="B"))
            abort_event.set()
            yield PartDeltaEvent(index=0, delta=TextPartDelta(content_delta="C"))

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=fake_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        node = MagicMock()
        node.stream = MagicMock(return_value=stream_cm)

        async def on_text_delta(_pid: str, delta: str) -> None:
            flushed_text.append(delta)

        with self.assertRaises(asyncio.CancelledError):
            await stream_model_text(
                node,
                run_ctx=None,
                abort_event=abort_event,
                on_text_delta=on_text_delta,
                collected=collected_text,
                debounce_by=0.05,
                clock=lambda: now[0],
            )

        self.assertEqual(flushed_text, ["A", "B"])
        self.assertEqual(collected_text, ["A", "B"])

    async def test_flushes_pending_delta_on_debounce_deadline_during_provider_pause(
        self,
    ) -> None:
        deltas: list[str] = []
        second_flushed = asyncio.Event()
        allow_finish = asyncio.Event()

        async def paused_events():
            yield PartStartEvent(index=0, part=ThinkingPart(content="A"))
            yield PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="B"))
            # Stall upstream until the debounce timer flushes "B" on its own.
            await allow_finish.wait()
            yield PartEndEvent(index=0, part=ThinkingPart(content="AB"))

        stream_cm = MagicMock()
        stream_cm.__aenter__ = AsyncMock(return_value=paused_events())
        stream_cm.__aexit__ = AsyncMock(return_value=None)
        node = MagicMock()
        node.stream = MagicMock(return_value=stream_cm)

        async def on_reasoning_delta(_pid: str, delta: str) -> None:
            deltas.append(delta)
            if delta == "B":
                second_flushed.set()

        stream_task = asyncio.create_task(
            stream_model_text(
                node,
                run_ctx=None,
                abort_event=asyncio.Event(),
                on_reasoning_delta=on_reasoning_delta,
                debounce_by=0.012,
            )
        )
        await asyncio.wait_for(second_flushed.wait(), timeout=0.5)
        self.assertEqual(deltas, ["A", "B"])
        allow_finish.set()
        await asyncio.wait_for(stream_task, timeout=0.5)


class TestTextHelpers(unittest.IsolatedAsyncioTestCase):
    def test_collect_response_text_joins_steps_with_paragraph_breaks(self) -> None:
        messages = [
            ModelResponse(
                parts=[ThinkingPart(content="hmm"), TextPart(content="First")]
            ),
            ModelResponse(parts=[TextPart(content="Second")]),
        ]
        self.assertEqual(collect_response_text(messages), "First\n\nSecond")

    async def test_emit_text_notice_prepends_spacing_after_existing_text(self) -> None:
        collected = ["Hello"]
        seen: list[tuple[str, str]] = []

        async def on_delta(tid: str, delta: str) -> None:
            seen.append((tid, delta))

        rendered = await emit_text_notice(
            "Stopped.",
            final_text_collector=collected,
            on_text_delta=on_delta,
        )
        self.assertEqual(rendered, "\n\nStopped.")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1], "\n\nStopped.")


if __name__ == "__main__":
    unittest.main()
