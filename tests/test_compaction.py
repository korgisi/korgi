"""Unit, loop, and DB tests for token-aware context pruning and in-loop compaction."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage

from shared_db_case import SharedDbTestCase
from src.core.openrouter import OpenRouterError, configure_openrouter
from src.core.run_limits import (
    CompactionLimits,
    RunLimits,
    configure_compaction_limits,
)
from src.core.ui_messages import to_chat_messages
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_COMPLETED, STOP_END_TURN
from src.domain.message.repository import MessageRepository
from src.workflow.compaction import (
    COMPACTION_MAX_CONTEXT_TOKENS,
    COMPACTION_SUMMARY_PREFIX,
    DEFAULT_CONTEXT_LENGTH,
    PRUNE_PROTECT_TOKENS,
    PRUNED_TOOL_OUTPUT_MARKER,
    PRUNED_TOOL_OUTPUT_MARKER_PREFIX,
    bound_tool_outputs,
    build_summary_message,
    context_threshold_tokens,
    effective_prune_protect_tokens,
    estimate_messages_tokens,
    format_pruned_tool_output_marker,
    needs_context_management,
    prune_tool_outputs,
    render_compaction_transcript,
    resolve_context_length,
    truncate_tool_output,
)
from src.workflow.loop import run_step_loop
from src.workflow.runner import workflow_sse_source
from src.workflow.state import WorkflowDeps


@dataclass
class _Turn:
    text: str = ""
    tool_calls: list[ToolCallPart] = field(default_factory=list)
    input_tokens: int = 10
    output_tokens: int = 5


class _Streamed(StreamedResponse):
    def __init__(self, turn: _Turn) -> None:
        super().__init__(model_request_parameters=ModelRequestParameters())
        self._turn = turn
        self._timestamp = datetime.now(UTC)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        self._usage = RequestUsage(
            input_tokens=self._turn.input_tokens,
            output_tokens=self._turn.output_tokens,
        )
        if self._turn.text:
            for event in self._parts_manager.handle_text_delta(
                vendor_part_id="t", content=self._turn.text
            ):
                yield event
        for call in self._turn.tool_calls:
            yield self._parts_manager.handle_part(
                vendor_part_id=call.tool_call_id, part=call
            )

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def provider_name(self) -> str | None:
        return "fake"

    @property
    def provider_url(self) -> str | None:
        return None

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


class _FakeModel(Model):
    def __init__(
        self,
        turns: list[_Turn],
        *,
        max_context_tokens: int | None = None,
        on_request: Callable[[list[ModelMessage]], None] | None = None,
    ) -> None:
        super().__init__()
        self._turns = list(turns)
        self._index = 0
        self._max_context_tokens = max_context_tokens
        self._on_request = on_request
        self.seen_requests: list[list[ModelMessage]] = []

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def system(self) -> str:
        return "fake"

    def _record(self, messages: list[ModelMessage]) -> _Turn:
        self.seen_requests.append(list(messages))
        if self._on_request is not None:
            self._on_request(messages)
        if self._max_context_tokens is not None:
            est = estimate_messages_tokens(messages)
            if est > self._max_context_tokens:
                raise RuntimeError(
                    f"context_length_exceeded: {est} > {self._max_context_tokens}"
                )
        turn = self._turns[min(self._index, len(self._turns) - 1)]
        self._index += 1
        return turn

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        turn = self._record(messages)
        parts: list[Any] = []
        if turn.text:
            parts.append(TextPart(content=turn.text))
        parts.extend(turn.tool_calls)
        return ModelResponse(
            parts=parts,
            usage=RequestUsage(
                input_tokens=turn.input_tokens, output_tokens=turn.output_tokens
            ),
            model_name=self.model_name,
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        turn = self._record(messages)
        yield _Streamed(turn)


def _fake_compaction_result(summary: str) -> MagicMock:
    result = MagicMock()
    result.output = summary
    result.new_messages.return_value = [
        ModelResponse(
            parts=[TextPart(content=summary)],
            usage=RequestUsage(input_tokens=50, output_tokens=20),
            provider_details={"cost": 0.001},
        )
    ]
    result.usage.return_value = RunUsage(
        requests=1, input_tokens=50, output_tokens=20
    )
    return result


def _tool_step(call_id: str, output: str) -> list[ModelMessage]:
    return [
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="fetch", args={"id": call_id}, tool_call_id=call_id
                )
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="fetch", tool_call_id=call_id, content=output
                )
            ]
        ),
    ]


class TestPruningOrder(unittest.TestCase):
    def test_prunes_oldest_tool_outputs_first_and_protects_recent_budget(self) -> None:
        # Each payload is 400 chars = 100 tokens.
        payloads = [f"{i}-" + ("x" * 398) for i in range(4)]
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="start")]),
            *_tool_step("c0", payloads[0]),
            *_tool_step("c1", payloads[1]),
            *_tool_step("c2", payloads[2]),
            *_tool_step("c3", payloads[3]),
        ]

        # Budget of 200 tokens keeps c3 (100) and c2 (100); prunes c1 and c0.
        result = prune_tool_outputs(messages, protect_tokens=200)

        self.assertEqual(result.pruned_count, 2)
        self.assertGreater(result.tokens_saved, 0)
        returns = [
            part
            for msg in result.messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(
            [part.content for part in returns],
            [
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c0", char_count=len(payloads[0])
                ),
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c1", char_count=len(payloads[1])
                ),
                payloads[2],
                payloads[3],
            ],
        )
        # Every tool call remains paired with its return.
        calls = [
            part.tool_call_id
            for msg in result.messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, ToolCallPart)
        ]
        self.assertEqual(calls, [part.tool_call_id for part in returns])

    def test_prunes_older_outputs_once_recent_budget_is_crossed(self) -> None:
        # Oldest-to-newest sizes: 100, 150, 100 tokens with a 200-token budget.
        # Newest (100) fits; middle (150) crosses the budget and is pruned;
        # oldest (100) must also be pruned rather than surviving out of order.
        oldest = "a" * 400
        middle = "b" * 600
        newest = "c" * 400
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="start")]),
            *_tool_step("c0", oldest),
            *_tool_step("c1", middle),
            *_tool_step("c2", newest),
        ]

        result = prune_tool_outputs(messages, protect_tokens=200)

        self.assertEqual(result.pruned_count, 2)
        returns = [
            part.content
            for msg in result.messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(
            returns,
            [
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c0", char_count=len(oldest)
                ),
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c1", char_count=len(middle)
                ),
                newest,
            ],
        )

    def test_always_protects_latest_tool_return_request(self) -> None:
        old_payload = "a" * 800  # 200 tokens
        new_payload = "b" * 1_600  # 400 tokens (exceeds protect_tokens=100)
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="start")]),
            *_tool_step("c0", old_payload),
            *_tool_step("c1", new_payload),
        ]

        result = prune_tool_outputs(
            messages, protect_tokens=100, protect_last_request=True
        )

        self.assertEqual(result.pruned_count, 1)
        returns = [
            part.content
            for msg in result.messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(
            returns,
            [
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c0", char_count=len(old_payload)
                ),
                new_payload,
            ],
        )

    def test_skips_already_pruned_and_tiny_outputs(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="start")]),
            *_tool_step("c0", PRUNED_TOOL_OUTPUT_MARKER),
            *_tool_step("c1", "ok"),
            *_tool_step("c2", "z" * 400),
        ]

        result = prune_tool_outputs(messages, protect_tokens=0, protect_last_request=True)

        self.assertEqual(result.pruned_count, 0)
        self.assertEqual(result.tokens_saved, 0)

    def test_prunes_older_parts_within_same_request_in_reverse_order(self) -> None:
        a = "a" * 400  # 100 tokens (older)
        b = "b" * 400  # 100 tokens (newer)
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="start")]),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="fetch", args={}, tool_call_id="c1"),
                    ToolCallPart(tool_name="fetch", args={}, tool_call_id="c2"),
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name="fetch", tool_call_id="c1", content=a),
                    ToolReturnPart(tool_name="fetch", tool_call_id="c2", content=b),
                ]
            ),
            ModelResponse(parts=[TextPart(content="done")]),
        ]

        result = prune_tool_outputs(
            messages, protect_tokens=100, protect_last_request=False
        )

        self.assertEqual(result.pruned_count, 1)
        request = result.messages[2]
        assert isinstance(request, ModelRequest)
        self.assertEqual(
            [p.content for p in request.parts],
            [
                format_pruned_tool_output_marker(
                    tool_name="fetch", tool_call_id="c1", char_count=len(a)
                ),
                b,
            ],
        )


class TestContextThresholdAndLookup(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        configure_openrouter(None)
        configure_compaction_limits(CompactionLimits())

    def test_context_threshold_caps_large_windows_and_preserves_small_ratio(
        self,
    ) -> None:
        self.assertEqual(COMPACTION_MAX_CONTEXT_TOKENS, 80_000)
        self.assertEqual(PRUNE_PROTECT_TOKENS, 24_000)

        # Large-context models (256k-1M) cap at COMPACTION_MAX_CONTEXT_TOKENS.
        self.assertEqual(context_threshold_tokens(1_000_000), 80_000)
        self.assertEqual(context_threshold_tokens(256_000), 80_000)
        self.assertEqual(context_threshold_tokens(128_000), 80_000)

        # Smaller-window models continue compacting at 80% of native context_length.
        self.assertEqual(context_threshold_tokens(65_536), int(65_536 * 0.80))
        self.assertEqual(context_threshold_tokens(32_768), int(32_768 * 0.80))

        # Prune protection uses tighter 24k default on large windows and 25% on small.
        self.assertEqual(effective_prune_protect_tokens(1_000_000), 24_000)
        self.assertEqual(effective_prune_protect_tokens(65_536), 16_384)
        self.assertEqual(effective_prune_protect_tokens(32_768), 8_192)

        # Configured limits override defaults.
        configure_compaction_limits(
            CompactionLimits(max_context_tokens=50_000, prune_protect_tokens=12_000)
        )
        self.assertEqual(context_threshold_tokens(1_000_000), 50_000)
        self.assertEqual(context_threshold_tokens(32_768), int(32_768 * 0.80))
        self.assertEqual(effective_prune_protect_tokens(1_000_000), 12_000)

    def test_bound_tool_outputs_truncates_oversized_payloads_preserving_json_and_pairing(
        self,
    ) -> None:
        big_dict = {"items": ["x" * 500]}
        small_str = "ok"
        request = ModelRequest(
            parts=[
                UserPromptPart(content="keep me"),
                ToolReturnPart(
                    tool_name="mcp__docs__list",
                    tool_call_id="call-big",
                    content=big_dict,
                ),
                ToolReturnPart(
                    tool_name="fetch",
                    tool_call_id="call-small",
                    content=small_str,
                ),
            ]
        )

        bounded, count = bound_tool_outputs(request, max_chars=100)

        self.assertEqual(count, 1)
        self.assertEqual(len(bounded.parts), 3)
        self.assertIsInstance(bounded.parts[0], UserPromptPart)

        big_part = bounded.parts[1]
        assert isinstance(big_part, ToolReturnPart)
        self.assertEqual(big_part.tool_call_id, "call-big")
        self.assertEqual(big_part.tool_name, "mcp__docs__list")
        self.assertIsInstance(big_part.content, str)
        self.assertLessEqual(len(big_part.content), 100)
        self.assertIn("[truncated ", big_part.content)
        self.assertIn(
            "chars; narrow your query or fetch specific range]", big_part.content
        )

        small_part = bounded.parts[2]
        assert isinstance(small_part, ToolReturnPart)
        self.assertEqual(small_part.tool_call_id, "call-small")
        self.assertEqual(small_part.content, small_str)

        # Valid JSON round-trip with pydantic-ai's message adapter.
        dumped = ModelMessagesTypeAdapter.dump_json([bounded])
        restored = ModelMessagesTypeAdapter.validate_json(dumped)
        self.assertEqual(len(restored), 1)
        assert isinstance(restored[0], ModelRequest)
        restored_big = restored[0].parts[1]
        assert isinstance(restored_big, ToolReturnPart)
        self.assertEqual(restored_big.tool_call_id, "call-big")
        self.assertEqual(restored_big.content, big_part.content)

    def test_bound_tool_outputs_truncates_tool_scoped_retry_prompts(self) -> None:
        long_error = "E" * 400
        long_non_tool = "N" * 400
        request = ModelRequest(
            parts=[
                RetryPromptPart(
                    content=long_error,
                    tool_name="mcp__docs__query",
                    tool_call_id="call-retry",
                ),
                RetryPromptPart(
                    content=long_non_tool,
                    tool_name=None,
                ),
            ]
        )

        bounded, count = bound_tool_outputs(request, max_chars=100)

        self.assertEqual(count, 1)
        tool_retry = bounded.parts[0]
        assert isinstance(tool_retry, RetryPromptPart)
        self.assertEqual(tool_retry.tool_name, "mcp__docs__query")
        self.assertEqual(tool_retry.tool_call_id, "call-retry")
        self.assertIn("[truncated ", tool_retry.model_response())
        self.assertIn(
            "chars; narrow your query or fetch specific range]",
            tool_retry.model_response(),
        )

        non_tool_retry = bounded.parts[1]
        assert isinstance(non_tool_retry, RetryPromptPart)
        self.assertIsNone(non_tool_retry.tool_name)
        self.assertEqual(non_tool_retry.content, long_non_tool)

        dumped = ModelMessagesTypeAdapter.dump_json([bounded])
        restored = ModelMessagesTypeAdapter.validate_json(dumped)
        self.assertEqual(len(restored), 1)
        assert isinstance(restored[0], ModelRequest)
        restored_retry = restored[0].parts[0]
        assert isinstance(restored_retry, RetryPromptPart)
        self.assertEqual(restored_retry.tool_call_id, "call-retry")
        self.assertEqual(restored_retry.tool_name, "mcp__docs__query")

    def test_truncate_tool_output_respects_max_chars_budget_and_short_limits(
        self,
    ) -> None:
        just_over = "a" * 121
        clipped = truncate_tool_output(just_over, max_chars=120)
        self.assertLessEqual(len(clipped), 120)
        self.assertIn("[truncated ", clipped)
        self.assertIn("chars; narrow your query or fetch specific range]", clipped)

        tiny = truncate_tool_output("b" * 200, max_chars=20)
        self.assertEqual(len(tiny), 20)
        self.assertTrue(tiny.startswith("[truncated "))

    def test_bound_tool_outputs_preserves_json_structure_and_pagination_keys(
        self,
    ) -> None:
        from src.core.untrusted import frame_untrusted_value, unwrap_untrusted_for_ui

        payload = {
            "results": [
                {"id": idx, "body": "content-" + ("y" * 80)} for idx in range(30)
            ],
            "nextCursor": "next_tok_42",
            "hasMore": True,
            "total": 30,
        }
        framed_payload = frame_untrusted_value(
            payload, source="mcp_tool", label="mcp__docs__list"
        )
        request = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="builtin_list",
                    tool_call_id="call-dict",
                    content=payload,
                ),
                ToolReturnPart(
                    tool_name="mcp__docs__list",
                    tool_call_id="call-framed",
                    content=framed_payload,
                ),
            ]
        )

        bounded, count = bound_tool_outputs(request, max_chars=600)
        self.assertEqual(count, 2)

        dict_part = bounded.parts[0]
        assert isinstance(dict_part, ToolReturnPart)
        self.assertLessEqual(len(dict_part.content), 600)
        parsed_dict = json.loads(dict_part.content)
        self.assertEqual(parsed_dict["nextCursor"], "next_tok_42")
        self.assertTrue(parsed_dict["hasMore"])
        self.assertEqual(parsed_dict["total"], 30)
        self.assertEqual(parsed_dict["results"][0], payload["results"][0])
        self.assertIn("[truncated ", parsed_dict["results"][-1])

        framed_part = bounded.parts[1]
        assert isinstance(framed_part, ToolReturnPart)
        self.assertLessEqual(len(framed_part.content), 600)
        unwrapped = unwrap_untrusted_for_ui(framed_part.content)
        self.assertIsInstance(unwrapped, dict)
        self.assertEqual(unwrapped["nextCursor"], "next_tok_42")
        self.assertTrue(unwrapped["hasMore"])
        self.assertIn("[truncated ", unwrapped["results"][-1])

    def test_needs_context_management_uses_step_usage_then_falls_back(self) -> None:
        # 80% of 1000 = 800
        self.assertEqual(context_threshold_tokens(1_000), 800)

        over, tokens = needs_context_management(
            last_step_tokens=750,
            pending_request_tokens=60,
            estimated_history_tokens=100,
            context_length=1_000,
        )
        self.assertTrue(over)
        self.assertEqual(tokens, 810)

        over, tokens = needs_context_management(
            last_step_tokens=0,
            pending_request_tokens=60,
            estimated_history_tokens=850,
            context_length=1_000,
        )
        self.assertTrue(over)
        self.assertEqual(tokens, 850)

        over, tokens = needs_context_management(
            last_step_tokens=500,
            pending_request_tokens=100,
            estimated_history_tokens=999,
            context_length=1_000,
        )
        self.assertFalse(over)
        self.assertEqual(tokens, 600)

    async def test_resolve_context_length_uses_openrouter_cache_and_falls_back(
        self,
    ) -> None:
        self.assertEqual(await resolve_context_length("a/b", override=42_000), 42_000)

        client = MagicMock()
        client.context_length_for = AsyncMock(return_value=200_000)
        configure_openrouter(client)
        self.assertEqual(await resolve_context_length("openrouter:a/b"), 200_000)

        client.context_length_for = AsyncMock(side_effect=OpenRouterError("down"))
        self.assertEqual(
            await resolve_context_length("openrouter:a/b"), DEFAULT_CONTEXT_LENGTH
        )

        configure_openrouter(None)
        self.assertEqual(
            await resolve_context_length("openrouter:a/b"), DEFAULT_CONTEXT_LENGTH
        )

    def test_render_compaction_transcript_and_summary_message(self) -> None:
        msgs: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="Find info")]),
            *_tool_step("c1", "big answer"),
            ModelResponse(parts=[TextPart(content="Here it is")]),
        ]
        transcript = render_compaction_transcript(msgs)
        self.assertIn("User: Find info", transcript)
        self.assertIn("Assistant called fetch", transcript)
        self.assertIn("big answer", transcript)
        self.assertIn("Assistant: Here it is", transcript)

        summary_msg = build_summary_message("Goal: found info.", continuation=True)
        self.assertTrue(
            summary_msg.parts[0].content.startswith(COMPACTION_SUMMARY_PREFIX)
        )
        self.assertIn("Continue helping the user", summary_msg.parts[0].content)
        self.assertEqual(
            summary_msg.metadata["dataParts"][0]["type"], "data-compaction"
        )

    def test_render_compaction_transcript_preserves_tool_call_id_and_spill_pointer(
        self,
    ) -> None:
        pointer = (
            "[full output saved: tool_output_id=oid-99, tool_call_id=tc-big, "
            "120000 chars, 400 lines; inspect with read_tool_output("
            'tool_call_id="tc-big", offset=..., limit=..., grep=..., json_path=...)]'
        )
        oversized = ("x" * 10_000) + f"\n{pointer}"
        msgs: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="Inspect dataset")]),
            *_tool_step("tc-big", oversized),
        ]
        transcript = render_compaction_transcript(msgs)
        self.assertIn("Assistant called fetch [tool_call_id=tc-big]", transcript)
        self.assertIn("Tool (fetch, tool_call_id=tc-big) output:", transcript)
        self.assertIn("tool_output_id=oid-99", transcript)
        self.assertIn(pointer, transcript)


class TestInLoopPruningAndCompaction(unittest.IsolatedAsyncioTestCase):
    def _deps(
        self,
        *,
        context_length: int,
        max_context_tokens: int | None = None,
        prune_protect_tokens: int | None = None,
        tool_output_max_chars: int | None = None,
        message_history: list[ModelMessage] | None = None,
        persist_compaction=None,
        persist_steps=None,
    ) -> WorkflowDeps:
        return WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            run_id="run-1",
            prompt="Analyze all documents",
            context_instructions="",
            final_text_collector=[],
            tool_calls_collector={},
            usage_collector=[],
            message_history=list(message_history or []),
            persist_steps=persist_steps,
            persist_compaction=persist_compaction,
            context_length=context_length,
            max_context_tokens=max_context_tokens,
            prune_protect_tokens=prune_protect_tokens,
            tool_output_max_chars=tool_output_max_chars,
            limits=RunLimits(
                max_steps=20,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            ),
        )

    def _drain_events(self, queue: asyncio.Queue) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while not queue.empty():
            raw = queue.get_nowait()
            if isinstance(raw, str):
                events.append(json.loads(raw))
        return events

    async def test_pruning_alone_avoids_compaction_when_below_threshold(self) -> None:
        # 2400 chars = 600 tokens per tool return. Context window = 1000 (80% = 800).
        big_output = "d" * 2_400
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="read_doc", args={"n": 1}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=50,
                    output_tokens=20,
                ),
                # Step 2 sees doc 1 (600 tokens) -> reports 700 input + 20 output.
                # Then doc 2 returns 600 tokens -> projected 1320 >= 800!
                # Pruning clears doc 1 (~592 tokens saved) -> projected ~728 < 800,
                # so compaction does NOT need to run.
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="read_doc", args={"n": 2}, tool_call_id="tc-2"
                        )
                    ],
                    input_tokens=700,
                    output_tokens=20,
                ),
                _Turn(text="Finished reading both.", input_tokens=650, output_tokens=10),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def read_doc(ctx: RunContext[RunDeps], n: int) -> str:
            return f"doc-{n}:" + big_output

        deps = self._deps(context_length=1_000, prune_protect_tokens=0)
        compactor = MagicMock()
        compactor.run = AsyncMock()

        with (
            agent.override(model=model),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        compactor.run.assert_not_awaited()
        # On step 3, doc 1's output was pruned while doc 2 (latest) stayed intact.
        step3_returns = [
            part.content
            for msg in model.seen_requests[2]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertTrue(
            step3_returns[0].startswith(PRUNED_TOOL_OUTPUT_MARKER_PREFIX)
        )
        self.assertIn("tool_call_id=", step3_returns[0])
        self.assertIn("read_tool_output", step3_returns[0])
        self.assertTrue(step3_returns[1].startswith("doc-2:"))
        # No compaction events emitted.
        events = self._drain_events(deps.event_queue)
        self.assertFalse(any(e.get("type") == "data-compaction" for e in events))

    async def test_compaction_triggers_when_still_over_threshold_and_streams_events(
        self,
    ) -> None:
        # Context window = 1000 (threshold = 800). Step 1 returns a small tool
        # output, but step 1 reports 850 tokens (e.g. long conversation prose
        # that pruning cannot shrink) -> compaction triggers!
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"x": 1}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=820,
                    output_tokens=30,
                ),
                _Turn(text="Continued cleanly after compaction.", input_tokens=80, output_tokens=15),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], x: int) -> str:
            return f"pong:{x}"

        persisted: list[tuple[Any, bool]] = []

        async def persist_compaction(msg: Any, pre_flight: bool) -> str:
            persisted.append((msg, pre_flight))
            return "compaction:test-1"

        deps = self._deps(
            context_length=1_000,
            prune_protect_tokens=100,
            persist_compaction=persist_compaction,
        )
        compactor = MagicMock()
        compactor.run = AsyncMock(
            return_value=_fake_compaction_result("Goal: pinged 1, got pong:1.")
        )

        with (
            agent.override(model=model),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.output, "Continued cleanly after compaction.")
        compactor.run.assert_awaited_once()
        # Persisted as a mid-run compaction (pre_flight=False).
        self.assertEqual(len(persisted), 1)
        self.assertFalse(persisted[0][1])

        # Step 2 received ONLY the single compacted summary request.
        self.assertEqual(len(model.seen_requests[1]), 1)
        summary_sent = model.seen_requests[1][0]
        self.assertIsInstance(summary_sent, ModelRequest)
        self.assertIn("Goal: pinged 1, got pong:1.", summary_sent.parts[0].content)

        # `data-compaction` start and end events were streamed.
        compaction_events = [
            e
            for e in self._drain_events(deps.event_queue)
            if e.get("type") == "data-compaction"
        ]
        self.assertEqual(
            [(e["data"]["status"], e["data"].get("messageId")) for e in compaction_events],
            [("start", None), ("end", "compaction:test-1")],
        )
        self.assertEqual(
            compaction_events[1]["data"]["summary"], "Goal: pinged 1, got pong:1."
        )
        # Compaction usage was recorded on the run.
        self.assertTrue(
            any(entry.get("agent") == "compaction" for entry in deps.usage_collector)
        )

    async def test_long_run_with_large_tool_outputs_completes_without_context_errors(
        self,
    ) -> None:
        # Strict model that rejects any request over 1000 estimated tokens.
        # Each tool call returns 2000 chars (~500 tokens). Over 6 steps without
        # pruning/compaction, history would grow to >3000 tokens and crash.
        turns = [
            _Turn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="fetch_chunk",
                        args={"idx": i},
                        tool_call_id=f"tc-{i}",
                    )
                ],
                input_tokens=0,  # forces fallback to real message estimate
                output_tokens=0,
            )
            for i in range(6)
        ] + [_Turn(text="All 6 chunks processed.", input_tokens=100, output_tokens=10)]

        model = _FakeModel(turns, max_context_tokens=1_000)
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def fetch_chunk(ctx: RunContext[RunDeps], idx: int) -> str:
            return f"chunk-{idx}:" + ("x" * 2_000)

        deps = self._deps(context_length=1_000, prune_protect_tokens=100)
        compactor = MagicMock()
        compactor.run = AsyncMock(
            side_effect=lambda prompt: _fake_compaction_result("Compact summary of chunks.")
        )

        with (
            agent.override(model=model),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(result.output, "All 6 chunks processed.")
        self.assertEqual(len(model.seen_requests), 7)
        for req in model.seen_requests:
            self.assertLessEqual(estimate_messages_tokens(req), 1_000)

    async def test_preflight_compaction_runs_before_first_model_call(self) -> None:
        # Loaded history already has ~1200 tokens of prose (> 80% of 1000).
        huge_history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="u " * 1_200)]),
            ModelResponse(parts=[TextPart(content="a " * 1_200)]),
        ]
        model = _FakeModel([_Turn(text="Answered.", input_tokens=80, output_tokens=10)])
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        persisted: list[bool] = []

        async def persist_compaction(msg: Any, pre_flight: bool) -> str:
            persisted.append(pre_flight)
            return "compaction:pre-1"

        deps = self._deps(
            context_length=1_000,
            message_history=huge_history,
            persist_compaction=persist_compaction,
        )
        compactor = MagicMock()
        compactor.run = AsyncMock(
            return_value=_fake_compaction_result("Pre-flight summary.")
        )

        with (
            agent.override(model=model),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(persisted, [True])
        # First model call got the compacted summary + new user prompt.
        first_req_text = " ".join(
            str(p.content)
            for m in model.seen_requests[0]
            for p in m.parts
            if isinstance(p, UserPromptPart)
        )
        self.assertIn("Pre-flight summary.", first_req_text)
        self.assertIn("Analyze all documents", first_req_text)

    async def test_compaction_failure_emits_error_and_continues(self) -> None:
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"x": 1}, tool_call_id="tc-1")
                    ],
                    input_tokens=900,
                    output_tokens=20,
                ),
                _Turn(text="Still finished.", input_tokens=920, output_tokens=10),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], x: int) -> str:
            return f"pong:{x}"

        deps = self._deps(context_length=1_000, prune_protect_tokens=100)
        compactor = MagicMock()
        compactor.run = AsyncMock(side_effect=RuntimeError("small model down"))

        with (
            agent.override(model=model),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
            self.assertLogs("src.workflow.loop", level="WARNING"),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.output, "Still finished.")
        compaction_events = [
            e
            for e in self._drain_events(deps.event_queue)
            if e.get("type") == "data-compaction"
        ]
        self.assertEqual(
            [e["data"]["status"] for e in compaction_events], ["start", "error"]
        )

    async def test_1m_window_model_compacts_at_active_context_cap(self) -> None:
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="fetch", args={"doc": "a"}, tool_call_id="c1"
                        )
                    ],
                    input_tokens=79_500,
                    output_tokens=1_000,
                ),
                _Turn(
                    text="Done after capped compaction",
                    input_tokens=500,
                    output_tokens=50,
                ),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool_plain
        def fetch(doc: str) -> str:
            return f"doc-{doc}"

        deps = self._deps(context_length=1_000_000)
        fake_compactor = MagicMock()
        fake_compactor.run = AsyncMock(
            return_value=_fake_compaction_result("Compacted 1M-window run.")
        )

        with (
            agent.override(model=model),
            patch(
                "src.workflow.compaction.compaction_agent",
                return_value=fake_compactor,
            ),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(fake_compactor.run.await_count, 1)
        self.assertEqual(len(model.seen_requests), 2)
        second_req = model.seen_requests[1]
        self.assertEqual(len(second_req), 1)
        assert isinstance(second_req[0], ModelRequest)
        self.assertIn("Compacted 1M-window run.", second_req[0].parts[0].content)

    async def test_oversized_tool_output_is_bounded_before_history_and_persistence(
        self,
    ) -> None:
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="huge", args={}, tool_call_id="c-huge"
                        )
                    ],
                    input_tokens=100,
                    output_tokens=20,
                ),
                _Turn(
                    text="Handled truncated output",
                    input_tokens=120,
                    output_tokens=20,
                ),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool_plain
        def huge() -> dict[str, str]:
            return {"payload": "Z" * 2_000}

        persisted_snapshots: list[list[ModelMessage]] = []

        async def persist_steps(msgs: list[ModelMessage]) -> None:
            persisted_snapshots.append(list(msgs))

        deps = self._deps(
            context_length=1_000_000,
            tool_output_max_chars=150,
            persist_steps=persist_steps,
        )

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        # Model saw the truncated tool return on step 2.
        second_req_returns = [
            part
            for msg in model.seen_requests[1]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(len(second_req_returns), 1)
        self.assertEqual(second_req_returns[0].tool_call_id, "c-huge")
        self.assertLessEqual(len(second_req_returns[0].model_response_str()), 150)
        self.assertIn("[truncated ", second_req_returns[0].model_response_str())
        self.assertIn(
            "chars; narrow your query or fetch specific range]",
            second_req_returns[0].model_response_str(),
        )
        # Persisted steps also contain the bounded payload, never the raw 2000-char body.
        persisted_returns = [
            part
            for msg in persisted_snapshots[-1]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertEqual(len(persisted_returns), 1)
        self.assertLessEqual(len(persisted_returns[0].model_response_str()), 150)

    async def test_timeout_recovery_bounds_completed_tool_outputs_before_persistence(
        self,
    ) -> None:
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(tool_name="fast_huge", args={}, tool_call_id="c-fast"),
                        ToolCallPart(tool_name="slow", args={}, tool_call_id="c-slow"),
                    ],
                    input_tokens=100,
                    output_tokens=20,
                ),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool_plain
        async def fast_huge() -> dict[str, str]:
            return {"payload": "Q" * 2_000}

        never_set = asyncio.Event()

        @agent.tool_plain
        async def slow() -> str:
            await never_set.wait()
            return "never"

        persisted_snapshots: list[list[ModelMessage]] = []

        async def persist_steps(msgs: list[ModelMessage]) -> None:
            persisted_snapshots.append(list(msgs))

        deps = self._deps(
            context_length=1_000_000,
            tool_output_max_chars=150,
            persist_steps=persist_steps,
        )
        deps.limits = RunLimits(
            max_steps=10,
            max_cost_usd=Decimal("10"),
            timeout_seconds=1.0,
        )

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.stop_reason, "timeout")
        persisted_returns = {
            part.tool_call_id: part
            for msg in persisted_snapshots[-1]
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        }
        self.assertIn("c-fast", persisted_returns)
        self.assertIn("c-slow", persisted_returns)
        self.assertIn("[truncated ", persisted_returns["c-fast"].model_response_str())
        self.assertLessEqual(len(persisted_returns["c-fast"].model_response_str()), 150)
        self.assertEqual(
            persisted_returns["c-slow"].content,
            {
                "interrupted": True,
                "error": "tool_call_timeout",
                "message": "Tool execution was skipped because the run stopped.",
            },
        )


class TestCompactionEndToEndDb(SharedDbTestCase):
    async def test_next_turn_loads_history_from_latest_summary_after_in_loop_compaction(
        self,
    ) -> None:
        # Turn 1 triggers mid-run compaction inside the real step loop + DB.
        model1 = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"x": 1}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=850,
                    output_tokens=20,
                ),
                _Turn(text="Turn 1 final answer.", input_tokens=90, output_tokens=10),
            ]
        )
        agent1: Agent[RunDeps, str] = Agent(model1, deps_type=RunDeps)

        @agent1.tool
        async def ping(ctx: RunContext[RunDeps], x: int) -> str:
            return f"pong:{x}"

        compactor = MagicMock()
        compactor.run = AsyncMock(
            return_value=_fake_compaction_result("Summary after step 1.")
        )

        async def run_turn(stream_id: str, prompt: str, agent: Agent, model: _FakeModel):
            events: list[dict[str, Any]] = []
            with (
                agent.override(model=model),
                patch("src.workflow.chat.chat_agent", return_value=agent),
                patch("src.workflow.compaction.compaction_agent", return_value=compactor),
                patch(
                    "src.workflow.loop.resolve_context_length",
                    new=AsyncMock(return_value=1_000),
                ),
            ):
                async for item in workflow_sse_source(
                    stream_id=stream_id,
                    prompt=prompt,
                    thread_id="c1",
                    user_id="u1",
                    user_message_parts=[{"type": "text", "text": prompt}],
                ):
                    if item != "[DONE]":
                        events.append(json.loads(item))
            return events

        turn1_events = await run_turn("u-msg-1", "First question", agent1, model1)
        compaction_events = [
            e for e in turn1_events if e.get("type") == "data-compaction"
        ]
        self.assertEqual(
            [e["data"]["status"] for e in compaction_events], ["start", "end"]
        )

        # DB contains the compacted early rows, the summary row, and the final answer.
        all_rows = await MessageRepository.list_chat_rows("c1")
        summary_rows = [r for r in all_rows if r.is_summary]
        self.assertEqual(len(summary_rows), 1)
        self.assertFalse(summary_rows[0].compacted)
        # UI still renders every message including the compaction card.
        ui_messages = to_chat_messages(all_rows)
        self.assertTrue(
            any(
                m.role == "data"
                and m.parts
                and m.parts[0].get("type") == "data-compaction"
                for m in ui_messages
            )
        )

        # Turn 2 loads history starting from the summary row + Turn 1's final answer.
        model2 = _FakeModel([_Turn(text="Turn 2 answer.", input_tokens=120, output_tokens=10)])
        agent2: Agent[RunDeps, str] = Agent(model2, deps_type=RunDeps)
        await run_turn("u-msg-2", "Second question", agent2, model2)

        turn2_input = model2.seen_requests[0]
        # Compacted step 1 tool call/return and original prompt are NOT replayed.
        all_tool_calls = [
            p
            for m in turn2_input
            if isinstance(m, ModelResponse)
            for p in m.parts
            if isinstance(p, ToolCallPart)
        ]
        self.assertEqual(all_tool_calls, [])
        # Summary and Turn 1 final answer ARE replayed before Turn 2's prompt.
        rendered = " | ".join(
            str(p.content)
            for m in turn2_input
            for p in m.parts
            if isinstance(p, (UserPromptPart, TextPart))
        )
        self.assertIn("Summary after step 1.", rendered)
        self.assertIn("Turn 1 final answer.", rendered)
        self.assertIn("Second question", rendered)
        self.assertNotIn("First question", rendered)

    async def test_resume_after_mid_run_compaction_loads_from_summary(self) -> None:
        from src.domain.chat_run.models import RunStart
        from src.domain.chat_run.repository import ChatRunRepository
        from src.workflow.run_record import build_step_records, build_user_message

        # Simulate a run that ran step 1 (tool call + return), compacted mid-run,
        # and then crashed before step 2.
        user_msg = build_user_message(
            message_id="run-crash", prompt="Original task", parts=None
        )
        await ChatRunRepository.start(
            RunStart(id="run-crash", chat_id="c1", user_id="u1", user_message=user_msg)
        )
        step_msgs = build_step_records(
            assistant_message_id="asst-crash",
            messages=_tool_step("tc-1", "huge result"),
        )
        await ChatRunRepository.save_steps(
            "run-crash", chat_id="c1", user_id="u1", messages=step_msgs
        )
        await MessageRepository.record_compaction(
            chat_id="c1",
            user_id="u1",
            summary_id="compaction:mid-crash",
            summary_content={
                "kind": "request",
                "parts": [
                    {
                        "part_kind": "user-prompt",
                        "content": "Summary of the conversation so far:\n\nMid-run summary.",
                    }
                ],
            },
        )
        await ChatRunRepository.interrupt_running("restarted")
        await ChatRunRepository.resume("run-crash")

        model = _FakeModel([_Turn(text="Resumed after compaction.", input_tokens=60, output_tokens=10)])
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        events: list[dict[str, Any]] = []
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch(
                "src.workflow.loop.resolve_context_length",
                new=AsyncMock(return_value=10_000),
            ),
        ):
            async for item in workflow_sse_source(
                stream_id="run-crash",
                prompt="",
                thread_id="c1",
                user_id="u1",
                user_message_parts=None,
                resume=True,
            ):
                if item != "[DONE]":
                    events.append(json.loads(item))

        self.assertEqual(len(model.seen_requests), 1)
        sent = model.seen_requests[0]
        self.assertEqual(len(sent), 1)
        self.assertIn("Mid-run summary.", sent[0].parts[0].content)
        self.assertTrue(
            any(
                e.get("type") == "data-run-status"
                and e["data"].get("status") == "completed"
                for e in events
            )
        )

    async def test_delayed_step_saved_after_compaction_stays_compacted(self) -> None:
        from src.domain.chat_run.repository import ChatRunRepository

        # Step 1 calls a tool; saving the tool-return step fails transiently
        # right before mid-run compaction runs. The next save replays that step;
        # it must land with `compacted = True` so history never replays an
        # orphaned tool return.
        model = _FakeModel(
            [
                _Turn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"x": 1}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=850,
                    output_tokens=20,
                ),
                _Turn(text="Final answer after recovery.", input_tokens=80, output_tokens=10),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], x: int) -> str:
            return f"pong:{x}"

        compactor = MagicMock()
        compactor.run = AsyncMock(
            return_value=_fake_compaction_result("Summary covering tc-1 and pong:1.")
        )

        real_save_steps = ChatRunRepository.save_steps
        save_calls = 0

        async def flaky_save_steps(run_id: str, **kwargs: Any) -> None:
            nonlocal save_calls
            save_calls += 1
            # 1st call saves ModelResponse(tool_call); 2nd call (tool_return)
            # fails right before compaction triggers.
            if save_calls == 2:
                raise RuntimeError("transient db error")
            await real_save_steps(run_id, **kwargs)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
            patch(
                "src.workflow.loop.resolve_context_length",
                new=AsyncMock(return_value=1_000),
            ),
            patch(
                "src.workflow.runner.ChatRunRepository.save_steps",
                side_effect=flaky_save_steps,
            ),
            self.assertLogs("src.workflow.runner", level="ERROR"),
        ):
            async for _ in workflow_sse_source(
                stream_id="u-msg-flaky",
                prompt="Run tool",
                thread_id="c1",
                user_id="u1",
                user_message_parts=[{"type": "text", "text": "Run tool"}],
            ):
                pass

        all_rows = await MessageRepository.list_chat_rows("c1")
        by_seq_assistant = {r.seq: r for r in all_rows if r.role == "assistant"}
        # Step 1 tool call (seq 1) and delayed tool return (seq 2) are both compacted.
        self.assertTrue(by_seq_assistant[1].compacted)
        self.assertTrue(by_seq_assistant[2].compacted)
        # Step 2 final answer (seq 3) stays uncompacted.
        self.assertFalse(by_seq_assistant[3].compacted)

        # Next turn's history contains ONLY the summary and step 2's final answer.
        history_rows = await MessageRepository.list_history_rows("c1")
        self.assertEqual(len(history_rows), 2)
        self.assertTrue(history_rows[0].is_summary)
        self.assertEqual(history_rows[1].id, by_seq_assistant[3].id)


if __name__ == "__main__":
    unittest.main()
