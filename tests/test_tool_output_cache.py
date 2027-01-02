"""Unit tests for child-run spill buffer sharing and spill object caching."""

from __future__ import annotations

import asyncio
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from src.core.storage.keys import tool_output_key
from src.core.tool_output_cache import (
    SpillObjectCache,
    clear_spill_object_cache,
    get_spill_object_cache,
)
from src.core.tool_output_spill import (
    ToolOutputSpillBuffer,
    resolve_tool_output,
    spill_tool_output,
)
from src.deps import RunDeps
from src.workflow.subagents import run_subagent


class TestSubagentSharedSpillBuffer(unittest.IsolatedAsyncioTestCase):
    async def test_incognito_analyst_subagent_reads_parent_in_memory_spill(
        self,
    ) -> None:
        buffer = ToolOutputSpillBuffer()
        await spill_tool_output(
            raw_text="header\n" + ("filler\n" * 40) + "ANALYST_TAIL_SECRET_88",
            tool_name="mcp__docs__fetch",
            tool_call_id="tc-parent-incog",
            chat_id="incog-chat-1",
            user_id="user-1",
            incognito=True,
            buffer=buffer,
            is_untrusted=True,
        )

        call_count = 0

        def model_fn(messages, info: AgentInfo) -> ModelResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read_tool_output",
                            args={
                                "tool_call_id": "tc-parent-incog",
                                "grep": "ANALYST_TAIL_SECRET_88",
                                "context_lines": 0,
                            },
                            tool_call_id="tc-child-read",
                        )
                    ]
                )
            tool_ret = next(
                part.model_response_str()
                for msg in reversed(messages)
                for part in getattr(msg, "parts", ())
                if getattr(part, "part_kind", None) == "tool-return"
            )
            return ModelResponse(parts=[TextPart(content=f"Saw: {tool_ret}")])

        parent_deps = RunDeps(
            thread_id="incog-chat-1",
            resource_id="user-1",
            incognito=True,
            run_id="parent-run-1",
            abort_event=asyncio.Event(),
            event_queue=asyncio.Queue(),
            persist_child_runs=False,
            tool_output_buffer=buffer,
            tool_output_max_chars=2_000,
        )
        ctx = SimpleNamespace(deps=parent_deps, tool_call_id="tc-task-1")
        result = await run_subagent(
            ctx,  # type: ignore[arg-type]
            description="Inspect spilled output",
            prompt="Read tc-parent-incog for ANALYST_TAIL_SECRET_88",
            agent_type="analyst",
            model_override=FunctionModel(model_fn),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.status, "completed")
        self.assertIn("ANALYST_TAIL_SECRET_88", result.answer or "")


class _CountingStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.puts = 0
        self.gets = 0

    async def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        self.puts += 1
        self.objects[key] = body

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        self.gets += 1
        return self.objects[key]


class TestSpillObjectCacheAndWriteback(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        clear_spill_object_cache()

    def tearDown(self) -> None:
        clear_spill_object_cache()

    def test_lru_cache_evicts_least_recently_used_and_respects_budget(self) -> None:
        cache = SpillObjectCache(max_bytes=10)
        cache.put("k1", "aaaaa")
        cache.put("k2", "bbbbb")
        # Touch k1 so k2 becomes LRU.
        self.assertEqual(cache.get("k1"), "aaaaa")
        cache.put("k3", "ccccc")
        self.assertEqual(cache.get("k1"), "aaaaa")
        self.assertIsNone(cache.get("k2"))
        self.assertEqual(cache.get("k3"), "ccccc")
        # Oversized single entry is ignored without evicting existing entries.
        cache.put("huge", "x" * 20)
        self.assertIsNone(cache.get("huge"))
        self.assertEqual(cache.get("k1"), "aaaaa")

    async def test_intra_run_writeback_and_cross_turn_cache_avoid_repeat_downloads(
        self,
    ) -> None:
        storage = _CountingStorage()
        key = tool_output_key("oid-cached-1")
        storage.objects[key] = b"FULL_PAYLOAD_CACHED"
        find_key_mock = AsyncMock(return_value=key)

        # Turn 1 (cold cache): downloads from S3 once and writes back to both
        # per-run buffer and process-wide SpillObjectCache.
        turn1_buffer = ToolOutputSpillBuffer()
        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                find_key_mock,
            ),
        ):
            first = await resolve_tool_output(
                chat_id="chat-1",
                incognito=False,
                buffer=turn1_buffer,
                tool_call_id="tc-cache-1",
            )
            second = await resolve_tool_output(
                chat_id="chat-1",
                incognito=False,
                buffer=turn1_buffer,
                tool_call_id="tc-cache-1",
            )
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert first is not None and second is not None
        self.assertEqual(first.text, "FULL_PAYLOAD_CACHED")
        self.assertEqual(second.text, "FULL_PAYLOAD_CACHED")
        self.assertEqual(storage.gets, 1)
        # Second call in the same run hits turn1_buffer without touching DB.
        self.assertEqual(find_key_mock.await_count, 1)

        # Turn 2 (fresh buffer): checks chat ACL in DB, serves bytes from
        # SpillObjectCache with zero additional S3 downloads.
        turn2_buffer = ToolOutputSpillBuffer()
        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.find_tool_output_key",
                find_key_mock,
            ),
        ):
            third = await resolve_tool_output(
                chat_id="chat-1",
                incognito=False,
                buffer=turn2_buffer,
                tool_call_id="tc-cache-1",
            )
        self.assertIsNotNone(third)
        assert third is not None
        self.assertEqual(third.text, "FULL_PAYLOAD_CACHED")
        self.assertEqual(storage.gets, 1)
        self.assertEqual(find_key_mock.await_count, 2)

        # Foreign chat is still denied even though key is warm in SpillObjectCache.
        with (
            patch(
                "src.core.tool_output_spill.FileRepository.has_key",
                new=AsyncMock(return_value=False),
            ) as has_key_mock,
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
        ):
            denied = await resolve_tool_output(
                chat_id="chat-other",
                incognito=False,
                buffer=ToolOutputSpillBuffer(),
                tool_output_id="oid-cached-1",
            )
        self.assertIsNone(denied)
        has_key_mock.assert_awaited_once_with(key, chat_id="chat-other")

    async def test_spill_populates_cache_for_normal_chats_and_skips_incognito(
        self,
    ) -> None:
        storage = _CountingStorage()
        with (
            patch("src.core.tool_output_spill.get_storage", return_value=storage),
            patch(
                "src.core.tool_output_spill.FileRepository.create",
                new=AsyncMock(return_value=uuid.uuid4()),
            ),
            patch(
                "src.core.tool_output_spill.FileRepository.attach",
                new=AsyncMock(),
            ),
        ):
            normal = await spill_tool_output(
                raw_text="persisted-body",
                tool_name="mcp__srv__get",
                tool_call_id="tc-norm",
                chat_id="chat-norm",
                user_id="user-1",
                incognito=False,
                buffer=ToolOutputSpillBuffer(),
            )
            incog = await spill_tool_output(
                raw_text="incognito-body",
                tool_name="mcp__srv__get",
                tool_call_id="tc-incog",
                chat_id="chat-incog",
                user_id="user-1",
                incognito=True,
                buffer=ToolOutputSpillBuffer(),
            )
        self.assertIsNotNone(normal.s3_key)
        assert normal.s3_key is not None
        self.assertEqual(get_spill_object_cache().get(normal.s3_key), "persisted-body")
        self.assertIsNone(incog.s3_key)
        self.assertEqual(
            get_spill_object_cache().total_bytes, len(b"persisted-body")
        )
