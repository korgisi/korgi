"""Unit tests for child-run spill buffer sharing and spill object caching."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from src.core.tool_output_spill import ToolOutputSpillBuffer, spill_tool_output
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
