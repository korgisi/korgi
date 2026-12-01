from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.usage import RunUsage

from src.core.chat_model import default_chat_model
from src.deps import RunDeps
from src.workflow.chat import run_chat_turn
from src.workflow.state import WorkflowDeps


def _drain(queue: asyncio.Queue) -> list[dict]:
    events: list[dict] = []
    while not queue.empty():
        events.append(json.loads(queue.get_nowait()))
    return events


class TestChatTurn(unittest.IsolatedAsyncioTestCase):
    async def test_streams_tool_events_and_persists_tool_calls(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        abort_event = asyncio.Event()
        tool_calls_collector: dict[str, dict] = {}
        usage_collector: list[dict] = []
        final_text_collector: list[str] = []

        deps = WorkflowDeps(
            event_queue=queue,
            abort_event=abort_event,
            thread_id="thread-1",
            resource_id=None,
            prompt="prompt",
            context_instructions="ctx",
            final_text_collector=final_text_collector,
            tool_calls_collector=tool_calls_collector,
            usage_collector=usage_collector,
        )

        step = 0

        async def fake_stream(messages, info: AgentInfo):
            nonlocal step
            step += 1
            if step == 1:
                yield {
                    0: DeltaToolCall(
                        name="weather",
                        json_args=json.dumps({"location": "Amsterdam"}),
                        tool_call_id="call_1",
                    )
                }
            else:
                yield "Weather is "
                yield "sunny."

        fake_model = FunctionModel(stream_function=fake_stream)
        agent: Agent[RunDeps, str] = Agent(
            fake_model,
            deps_type=RunDeps,
        )

        @agent.tool_plain
        def weather(location: str) -> dict[str, str]:
            return {"forecast": "sunny"}

        with (
            agent.override(model=fake_model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            await run_chat_turn(deps)

        self.assertEqual("".join(final_text_collector), "Weather is sunny.")
        self.assertEqual(
            tool_calls_collector,
            {
                "call_1": {
                    "toolCallId": "call_1",
                    "toolName": "weather",
                    "input": {"location": "Amsterdam"},
                    "output": {"forecast": "sunny"},
                }
            },
        )
        # One usage record per model step (tool call step + final answer step).
        self.assertEqual(len(usage_collector), 2)
        self.assertEqual([u["model"] for u in usage_collector], [default_chat_model()] * 2)
        self.assertEqual([u["requests"] for u in usage_collector], [1, 1])
        self.assertEqual([u["toolCalls"] for u in usage_collector], [1, 0])

        events = _drain(queue)
        self.assertEqual(
            events[0],
            {"type": "data-step", "data": {"step": "chat", "status": "start"}},
        )
        types = [e["type"] for e in events]
        self.assertIn("tool-input-available", types)
        self.assertIn("tool-output-available", types)
        self.assertIn("text-start", types)
        self.assertIn("text-delta", types)
        self.assertIn("text-end", types)
        self.assertEqual(
            events[-1], {"type": "data-step", "data": {"step": "chat", "status": "end"}}
        )

    async def test_overrides_main_agent_model_per_turn(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        deps = WorkflowDeps(
            event_queue=queue,
            abort_event=asyncio.Event(),
            thread_id="thread-1",
            resource_id=None,
            prompt="prompt",
            context_instructions="ctx",
            final_text_collector=[],
            tool_calls_collector={},
            usage_collector=[],
            chat_model="openrouter:~anthropic/claude-sonnet-latest",
        )

        end_node = MagicMock()
        fake_agent_run = MagicMock()
        fake_agent_run.next_node = end_node
        fake_agent_run.result = MagicMock(output="", usage=lambda: RunUsage())
        iter_cm = MagicMock()
        iter_cm.__aenter__ = AsyncMock(return_value=fake_agent_run)
        iter_cm.__aexit__ = AsyncMock(return_value=None)
        fake_agent = MagicMock()
        fake_agent.iter = MagicMock(return_value=iter_cm)

        with (
            patch("src.workflow.chat.chat_agent", return_value=fake_agent),
            patch(
                "src.workflow.loop.Agent.is_end_node",
                side_effect=lambda node: node is end_node,
            ),
        ):
            await run_chat_turn(deps)

        kwargs = fake_agent.iter.call_args.kwargs
        self.assertEqual(
            kwargs["model"],
            "openrouter:~anthropic/claude-sonnet-latest",
        )


class TestChatTurnAbort(unittest.IsolatedAsyncioTestCase):
    async def test_abort_listener_cancels_chat_run(self) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        abort_event = asyncio.Event()
        final_text_collector: list[str] = []
        tool_calls_collector: dict[str, dict] = {}
        usage_collector: list[dict] = []

        deps = WorkflowDeps(
            event_queue=queue,
            abort_event=abort_event,
            thread_id="thread-1",
            resource_id=None,
            prompt="prompt",
            context_instructions="ctx",
            final_text_collector=final_text_collector,
            tool_calls_collector=tool_calls_collector,
            usage_collector=usage_collector,
        )

        agent_cancelled = asyncio.Event()

        async def _blocked_iter(*args, **kwargs):
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                agent_cancelled.set()
                raise

        fake_agent = MagicMock()
        iter_cm = MagicMock()
        iter_cm.__aenter__ = AsyncMock(side_effect=_blocked_iter)
        iter_cm.__aexit__ = AsyncMock(return_value=None)
        fake_agent.iter = MagicMock(return_value=iter_cm)

        with patch("src.workflow.chat.chat_agent", return_value=fake_agent):
            task = asyncio.create_task(run_chat_turn(deps))
            await asyncio.sleep(0.05)
            abort_event.set()
            await task

        self.assertTrue(agent_cancelled.is_set())

        events = _drain(queue)
        step_events = [e for e in events if e["type"] == "data-step"]
        self.assertEqual(
            step_events,
            [
                {"type": "data-step", "data": {"step": "chat", "status": "start"}},
                {"type": "data-step", "data": {"step": "chat", "status": "end"}},
            ],
        )


if __name__ == "__main__":
    unittest.main()
