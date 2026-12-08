"""Unit tests for per-turn `TurnTokenBudget` historical context exclusion."""

from __future__ import annotations

import asyncio
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.run_limits import RunLimits
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_COMPLETED, STOP_BUDGET, STOP_END_TURN
from src.workflow.loop import run_step_loop
from src.workflow.payloads import TurnTokenBudget, total_tokens
from src.workflow.state import WorkflowDeps


class TestTurnTokenBudgetUnit(unittest.TestCase):
    def test_seed_resumed_usage_excludes_only_main_agent_history_share(self) -> None:
        budget = TurnTokenBudget.from_token_estimates(
            prior_history_tokens=9_900,
            current_turn_tokens=100,
        )
        self.assertTrue(budget.has_prior_history)
        self.assertAlmostEqual(budget.history_share, 0.99)

        usage_entries = [
            {
                "agent": "chat",
                "model": "m",
                "tokens": {"input": 10_000, "output": 200, "total": 10_200},
            },
            {
                "agent": "subagent:analyst",
                "model": "m",
                "tokens": {"input": 400, "output": 100, "total": 500},
            },
        ]
        budget.seed_resumed_usage(usage_entries, "chat")
        # 9900 excluded from the prior main call; subagent call is kept in full.
        self.assertEqual(budget.in_flight_tokens(usage_entries), 300 + 500)


class TestStepLoopHistoryTokenExclusion(unittest.IsolatedAsyncioTestCase):
    def _make_deps(
        self,
        *,
        prompt: str = "What next?",
        message_history: list[ModelMessage] | None = None,
        limits: RunLimits,
        context_length: int = 200_000,
        prune_protect_tokens: int | None = None,
    ) -> WorkflowDeps:
        return WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            run_id="run-1",
            prompt=prompt,
            context_instructions="ctx",
            final_text_collector=[],
            message_history=list(message_history or []),
            context_length=context_length,
            prune_protect_tokens=prune_protect_tokens,
            limits=limits,
        )

    def _make_agent(
        self, model: ScriptedModel, seen: list[str]
    ) -> Agent[RunDeps, str]:
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], label: str) -> str:
            seen.append(label)
            return f"pong:{label}"

        return agent

    async def test_large_history_completes_when_in_flight_tokens_within_budget(
        self,
    ) -> None:
        # ~50_000 estimated historical tokens ("h" * 200_000) across prior turns.
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="h" * 200_000)]),
            ModelResponse(parts=[TextPart(content="Prior reply")]),
        ]
        tool_seen: list[str] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "1"}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=50_020,
                    output_tokens=200,
                ),
                ScriptedTurn(
                    text="Done cleanly.",
                    input_tokens=50_250,
                    output_tokens=300,
                ),
            ]
        )
        deps = self._make_deps(
            message_history=history,
            limits=RunLimits(
                max_steps=10,
                max_tokens=5_000,
                max_cost_usd=Decimal(10),
                timeout_seconds=60.0,
            ),
        )
        agent = self._make_agent(model, tool_seen)

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(tool_seen, ["1"])
        # Raw provider tokens stay intact in usage_collector.
        self.assertEqual(total_tokens(deps.usage_collector), 100_770)

    async def test_large_history_still_stops_when_in_flight_tokens_exceed_budget(
        self,
    ) -> None:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="h" * 200_000)]),
            ModelResponse(parts=[TextPart(content="Prior reply")]),
        ]
        tool_seen: list[str] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "1"}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=50_020,
                    output_tokens=600,
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "2"}, tool_call_id="tc-2"
                        )
                    ],
                    input_tokens=50_700,
                    output_tokens=500,
                ),
                ScriptedTurn(text="Should not run"),
            ]
        )
        deps = self._make_deps(
            message_history=history,
            limits=RunLimits(
                max_steps=10,
                max_tokens=1_000,
                max_cost_usd=Decimal(10),
                timeout_seconds=60.0,
            ),
        )
        agent = self._make_agent(model, tool_seen)

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_BUDGET)
        self.assertEqual(model.calls, 2)
        self.assertEqual(tool_seen, ["1"])
        self.assertIn("token limit", "".join(deps.final_text_collector))

    async def test_large_current_prompt_with_tiny_history_counts_toward_budget(
        self,
    ) -> None:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="hi")]),
            ModelResponse(parts=[TextPart(content="hello")]),
        ]
        tool_seen: list[str] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "1"}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=2_000,
                    output_tokens=100,
                ),
                ScriptedTurn(text="Should not run"),
            ]
        )
        deps = self._make_deps(
            prompt="p" * 8_000,
            message_history=history,
            limits=RunLimits(
                max_steps=10,
                max_tokens=1_500,
                max_cost_usd=Decimal(10),
                timeout_seconds=60.0,
            ),
        )
        agent = self._make_agent(model, tool_seen)

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_BUDGET)
        self.assertEqual(model.calls, 1)
        self.assertEqual(tool_seen, [])
        self.assertIn("token limit", "".join(deps.final_text_collector))

    async def test_mid_turn_compaction_resets_history_baseline(self) -> None:
        # Prior history ~700 estimated tokens ("h" * 2_800), prompt ~25 tokens ("p" * 100).
        # Context window = 1_000 (threshold = 800). Step 1 returns 820 input + 30 output
        # -> triggers mid-turn compaction. Step 2 after compaction has 80 input + 15 output.
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="h" * 2_800)]),
            ModelResponse(parts=[TextPart(content="Prior summary")]),
        ]
        tool_seen: list[str] = []
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "1"}, tool_call_id="tc-1"
                        )
                    ],
                    input_tokens=820,
                    output_tokens=30,
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping", args={"label": "2"}, tool_call_id="tc-2"
                        )
                    ],
                    input_tokens=180,
                    output_tokens=40,
                ),
                ScriptedTurn(text="Should stop after step 2"),
            ]
        )
        deps = self._make_deps(
            prompt="p" * 100,
            message_history=history,
            context_length=1_000,
            prune_protect_tokens=100,
            limits=RunLimits(
                max_steps=10,
                max_tokens=300,
                max_cost_usd=Decimal(10),
                timeout_seconds=60.0,
            ),
        )
        agent = self._make_agent(model, tool_seen)

        compaction_result = SimpleNamespace(
            output="Compacted summary.",
            new_messages=list,
            usage=lambda: RunUsage(requests=1, input_tokens=40, output_tokens=20),
        )
        compactor = MagicMock()
        compactor.run = AsyncMock(return_value=compaction_result)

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

        # Step 1 in-flight: ~820 - ~791 + 30 = ~59
        # Compaction: 40 + 20 = 60
        # Step 2 (after reset_after_compaction): full 180 + 40 = 220 (total ~339 >= 300)
        # If baseline were NOT reset, Step 2 would subtract 180 leaving ~119 < 300.
        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_BUDGET)
        self.assertEqual(model.calls, 2)
        self.assertEqual(tool_seen, ["1"])


if __name__ == "__main__":
    unittest.main()
