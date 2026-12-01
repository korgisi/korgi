"""Unit tests for the controlled agent step loop: step decisions, limits,
per-step persistence, resume planning, and tool idempotency with a fake model."""

from __future__ import annotations

import asyncio
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    RetryPromptPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.run_limits import RunLimits
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    STOP_BUDGET,
    STOP_DOOM_LOOP,
    STOP_END_TURN,
    STOP_ERROR,
    STOP_MAX_STEPS,
    STOP_TIMEOUT,
    STOP_USER_ABORT,
)
from src.tools.idempotency import tool_idempotency_key
from src.tools.schedule_follow_up import (
    ScheduledFollowUpSuccess,
    schedule_follow_up,
)
from src.workflow.loop import run_step_loop
from src.workflow.resume import plan_resume
from src.workflow.state import SteeringMessage, WorkflowDeps
from src.workflow.step_decision import (
    DOOM_LOOP_NOTICE,
    MAX_COST_NOTICE,
    MAX_STEPS_NOTICE,
    MAX_TOKENS_NOTICE,
    TIMEOUT_NOTICE,
    TOOL_FAILURES_NOTICE,
    CompactContext,
    ContinueStep,
    PendingToolRequest,
    StepState,
    StopRun,
    WaitForUser,
    check_tool_execution_limits,
    decide_next_step,
)
from src.workflow.tool_errors import ToolErrorRepair
from evals.harness.scripted import ScriptedModel as _ScriptedModel
from evals.harness.scripted import ScriptedTurn as _ScriptedTurn
from src.workflow.tool_guards import (
    consecutive_failed_tool_steps,
    repeats_identical_tool_call,
    tool_call_signature,
)


class TestStepDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.limits = RunLimits(
            max_steps=5,
            max_tokens=1_000,
            max_cost_usd=Decimal("0.50"),
            timeout_seconds=60.0,
        )

    def _state(self, **overrides: Any) -> StepState:
        base: dict[str, Any] = dict(
            steps=1,
            total_tokens=100,
            cost_usd=Decimal("0.01"),
            elapsed_seconds=1.0,
            has_tool_calls=True,
        )
        base.update(overrides)
        return StepState(**base)

    def test_continues_when_tool_calls_and_within_limits(self) -> None:
        self.assertEqual(decide_next_step(self._state(), self.limits), ContinueStep())

    def test_stops_with_end_turn_when_no_tool_calls(self) -> None:
        self.assertEqual(
            decide_next_step(self._state(has_tool_calls=False), self.limits),
            StopRun(STOP_END_TURN),
        )

    def test_compacts_when_requested_and_within_limits(self) -> None:
        self.assertEqual(
            decide_next_step(self._state(needs_compaction=True), self.limits),
            CompactContext(),
        )

    def test_waits_for_user_when_pending_requests_present(self) -> None:
        req = PendingToolRequest(
            kind="permission",
            tool_call_id="c1",
            tool_name="mcp__github__create_issue",
            payload={"args": {}},
        )
        self.assertEqual(
            decide_next_step(self._state(pending_requests=(req,)), self.limits),
            WaitForUser((req,)),
        )

    def test_abort_beats_everything(self) -> None:
        self.assertEqual(
            decide_next_step(
                self._state(aborted=True, has_tool_calls=False), self.limits
            ),
            StopRun(STOP_USER_ABORT),
        )

    def test_stops_for_each_limit_with_right_reason_and_notice(self) -> None:
        self.assertEqual(
            decide_next_step(self._state(steps=5), self.limits),
            StopRun(STOP_MAX_STEPS, MAX_STEPS_NOTICE),
        )
        self.assertEqual(
            decide_next_step(self._state(total_tokens=1_000), self.limits),
            StopRun(STOP_BUDGET, MAX_TOKENS_NOTICE),
        )
        self.assertEqual(
            decide_next_step(self._state(cost_usd=Decimal("0.50")), self.limits),
            StopRun(STOP_BUDGET, MAX_COST_NOTICE),
        )
        self.assertEqual(
            decide_next_step(self._state(elapsed_seconds=60.0), self.limits),
            StopRun(STOP_TIMEOUT, TIMEOUT_NOTICE),
        )
        self.assertEqual(
            decide_next_step(self._state(doom_loop=True), self.limits),
            StopRun(STOP_DOOM_LOOP, DOOM_LOOP_NOTICE),
        )

    def test_stops_with_error_after_consecutive_tool_failures(self) -> None:
        limits = RunLimits(
            max_steps=5,
            max_tokens=1_000,
            max_cost_usd=Decimal("0.50"),
            timeout_seconds=60.0,
            max_tool_failures=3,
        )
        self.assertEqual(
            decide_next_step(self._state(consecutive_tool_failures=3), limits),
            StopRun(STOP_ERROR, TOOL_FAILURES_NOTICE),
        )
        self.assertEqual(
            decide_next_step(self._state(consecutive_tool_failures=2), limits),
            ContinueStep(),
        )

    def test_check_tool_execution_limits_doom_loop_and_abort_precedence(self) -> None:
        self.assertEqual(
            check_tool_execution_limits(
                total_tokens=0,
                cost_usd=Decimal("0"),
                elapsed_seconds=0.0,
                limits=self.limits,
                doom_loop=True,
            ),
            StopRun(STOP_DOOM_LOOP, DOOM_LOOP_NOTICE),
        )
        self.assertEqual(
            check_tool_execution_limits(
                total_tokens=0,
                cost_usd=Decimal("0"),
                elapsed_seconds=0.0,
                limits=self.limits,
                aborted=True,
                doom_loop=True,
            ),
            StopRun(STOP_USER_ABORT),
        )


class TestToolGuards(unittest.TestCase):
    def test_signature_ignores_dict_key_order(self) -> None:
        a = ToolCallPart(tool_name="ping", args={"a": 1, "b": 2}, tool_call_id="1")
        b = ToolCallPart(tool_name="ping", args='{"b": 2, "a": 1}', tool_call_id="2")
        self.assertEqual(tool_call_signature(a), tool_call_signature(b))
        self.assertNotEqual(
            tool_call_signature(a),
            tool_call_signature(
                ToolCallPart(tool_name="other", args={"a": 1, "b": 2}, tool_call_id="3")
            ),
        )

    def test_repeats_identical_tool_call_needs_three_in_a_row(self) -> None:
        def response(*labels: str) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ping",
                        args={"label": label},
                        tool_call_id=f"id-{label}-{i}",
                    )
                    for i, label in enumerate(labels)
                ]
            )

        self.assertFalse(repeats_identical_tool_call([response("x"), response("x")]))
        self.assertTrue(
            repeats_identical_tool_call([response("x"), response("x"), response("x")])
        )
        self.assertTrue(repeats_identical_tool_call([response("x", "x", "x")]))
        self.assertFalse(
            repeats_identical_tool_call(
                [response("x"), response("x"), response("x"), response("y")]
            )
        )

    def test_consecutive_failed_tool_steps(self) -> None:
        def failed() -> ModelRequest:
            return ModelRequest(
                parts=[
                    RetryPromptPart(content="bad", tool_name="ping", tool_call_id="c")
                ]
            )

        def ok() -> ModelRequest:
            return ModelRequest(
                parts=[ToolReturnPart(tool_name="ping", content="ok", tool_call_id="c")]
            )

        prompt = ModelRequest(parts=[UserPromptPart(content="hi")])
        output_retry = ModelRequest(parts=[RetryPromptPart(content="schema")])
        mixed = ModelRequest(
            parts=[
                ToolReturnPart(tool_name="ping", content="ok", tool_call_id="a"),
                RetryPromptPart(content="bad", tool_name="ping", tool_call_id="b"),
            ]
        )
        self.assertEqual(consecutive_failed_tool_steps([prompt, failed(), failed()]), 2)
        self.assertEqual(
            consecutive_failed_tool_steps([prompt, failed(), ok(), failed()]), 1
        )
        self.assertEqual(consecutive_failed_tool_steps([prompt, failed(), mixed]), 0)
        self.assertEqual(
            consecutive_failed_tool_steps([prompt, failed(), output_retry, prompt]), 1
        )



class TestPlanResume(unittest.TestCase):
    def test_completed_tool_call_is_not_cutoff(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="hi")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="calculate", args={"x": 1}, tool_call_id="c1")]
            ),
            ModelRequest(
                parts=[ToolReturnPart(tool_name="calculate", content="2", tool_call_id="c1")]
            ),
        ]
        plan = plan_resume(messages)
        self.assertFalse(plan.already_completed)
        self.assertIsNone(plan.interrupted_request)
        self.assertEqual(plan.mcp_ask_requests, ())

    def test_cutoff_builtin_tool_becomes_interrupted_return(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="remind me")]),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="schedule_follow_up",
                        args={"title": "Ping"},
                        tool_call_id="c1",
                    )
                ]
            ),
        ]
        plan = plan_resume(messages)
        self.assertFalse(plan.already_completed)
        self.assertEqual(plan.mcp_ask_requests, ())
        assert plan.interrupted_request is not None
        (part,) = plan.interrupted_request.parts
        self.assertIsInstance(part, ToolReturnPart)
        self.assertEqual(part.tool_call_id, "c1")
        self.assertTrue(part.content["interrupted"])

    def test_cutoff_non_readonly_mcp_tool_becomes_permission_ask(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="post message")]),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="mcp__slack__post_message",
                        args='{"channel":"#ops","text":"hi"}',
                        tool_call_id="c-mcp",
                    )
                ]
            ),
        ]
        plan = plan_resume(messages)
        self.assertIsNone(plan.interrupted_request)
        self.assertEqual(len(plan.mcp_ask_requests), 1)
        ask = plan.mcp_ask_requests[0]
        self.assertEqual((ask.kind, ask.tool_call_id, ask.tool_name), (
            "permission",
            "c-mcp",
            "mcp__slack__post_message",
        ))
        self.assertEqual(ask.payload["args"], {"channel": "#ops", "text": "hi"})

    def test_cutoff_readonly_mcp_tool_is_interrupted_not_ask(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="search")]),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="mcp__docs__search",
                        args={"q": "api"},
                        tool_call_id="c-ro",
                    )
                ]
            ),
        ]
        plan = plan_resume(
            messages,
            tool_metadata={"mcp__docs__search": {"readOnlyHint": True}},
        )
        self.assertEqual(plan.mcp_ask_requests, ())
        assert plan.interrupted_request is not None
        self.assertEqual(plan.interrupted_request.parts[0].tool_call_id, "c-ro")

    def test_final_model_response_without_tool_calls_is_already_completed(self) -> None:
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="hi")]),
            ModelResponse(parts=[TextPart(content="hello!")]),
        ]
        plan = plan_resume(messages)
        self.assertTrue(plan.already_completed)


class TestStepLoopWithFakeModel(unittest.IsolatedAsyncioTestCase):
    def _make_deps(
        self,
        *,
        limits: RunLimits | None = None,
        persist_steps=None,
    ) -> WorkflowDeps:
        return WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            run_id="run-1",
            prompt="Do the task",
            context_instructions="",
            final_text_collector=[],
            tool_calls_collector={},
            usage_collector=[],
            persist_steps=persist_steps,
            limits=limits,
        )

    def _make_agent(self, model: _ScriptedModel, tool_calls_seen: list[str], *, tool_delay: float = 0.0) -> Agent[RunDeps, str]:
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], label: str) -> str:
            if tool_delay:
                await asyncio.sleep(tool_delay)
            tool_calls_seen.append(label)
            return f"pong:{label}"

        return agent

    async def _run_loop(
        self,
        deps: WorkflowDeps,
        agent: Agent[RunDeps, str],
        model: _ScriptedModel,
        **kwargs: Any,
    ):
        async def on_delta(tid: str, delta: str) -> None:
            deps.final_text_collector.append(delta)

        with agent.override(model=model):
            return await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
                on_text_delta=on_delta,
                **kwargs,
            )

    async def test_persists_each_step_immediately_as_it_completes(self) -> None:
        snapshots: list[list[str]] = []
        tool_seen: list[str] = []

        async def persist(messages: list) -> None:
            snapshots.append([m.kind for m in messages[1:]])

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ping",
                            args={"label": "a"},
                            tool_call_id="tc-1",
                        )
                    ]
                ),
                _ScriptedTurn(text="All done."),
            ]
        )
        deps = self._make_deps(persist_steps=persist)
        agent = self._make_agent(model, tool_seen)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(tool_seen, ["a"])
        # 1st persist: step 1 ModelResponse (before tool runs)
        # 2nd persist: step 1 ModelRequest (tool return, before step 2 model call)
        # 3rd persist: step 2 final ModelResponse
        self.assertEqual(
            snapshots,
            [
                ["response"],
                ["response", "request"],
                ["response", "request", "response"],
            ],
        )

    async def test_max_steps_limit_stops_with_readable_message(self) -> None:
        tool_seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"label": "1"}, tool_call_id="tc-1")
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"label": "2"}, tool_call_id="tc-2")
                    ]
                ),
                _ScriptedTurn(text="Should never reach step 3"),
            ]
        )
        deps = self._make_deps(
            limits=RunLimits(
                max_steps=2,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            )
        )
        agent = self._make_agent(model, tool_seen)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_MAX_STEPS)
        self.assertEqual(model.calls, 2)
        self.assertEqual(tool_seen, ["1", "2"])
        self.assertIn("maximum number of steps", "".join(deps.final_text_collector))
        self.assertIsInstance(result.messages[-1], ModelResponse)
        self.assertIn("maximum number of steps", result.messages[-1].parts[0].content)

    async def test_max_tokens_limit_stops_with_budget_reason_and_notice(self) -> None:
        tool_seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"label": "1"}, tool_call_id="tc-1")
                    ],
                    input_tokens=60,
                    output_tokens=40,
                ),
                _ScriptedTurn(text="Should not run"),
            ]
        )
        deps = self._make_deps(
            limits=RunLimits(
                max_steps=10,
                max_tokens=100,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            )
        )
        agent = self._make_agent(model, tool_seen)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_BUDGET)
        self.assertEqual(model.calls, 1)
        self.assertIn("token limit", "".join(deps.final_text_collector))

    async def test_max_cost_limit_stops_with_budget_reason_and_skips_extra_tools(self) -> None:
        tool_seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"label": "1"}, tool_call_id="tc-1")
                    ],
                    cost_usd=0.25,
                ),
                _ScriptedTurn(text="Should never run"),
            ]
        )
        deps = self._make_deps(
            limits=RunLimits(
                max_steps=10,
                max_tokens=100_000,
                max_cost_usd=Decimal("0.20"),
                timeout_seconds=60.0,
            )
        )
        agent = self._make_agent(model, tool_seen)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_BUDGET)
        self.assertEqual(model.calls, 1)
        # Cost exceeded on step 1, so step 1's tool is skipped rather than spending more.
        self.assertEqual(tool_seen, [])
        self.assertIn("cost limit", "".join(deps.final_text_collector))
        # Stored history closes the unexecuted tool call cleanly before the notice.
        self.assertEqual([m.kind for m in result.messages], ["response", "request", "response"])

    async def test_timeout_limit_stops_slow_model_with_timeout_reason(self) -> None:
        tool_seen: list[str] = []
        model = _ScriptedModel([_ScriptedTurn(text="Too slow", delay=0.5)])
        deps = self._make_deps(
            limits=RunLimits(
                max_steps=10,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=0.05,
            )
        )
        agent = self._make_agent(model, tool_seen)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_TIMEOUT)
        self.assertIn("time limit", "".join(deps.final_text_collector))

    async def test_timeout_during_tool_execution_closes_tool_calls_cleanly(self) -> None:
        tool_seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="ping", args={"label": "slow"}, tool_call_id="tc-slow")
                    ]
                ),
                _ScriptedTurn(text="Never reached"),
            ]
        )
        deps = self._make_deps(
            limits=RunLimits(
                max_steps=10,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=0.05,
            )
        )
        agent = self._make_agent(model, tool_seen, tool_delay=0.5)

        result = await self._run_loop(deps, agent, model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_TIMEOUT)
        self.assertIn("time limit", "".join(deps.final_text_collector))
        self.assertEqual([m.kind for m in result.messages], ["response", "request", "response"])


class TestToolErrorRepairWithFakeModel(unittest.IsolatedAsyncioTestCase):
    def _make_deps(self, *, limits: RunLimits | None = None) -> WorkflowDeps:
        return WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            run_id="run-1",
            prompt="Do the task",
            context_instructions="",
            final_text_collector=[],
            tool_calls_collector={},
            usage_collector=[],
            limits=limits,
        )

    def _limits(self, **overrides: Any) -> RunLimits:
        base: dict[str, Any] = dict(
            max_steps=10,
            max_tokens=100_000,
            max_cost_usd=Decimal("10"),
            timeout_seconds=60.0,
        )
        base.update(overrides)
        return RunLimits(**base)

    def _make_agent(
        self, model: _ScriptedModel, seen: list[str], *, retries: int = 3
    ) -> Agent[RunDeps, str]:
        agent: Agent[RunDeps, str] = Agent(
            model, deps_type=RunDeps, retries=retries, capabilities=[ToolErrorRepair()]
        )

        @agent.tool
        async def ping(ctx: RunContext[RunDeps], label: str) -> str:
            seen.append(label)
            return f"pong:{label}"

        @agent.tool
        async def boom(ctx: RunContext[RunDeps], label: str) -> str:
            seen.append(f"boom:{label}")
            raise RuntimeError(f"kaput {label}")

        return agent

    async def _run_loop(
        self, deps: WorkflowDeps, agent: Agent[RunDeps, str], model: _ScriptedModel
    ):
        with agent.override(model=model):
            return await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )

    @staticmethod
    def _retry_parts(messages: list[ModelMessage]) -> list[RetryPromptPart]:
        return [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, RetryPromptPart)
        ]

    @staticmethod
    def _call(tool: str, args: Any, call_id: str) -> ToolCallPart:
        return ToolCallPart(tool_name=tool, args=args, tool_call_id=call_id)

    async def test_raising_tool_returns_error_to_model_and_run_continues(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "a"}, "tc-1")]),
                _ScriptedTurn(text="Recovered."),
            ]
        )
        deps = self._make_deps(limits=self._limits())
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(model.calls, 2)
        (retry,) = self._retry_parts(result.messages)
        self.assertEqual(retry.tool_name, "boom")
        self.assertIn("RuntimeError", retry.model_response())
        self.assertIn("kaput a", retry.model_response())

    async def test_invalid_args_return_validation_error_to_model(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("ping", {}, "tc-1")]),
                _ScriptedTurn(text="Sorry, retrying."),
            ]
        )
        deps = self._make_deps(limits=self._limits())
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(seen, [])
        (retry,) = self._retry_parts(result.messages)
        self.assertEqual(retry.tool_name, "ping")
        self.assertIn("label", retry.model_response())

    async def test_unknown_tool_gets_repair_message_listing_tools(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("pnig", {"label": "a"}, "tc-1")]),
                _ScriptedTurn(text="Using the right tool now."),
            ]
        )
        deps = self._make_deps(limits=self._limits())
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        (retry,) = self._retry_parts(result.messages)
        message = retry.model_response()
        self.assertIn("Unknown tool name: 'pnig'", message)
        self.assertIn("'ping'", message)
        self.assertIn("'boom'", message)

    async def test_consecutive_tool_failures_stop_with_error(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "1"}, "tc-1")]),
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "2"}, "tc-2")]),
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "3"}, "tc-3")]),
                _ScriptedTurn(text="Never reached"),
            ]
        )
        deps = self._make_deps(limits=self._limits(max_tool_failures=3))
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_ERROR)
        self.assertEqual(model.calls, 3)
        self.assertIn("kept failing", "".join(deps.final_text_collector))
        last = result.messages[-1]
        assert isinstance(last, ModelResponse)
        self.assertIn(TOOL_FAILURES_NOTICE, last.parts[0].content)

    async def test_successful_tool_resets_failure_streak(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "1"}, "tc-1")]),
                _ScriptedTurn(tool_calls=[self._call("ping", {"label": "ok"}, "tc-2")]),
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "2"}, "tc-3")]),
                _ScriptedTurn(text="done"),
            ]
        )
        deps = self._make_deps(limits=self._limits(max_tool_failures=2))
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(model.calls, 4)

    async def test_exhausted_pydantic_retries_stop_with_error_instead_of_crashing(
        self,
    ) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "1"}, "tc-1")]),
                _ScriptedTurn(tool_calls=[self._call("boom", {"label": "2"}, "tc-2")]),
                _ScriptedTurn(text="Never reached"),
            ]
        )
        deps = self._make_deps(limits=self._limits(max_tool_failures=10))
        with self.assertLogs("src.workflow.loop", level="WARNING") as logs:
            result = await self._run_loop(
                deps, self._make_agent(model, seen, retries=1), model
            )

        self.assertIn("Tool retries exhausted", logs.output[0])
        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_ERROR)
        returned_ids = {
            part.tool_call_id
            for message in result.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        }
        called_ids = {
            part.tool_call_id
            for message in result.messages
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, ToolCallPart)
        }
        self.assertEqual(called_ids, returned_ids)

    async def test_identical_tool_calls_three_times_stop_with_doom_loop(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[self._call("ping", {"label": "same"}, f"tc-{i}")]
                )
                for i in range(3)
            ]
            + [_ScriptedTurn(text="Never reached")]
        )
        deps = self._make_deps(limits=self._limits())
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.status, RUN_COMPLETED)
        self.assertEqual(result.stop_reason, STOP_DOOM_LOOP)
        self.assertEqual(model.calls, 3)
        self.assertEqual(seen, ["same", "same"])
        self.assertEqual(
            [m.kind for m in result.messages],
            [
                "response",
                "request",
                "response",
                "request",
                "response",
                "request",
                "response",
            ],
        )
        last = result.messages[-1]
        assert isinstance(last, ModelResponse)
        self.assertIn(DOOM_LOOP_NOTICE, last.parts[0].content)

    async def test_same_tool_with_different_args_is_not_a_doom_loop(self) -> None:
        seen: list[str] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[self._call("ping", {"label": str(i)}, f"tc-{i}")]
                )
                for i in range(1, 4)
            ]
            + [_ScriptedTurn(text="done")]
        )
        deps = self._make_deps(limits=self._limits())
        result = await self._run_loop(deps, self._make_agent(model, seen), model)

        self.assertEqual(result.stop_reason, STOP_END_TURN)
        self.assertEqual(seen, ["1", "2", "3"])


class TestSteeringInStepLoop(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _prompt_texts(messages: list[ModelMessage]) -> list[str]:
        texts: list[str] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                        texts.append(part.content)
        return texts

    async def test_steer_messages_inject_between_tool_return_and_next_step_in_fifo_order(
        self,
    ) -> None:
        seen_prompts_per_call: list[list[str]] = []
        queued: list[SteeringMessage] = []

        async def drain(next_idx: int) -> list[SteeringMessage]:
            batch = list(queued)
            queued.clear()
            return batch

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="work", args={"n": 1}, tool_call_id="tc-1"
                        )
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="work", args={"n": 2}, tool_call_id="tc-2"
                        )
                    ]
                ),
                _ScriptedTurn(text="Steered answer."),
            ],
            on_request=lambda msgs: seen_prompts_per_call.append(
                self._prompt_texts(msgs)
            ),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def work(ctx: RunContext[RunDeps], n: int) -> str:
            if n == 1:
                queued.append(
                    SteeringMessage(
                        id="s1",
                        request=ModelRequest(
                            parts=[UserPromptPart(content="First steer")]
                        ),
                    )
                )
                queued.append(
                    SteeringMessage(
                        id="s2",
                        request=ModelRequest(
                            parts=[UserPromptPart(content="Second steer")]
                        ),
                    )
                )
            return f"done:{n}"

        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            prompt="Start work",
            context_instructions="ctx",
            final_text_collector=[],
            run_id="run-1",
            limits=RunLimits(
                max_steps=10,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            ),
            drain_steering=drain,
        )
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
        self.assertEqual(model.calls, 3)
        self.assertEqual(seen_prompts_per_call[0], ["Start work"])
        self.assertEqual(
            seen_prompts_per_call[1], ["Start work", "First steer", "Second steer"]
        )
        # Never re-injected on step 3.
        self.assertEqual(
            seen_prompts_per_call[2], ["Start work", "First steer", "Second steer"]
        )

    async def test_steer_message_during_text_only_step_continues_loop(self) -> None:
        seen_prompts_per_call: list[list[str]] = []
        queued: list[SteeringMessage] = []

        async def drain(_next_idx: int) -> list[SteeringMessage]:
            batch = list(queued)
            queued.clear()
            return batch

        def on_request(msgs: list[ModelMessage]) -> None:
            seen_prompts_per_call.append(self._prompt_texts(msgs))
            if len(seen_prompts_per_call) == 1:
                # Arrives while the first (text-only) step is in flight.
                queued.append(
                    SteeringMessage(
                        id="s1",
                        request=ModelRequest(
                            parts=[UserPromptPart(content="Actually switch to Italian")]
                        ),
                    )
                )

        model = _ScriptedModel(
            [
                _ScriptedTurn(text="First draft."),
                _ScriptedTurn(text="Ciao!"),
            ],
            on_request=on_request,
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            prompt="Say hello",
            context_instructions="ctx",
            final_text_collector=[],
            run_id="run-1",
            limits=RunLimits(
                max_steps=5,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            ),
            drain_steering=drain,
        )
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
        self.assertEqual(model.calls, 2)
        self.assertEqual(
            seen_prompts_per_call[1], ["Say hello", "Actually switch to Italian"]
        )

    async def test_steer_message_is_not_consumed_when_max_steps_exhausted(self) -> None:
        queued = [
            SteeringMessage(
                id="s1",
                request=ModelRequest(parts=[UserPromptPart(content="More work")]),
            )
        ]

        async def drain(next_idx: int) -> list[SteeringMessage]:
            # Only arrive after step 1 finishes (next_idx > 0).
            if next_idx == 0:
                return []
            batch = list(queued)
            queued.clear()
            return batch

        model = _ScriptedModel([_ScriptedTurn(text="Step 1 done.")])
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            prompt="Hi",
            context_instructions="ctx",
            final_text_collector=[],
            run_id="run-1",
            limits=RunLimits(
                max_steps=1,
                max_tokens=100_000,
                max_cost_usd=Decimal("10"),
                timeout_seconds=60.0,
            ),
            drain_steering=drain,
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
        self.assertEqual(len(queued), 1)


class TestScheduleFollowUpIdempotency(unittest.IsolatedAsyncioTestCase):
    def test_idempotency_key_is_deterministic_per_run_and_tool_call(self) -> None:
        k1 = tool_idempotency_key("schedule_follow_up", "run-1", "tc-1")
        k2 = tool_idempotency_key("schedule_follow_up", "run-1", "tc-1")
        k3 = tool_idempotency_key("schedule_follow_up", "run-1", "tc-2")
        k4 = tool_idempotency_key("schedule_follow_up", "run-2", "tc-1")
        self.assertIsNotNone(k1)
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)
        self.assertIsNone(tool_idempotency_key("schedule_follow_up", None, "tc-1"))
        self.assertIsNone(tool_idempotency_key("schedule_follow_up", "run-1", None))

    async def test_duplicate_tool_call_does_not_reenqueue_follow_up(self) -> None:
        deps = RunDeps(thread_id="c1", resource_id="u1", run_id="run-1", timezone="UTC")
        ctx = RunContext(
            deps=deps,
            model=MagicMock(),
            usage=MagicMock(),
            prompt="remind me",
            tool_call_id="tc-dup",
        )
        when = (datetime.now(UTC) + timedelta(hours=1)).isoformat()

        create = AsyncMock(side_effect=[True, False])
        defer = AsyncMock()
        with (
            patch(
                "src.tools.schedule_follow_up.ScheduledJobRepository.create",
                new=create,
            ),
            patch("src.tools.schedule_follow_up.defer_follow_up", new=defer),
        ):
            first = await schedule_follow_up(
                ctx, title="Check", instruction="Do it", scheduled_for=when
            )
            second = await schedule_follow_up(
                ctx, title="Check", instruction="Do it", scheduled_for=when
            )

        self.assertIsInstance(first, ScheduledFollowUpSuccess)
        self.assertIsInstance(second, ScheduledFollowUpSuccess)
        self.assertEqual(first.job_id, second.job_id)
        self.assertEqual(create.await_count, 2)
        # Only the first creation enqueues the delayed follow-up job.
        defer.assert_awaited_once_with(
            first.job_id, schedule_at=datetime.fromisoformat(first.scheduled_for)
        )


if __name__ == "__main__":
    unittest.main()
