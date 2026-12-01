"""Unit tests for sub-agent profiles, restricted toolsets, BorrowedToolset,
question escalation (`ask_parent`), limits, abort, and cancellation."""

from __future__ import annotations

import asyncio
import json
import unittest
from dataclasses import dataclass, field
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

from pydantic_ai import Agent, CallDeferred, DeferredToolRequests, ModelRetry
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.run_limits import RunLimits
from src.deps import RunDeps
from src.tools.question import QuestionItem, QuestionOption
from src.tools.task import SUBAGENT_TYPES, SubagentType, ask_parent
from src.workflow import subagent_profiles
from src.workflow.subagents import (
    SUBAGENT_SPECS,
    BorrowedToolset,
    ChildRunReport,
    filter_child_toolsets,
    is_child_run_active,
    run_subagent,
    subagent_for,
)
from src.workflow.tool_errors import ToolErrorRepair

_ANY_VALIDATOR = SchemaValidator({"type": "any"})


@dataclass
class _FakeParentToolset(AbstractToolset[Any]):
    entered_count: int = 0
    exited_count: int = 0
    calls: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return "fake-parent-mcp"

    async def __aenter__(self) -> Self:
        self.entered_count += 1
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self.exited_count += 1
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        read_def = ToolDefinition(
            name="mcp__srv__read",
            description="Read item",
            parameters_json_schema={"type": "object", "properties": {}},
            metadata={"mcp": True, "readOnlyHint": True},
        )
        write_def = ToolDefinition(
            name="mcp__srv__write",
            description="Write item",
            parameters_json_schema={"type": "object", "properties": {}},
            metadata={"mcp": True, "readOnlyHint": False},
        )
        return {
            "mcp__srv__read": ToolsetTool(
                toolset=self,
                tool_def=read_def,
                max_retries=1,
                args_validator=_ANY_VALIDATOR,
            ),
            "mcp__srv__write": ToolsetTool(
                toolset=self,
                tool_def=write_def,
                max_retries=1,
                args_validator=_ANY_VALIDATOR,
            ),
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        self.calls.append(name)
        return {"ok": True, "tool": name}


def _fake_ctx(deps: RunDeps) -> RunContext[RunDeps]:
    return SimpleNamespace(deps=deps)  # type: ignore[return-value]


def _scripted_child_agent_factory(
    agent_type: SubagentType,
) -> Agent[RunDeps, str | DeferredToolRequests]:
    spec = SUBAGENT_SPECS[agent_type]
    return Agent(
        ScriptedModel([]),
        name=f"subagent:{agent_type}",
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=list(spec.builtin_tools),
        capabilities=[ToolErrorRepair()],
        instructions=spec.instructions,
    )


class TestSubagentProfiles(unittest.TestCase):
    def tearDown(self) -> None:
        subagent_for.cache_clear()

    def test_no_profile_exposes_question_task_or_schedule_follow_up(self) -> None:
        forbidden = {
            "question",
            "task",
            "schedule_follow_up",
            "todo_write",
            "todo_read",
            "memory",
            "search_chats",
        }
        for agent_type in SUBAGENT_TYPES:
            spec = SUBAGENT_SPECS[agent_type]
            names = {tool.__name__ for tool in spec.builtin_tools}
            self.assertEqual(names & forbidden, set(), agent_type)
            self.assertIn("ask_parent", names, agent_type)

    def test_profile_tool_restrictions(self) -> None:
        analyst_tools = {t.__name__ for t in SUBAGENT_SPECS["analyst"].builtin_tools}
        self.assertNotIn("generic_http_fetch", analyst_tools)
        self.assertEqual(SUBAGENT_SPECS["analyst"].mcp_mode, "none")

        research_tools = {t.__name__ for t in SUBAGENT_SPECS["research"].builtin_tools}
        self.assertIn("generic_http_fetch", research_tools)
        self.assertEqual(SUBAGENT_SPECS["research"].mcp_mode, "read_only")

        general_tools = {t.__name__ for t in SUBAGENT_SPECS["general"].builtin_tools}
        self.assertIn("generic_http_fetch", general_tools)
        self.assertEqual(SUBAGENT_SPECS["general"].mcp_mode, "all")

    def test_subagent_for_builds_agent_with_error_repair(self) -> None:
        captured: list[dict[str, Any]] = []

        class _MockAgent(dict):
            def instructions(self, *args: Any, **kwargs: Any) -> None:
                pass

        with patch.object(
            subagent_profiles,
            "Agent",
            side_effect=lambda *args, **kwargs: captured.append(kwargs)
            or _MockAgent(**kwargs),
        ):
            subagent_for("research")
            subagent_for("research")  # cached

        self.assertEqual(len(captured), 1)
        kwargs = captured[0]
        self.assertEqual(kwargs["name"], "subagent:research")
        self.assertEqual(kwargs["output_type"], [str, DeferredToolRequests])
        self.assertTrue(
            any(isinstance(cap, ToolErrorRepair) for cap in kwargs["capabilities"])
        )

    def test_ask_parent_raises_call_deferred_with_question_payload(self) -> None:
        item = QuestionItem(
            question="Which environment?",
            header="Env",
            options=[QuestionOption(label="Staging"), QuestionOption(label="Prod")],
        )
        with self.assertRaises(CallDeferred) as caught:
            ask_parent([item])
        meta = caught.exception.metadata or {}
        self.assertEqual(meta["kind"], "question")
        self.assertEqual(meta["payload"]["questions"][0]["question"], "Which environment?")


class TestBorrowedToolset(unittest.IsolatedAsyncioTestCase):
    async def test_never_enters_or_exits_parent_toolset_and_filters_read_only(
        self,
    ) -> None:
        parent = _FakeParentToolset()
        ctx = _fake_ctx(RunDeps(thread_id="c1"))

        ro = BorrowedToolset(wrapped=parent, read_only_only=True)
        async with ro:
            tools = await ro.get_tools(ctx)
            self.assertEqual(set(tools.keys()), {"mcp__srv__read"})
            res = await ro.call_tool("mcp__srv__read", {}, ctx, tools["mcp__srv__read"])
            self.assertEqual(res, {"ok": True, "tool": "mcp__srv__read"})

            all_parent_tools = await parent.get_tools(ctx)
            with self.assertRaises(ModelRetry):
                await ro.call_tool(
                    "mcp__srv__write", {}, ctx, all_parent_tools["mcp__srv__write"]
                )

        self.assertEqual(parent.entered_count, 0)
        self.assertEqual(parent.exited_count, 0)
        self.assertEqual(parent.calls, ["mcp__srv__read"])

    async def test_filter_child_toolsets_modes(self) -> None:
        parent = _FakeParentToolset()
        self.assertEqual(filter_child_toolsets([parent], "none"), [])

        ro_list = filter_child_toolsets([parent], "read_only")
        self.assertEqual(len(ro_list), 1)
        self.assertIsInstance(ro_list[0], BorrowedToolset)
        self.assertTrue(ro_list[0].read_only_only)  # type: ignore[attr-defined]

        all_list = filter_child_toolsets([parent], "all")
        self.assertEqual(len(all_list), 1)
        self.assertIsInstance(all_list[0], BorrowedToolset)
        self.assertFalse(all_list[0].read_only_only)  # type: ignore[attr-defined]


class TestRunSubagentUnit(unittest.IsolatedAsyncioTestCase):
    async def test_abort_before_start_returns_aborted_without_running_model(
        self,
    ) -> None:
        abort = asyncio.Event()
        abort.set()
        called = False

        def on_request(_messages: list[Any]) -> None:
            nonlocal called
            called = True

        model = ScriptedModel([ScriptedTurn(text="nope")], on_request=on_request)
        deps = RunDeps(thread_id="c1", run_id="p1", abort_event=abort)
        result = await run_subagent(
            _fake_ctx(deps),
            description="Aborted task",
            prompt="Do work",
            agent_type="analyst",
            agent_factory=_scripted_child_agent_factory,
            model_override=model,
        )
        self.assertFalse(called)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "aborted")
        self.assertEqual(result.stop_reason, "user_abort")
        self.assertFalse(is_child_run_active(result.run_id))

    async def test_child_token_budget_and_isolated_usage_collector(self) -> None:
        parent_usage: list[dict[str, Any]] = []
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        reports: list[ChildRunReport] = []
        deps = RunDeps(
            thread_id="c1",
            run_id="p1",
            usage_collector=parent_usage,
            event_queue=queue,
            child_limits=RunLimits(
                max_steps=5,
                max_tokens=100,
                max_cost_usd=Decimal("1.00"),
                timeout_seconds=30.0,
            ),
        )
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="calculate",
                            args={"expression": "2 + 2"},
                            tool_call_id="c-1",
                        )
                    ],
                    input_tokens=80,
                    output_tokens=40,
                ),
                ScriptedTurn(text="never reached"),
            ]
        )
        result = await run_subagent(
            _fake_ctx(deps),
            description="Token bounded",
            prompt="Add 2 + 2",
            agent_type="analyst",
            agent_factory=_scripted_child_agent_factory,
            model_override=model,
            on_child_finished=reports.append,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.stop_reason, "budget")
        # Child usage stays isolated from parent usage collector (no double counting).
        self.assertEqual(parent_usage, [])
        self.assertEqual(len(reports), 1)
        self.assertEqual(len(reports[0].usage), 1)

        events: list[dict[str, Any]] = []
        while not queue.empty():
            raw = queue.get_nowait()
            if raw is not None:
                events.append(json.loads(raw))
        self.assertEqual([e["type"] for e in events], ["data-subagent", "data-subagent"])
        self.assertEqual(events[0]["data"]["status"], "running")
        self.assertEqual(events[1]["data"]["status"], "completed")
        self.assertEqual(events[1]["data"]["stopReason"], "budget")

    async def test_ask_parent_bubbles_questions_and_never_leaves_child_active(
        self,
    ) -> None:
        deps = RunDeps(thread_id="c1", run_id="p1")
        model = ScriptedModel(
            [
                ScriptedTurn(
                    text="Need one detail first.",
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ask_parent",
                            args={
                                "questions": [
                                    {
                                        "question": "Preferred currency?",
                                        "options": [{"label": "EUR"}, {"label": "USD"}],
                                    }
                                ]
                            },
                            tool_call_id="ap-1",
                        )
                    ],
                )
            ]
        )
        result = await run_subagent(
            _fake_ctx(deps),
            description="Check prices",
            prompt="Check prices",
            agent_type="research",
            agent_factory=_scripted_child_agent_factory,
            model_override=model,
        )
        self.assertTrue(result.success)
        self.assertEqual(result.status, "needs_input")
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertEqual(result.answer, "Need one detail first.")
        self.assertIsNotNone(result.questions)
        assert result.questions is not None
        self.assertEqual(result.questions[0]["question"], "Preferred currency?")
        self.assertFalse(is_child_run_active(result.run_id))

    async def test_child_general_allows_all_mcp_tools(self) -> None:
        parent_toolset = _FakeParentToolset()
        deps = RunDeps(thread_id="c1", run_id="p1", toolsets=[parent_toolset])
        model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="mcp__srv__write",
                            args={},
                            tool_call_id="w-1",
                        )
                    ]
                ),
                ScriptedTurn(text="Wrote successfully."),
            ]
        )
        result = await run_subagent(
            _fake_ctx(deps),
            description="Write via MCP",
            prompt="Run mcp write",
            agent_type="general",
            agent_factory=_scripted_child_agent_factory,
            model_override=model,
        )
        self.assertTrue(result.success)
        self.assertEqual(result.answer, "Wrote successfully.")
        self.assertEqual(parent_toolset.calls, ["mcp__srv__write"])
        self.assertEqual(parent_toolset.entered_count, 0)
        self.assertEqual(parent_toolset.exited_count, 0)


if __name__ == "__main__":
    unittest.main()
