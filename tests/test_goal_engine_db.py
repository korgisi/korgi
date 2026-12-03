"""End-to-end Goal Mode scenarios driven through the real RunEngine,
workflow_sse_source, step loop, Postgres, and Procrastinate queueing."""

from __future__ import annotations

import asyncio
import contextlib
import json
import unittest
from collections.abc import Iterator
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from procrastinate import PsycopgConnector
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.faults import PauseAt
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.background import goals as bg_goals
from src.background.app import app as queue_app
from src.core.run_limits import RunLimits
from src.core.settings import Settings
from src.db.models import ChatRun, Notification
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_INTERRUPTED
from src.domain.goal.models import (
    GOAL_ACTIVE,
    GOAL_COMPLETED,
    GOAL_PAUSE_BUDGET,
    GOAL_PAUSE_STAGNANT,
    GOAL_PAUSED,
    GOAL_WAITING_INPUT,
    GoalCaps,
)
from src.domain.goal.repository import GoalRepository
from src.runs.engine import RunEngine
from src.tools.calculator import calculate
from src.tools.goal_complete import goal_complete
from src.tools.question import question
from src.tools.todo import todo_read, todo_write
from src.workflow.agents import _context_instructions, hide_incognito_tools
from src.workflow.faults import AFTER_TOOL_BEFORE_STORE
from src.workflow.goal_run import run_goal_segment
from src.workflow.goal_verifier import GoalVerification
from src.workflow.tool_errors import ToolErrorRepair

V1 = "/api/v1"


def _make_settings(**overrides: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **ADMIN_SETTINGS,
        **overrides,
    )


@contextlib.contextmanager
def _scripted_chat_agent(turns: list[ScriptedTurn]) -> Iterator[None]:
    model = ScriptedModel(turns)
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=[calculate, todo_write, todo_read, question, goal_complete],
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
    )
    agent.instructions(_context_instructions)
    with (
        agent.override(model=model),
        patch("src.workflow.chat.chat_agent", return_value=agent),
    ):
        yield


def _parse_sse_chunks(body: str) -> list[dict]:
    frames: list[dict] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ").strip()
        if payload == "[DONE]":
            continue
        try:
            frames.append(json.loads(payload))
        except ValueError:
            continue
    return frames


class TestGoalEngineDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine()
        self.app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.addAsyncCleanup(self.run_engine.shutdown)

    async def test_multi_segment_goal_continues_and_completes_with_notification(
        self,
    ) -> None:
        # Segment 1 hits per-segment step cap (2 steps); Segment 2 finishes todos
        # and passes goal_complete verifier.
        seg1_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "todos": [
                                {"content": "Step A", "status": "in_progress"},
                                {"content": "Step B", "status": "pending"},
                            ]
                        },
                        tool_call_id="s1-1",
                    )
                ],
                cost_usd=0.01,
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="calculate",
                        args={"expression": "21 * 2"},
                        tool_call_id="s1-2",
                    )
                ],
                cost_usd=0.01,
            ),
        ]
        seg2_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "todos": [
                                {"content": "Step A", "status": "completed"},
                                {"content": "Step B", "status": "completed"},
                            ]
                        },
                        tool_call_id="s2-1",
                    )
                ],
                cost_usd=0.01,
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Finished steps A and B (result 42)."},
                        tool_call_id="s2-2",
                    )
                ],
                cost_usd=0.01,
            ),
            ScriptedTurn(text="All steps completed with result 42.", cost_usd=0.01),
        ]

        deferred_goals: list[str] = []

        async def fake_defer(goal_id: str, **_kw) -> bool:
            deferred_goals.append(goal_id)
            return True

        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))
        push_mock = AsyncMock(return_value=1)
        seg_limits = RunLimits(max_steps=2, max_tokens=100_000, max_cost_usd=Decimal("2.00"))

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", side_effect=fake_defer),
            patch("src.workflow.goal_run.push_notification", push_mock),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_chat_agent(seg1_turns),
            patch("src.workflow.goal_progress.default_run_limits", return_value=seg_limits),
        ):
            resp = await self.client.post(
                f"{V1}/chats/c1/messages",
                json={
                    "message": {
                        "id": "m-goal-seg1",
                        "parts": [{"type": "text", "text": "Do steps A and B"}],
                    },
                    "goal": True,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            goal_id = resp.headers["x-goal-id"]
            chunks = _parse_sse_chunks(resp.text)
            goal_chunks = [c for c in chunks if c.get("type") == "data-goal"]
            self.assertGreaterEqual(len(goal_chunks), 2)
            self.assertEqual(goal_chunks[0]["id"], f"goal:{goal_id}")
            self.assertEqual(deferred_goals, [goal_id])

        mid_goal = await GoalRepository.get(goal_id)
        assert mid_goal is not None
        self.assertEqual(mid_goal.status, GOAL_ACTIVE)
        self.assertEqual(mid_goal.runs_count, 1)
        self.assertEqual(mid_goal.total_steps, 2)

        # Now run segment 2 with 4-step cap
        seg2_limits = RunLimits(max_steps=4, max_tokens=100_000, max_cost_usd=Decimal("2.00"))
        with (
            patch("src.runs.engine.try_defer_goal_segment", side_effect=fake_defer),
            patch("src.workflow.goal_run.push_notification", push_mock),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_chat_agent(seg2_turns),
        ):
            outcome = await run_goal_segment(goal_id, self.run_engine, limits=seg2_limits)
            self.assertEqual(outcome["status"], GOAL_COMPLETED)

        final_goal = await GoalRepository.get(goal_id)
        assert final_goal is not None
        self.assertEqual(final_goal.status, GOAL_COMPLETED)
        self.assertEqual(final_goal.runs_count, 2)
        self.assertEqual(final_goal.total_steps, 5)
        self.assertEqual(final_goal.summary, "Finished steps A and B (result 42).")
        push_mock.assert_awaited_once()

        async with self.Session() as session:
            notifs = list((await session.scalars(select(Notification))).all())
        self.assertEqual(len(notifs), 1)
        self.assertEqual(notifs[0].kind, "goal_completed")

    async def test_budget_pause_notification_and_resume_continuation(self) -> None:
        # Configure tight Settings cap: max 2 steps per goal
        await self.client.patch(f"{V1}/settings", json={"goalMaxSteps": 2})

        seg1_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="calculate",
                        args={"expression": "1 + 1"},
                        tool_call_id="b-1",
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="calculate",
                        args={"expression": "2 + 2"},
                        tool_call_id="b-2",
                    )
                ]
            ),
        ]
        seg2_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Resumed and finished."},
                        tool_call_id="b-3",
                    )
                ]
            ),
            ScriptedTurn(text="Finished after resuming."),
        ]
        push_mock = AsyncMock(return_value=1)
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", push_mock),
            _scripted_chat_agent(seg1_turns),
        ):
            resp = await self.client.post(
                f"{V1}/chats/c1/messages",
                json={
                    "message": {
                        "id": "m-budget-1",
                        "parts": [{"type": "text", "text": "Compute step by step"}],
                    },
                    "goal": True,
                },
            )
            self.assertEqual(resp.status_code, 200)
            goal_id = resp.headers["x-goal-id"]

        paused_goal = await GoalRepository.get(goal_id)
        assert paused_goal is not None
        self.assertEqual(paused_goal.status, GOAL_PAUSED)
        self.assertEqual(paused_goal.pause_reason, GOAL_PAUSE_BUDGET)
        push_mock.assert_awaited_once()

        # Resume via API (auto-extends by Settings window) and execute next segment
        with (
            patch("src.api.services.goals.try_defer_goal_segment", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", push_mock),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_chat_agent(seg2_turns),
        ):
            resumed = await self.client.post(f"{V1}/goals/{goal_id}/resume")
            self.assertEqual(resumed.status_code, 200)
            self.assertEqual(resumed.json()["status"], GOAL_ACTIVE)
            self.assertEqual(resumed.json()["maxSteps"], 4)

            outcome = await run_goal_segment(goal_id, self.run_engine)
            self.assertEqual(outcome["status"], GOAL_COMPLETED)

        done_goal = await GoalRepository.get(goal_id)
        assert done_goal is not None
        self.assertEqual(done_goal.status, GOAL_COMPLETED)

    async def test_stagnation_guard_pauses_after_three_stagnant_segments(self) -> None:
        goal = await GoalRepository.create(
            goal_id="g-stagnant",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Do something impossible",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=50,
                max_duration_seconds=3600,
            ),
        )
        push_mock = AsyncMock(return_value=1)
        seg_limits = RunLimits(max_steps=2, max_tokens=100_000, max_cost_usd=Decimal("1.00"))

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", push_mock),
        ):
            for idx in range(3):
                # Each segment emits only plain text (nudged up to max_steps=2) -> no tool progress
                turns = [
                    ScriptedTurn(text=f"Still thinking {idx}.1"),
                    ScriptedTurn(text=f"Still thinking {idx}.2"),
                ]
                with _scripted_chat_agent(turns):
                    await run_goal_segment(goal.id, self.run_engine, limits=seg_limits)

        stagnant = await GoalRepository.get(goal.id)
        assert stagnant is not None
        self.assertEqual(stagnant.status, GOAL_PAUSED)
        self.assertEqual(stagnant.pause_reason, GOAL_PAUSE_STAGNANT)
        self.assertEqual(stagnant.stagnant_runs, 3)
        push_mock.assert_awaited_once()

    async def test_question_pauses_goal_in_waiting_input_and_answer_continues(
        self,
    ) -> None:
        turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="question",
                        args={
                            "questions": [
                                {
                                    "header": "Format",
                                    "question": "Short or detailed?",
                                    "options": [
                                        {"label": "Short", "description": "Brief"},
                                        {"label": "Detailed", "description": "Full"},
                                    ],
                                }
                            ]
                        },
                        tool_call_id="q-1",
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Produced short summary."},
                        tool_call_id="q-2",
                    )
                ]
            ),
            ScriptedTurn(text="Here is the short summary."),
        ]
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", AsyncMock()),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_chat_agent(turns),
        ):
            resp = await self.client.post(
                f"{V1}/chats/c1/messages",
                json={
                    "message": {
                        "id": "m-hitl-goal",
                        "parts": [{"type": "text", "text": "Write a summary"}],
                    },
                    "goal": True,
                },
            )
            self.assertEqual(resp.status_code, 200)
            goal_id = resp.headers["x-goal-id"]
            chunks = _parse_sse_chunks(resp.text)
            q_chunk = next(c for c in chunks if c.get("type") == "data-question")
            request_id = q_chunk["data"]["requestId"]

            waiting_goal = await GoalRepository.get(goal_id)
            assert waiting_goal is not None
            self.assertEqual(waiting_goal.status, GOAL_WAITING_INPUT)

            ans = await self.client.post(
                f"{V1}/runs/m-hitl-goal/answers",
                json={"requestId": request_id, "answer": "Short"},
            )
            self.assertEqual(ans.status_code, 200, ans.text)

        completed_goal = await GoalRepository.get(goal_id)
        assert completed_goal is not None
        self.assertEqual(completed_goal.status, GOAL_COMPLETED)
        self.assertEqual(completed_goal.summary, "Produced short summary.")

    async def test_restart_mid_segment_auto_recovers_and_continues_goal(self) -> None:
        pause = PauseAt(AFTER_TOOL_BEFORE_STORE)
        engine1 = RunEngine(faults=pause)
        self.addAsyncCleanup(engine1.shutdown)

        goal = await GoalRepository.create(
            goal_id="g-restart",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Calculate 7 * 8 and complete",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=20,
                max_duration_seconds=3600,
            ),
        )
        seg1_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="calculate",
                        args={"expression": "7 * 8"},
                        tool_call_id="r-1",
                    )
                ]
            ),
            ScriptedTurn(text="Should not reach before crash"),
        ]

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            _scripted_chat_agent(seg1_turns),
        ):
            seg_task = asyncio.create_task(run_goal_segment(goal.id, engine1))
            await asyncio.wait_for(pause.reached.wait(), timeout=10)
            # Simulate server restart while segment 1 is in flight
            await engine1.shutdown()
            await seg_task

        # Segment 1 run is interrupted; goal stays active
        async with self.Session() as session:
            runs = list(
                (
                    await session.scalars(
                        select(ChatRun).where(ChatRun.goal_id == goal.id)
                    )
                ).all()
            )
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, RUN_INTERRUPTED)
        still_active = await GoalRepository.get(goal.id)
        assert still_active is not None
        self.assertEqual(still_active.status, GOAL_ACTIVE)

        # Fresh server starts: recover() + defer_active_goals() queues goal.run_segment
        engine2 = RunEngine()
        self.addAsyncCleanup(engine2.shutdown)
        await engine2.recover()

        replaced = queue_app.replace_connector(PsycopgConnector(conninfo=self.url))
        replaced.__enter__()
        await queue_app.open_async()
        try:
            queued = await bg_goals.defer_active_goals()
            self.assertEqual(queued, 1)
            # Second call is deduplicated by queueing_lock `goal:{id}`
            self.assertEqual(await bg_goals.defer_active_goals(), 0)
        finally:
            await queue_app.close_async()
            replaced.__exit__(None, None, None)

        # Executing the recovered segment settles interrupted run & completes goal
        seg2_turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Recovered and verified 7 * 8 = 56."},
                        tool_call_id="r-2",
                    )
                ]
            ),
            ScriptedTurn(text="Recovered: 7 * 8 = 56."),
        ]
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))
        with (
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", AsyncMock()),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_chat_agent(seg2_turns),
        ):
            res = await run_goal_segment(goal.id, engine2)
            self.assertEqual(res["status"], GOAL_COMPLETED)

        final_goal = await GoalRepository.get(goal.id)
        assert final_goal is not None
        self.assertEqual(final_goal.status, GOAL_COMPLETED)
        self.assertEqual(final_goal.runs_count, 2)


if __name__ == "__main__":
    unittest.main()
