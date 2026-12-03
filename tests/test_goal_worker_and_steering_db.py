"""Integration tests for mid-segment steering of active goals, realtime
`goal.updated` events, and Procrastinate `goal.run_segment` worker execution."""

from __future__ import annotations

import asyncio
import contextlib
import unittest
from collections.abc import Iterator
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from procrastinate import PsycopgConnector
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolCallPart,
    UserPromptPart,
)
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.faults import PauseAt
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.background import goals as bg_goals
from src.background.app import app as queue_app
from src.core.realtime import GOAL_UPDATED, user_events
from src.core.settings import Settings
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_WAITING_INPUT, TRIGGER_GOAL, RunStart
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.models import (
    GOAL_ACTIVE,
    GOAL_COMPLETED,
    GOAL_PAUSE_ERROR,
    GOAL_PAUSED,
    GOAL_WAITING_INPUT,
    GoalCaps,
)
from src.domain.goal.repository import GoalRepository
from src.domain.message.repository import MessageRepository
from src.runs.engine import RunEngine
from src.tools.calculator import calculate
from src.tools.goal_complete import goal_complete
from src.workflow.agents import _context_instructions, hide_incognito_tools
from src.workflow.faults import AFTER_TOOL_BEFORE_STORE
from src.workflow.goal_run import pause_goal_on_error, run_goal_segment
from src.workflow.goal_verifier import GoalVerification
from src.workflow.tool_errors import ToolErrorRepair

V1 = "/api/v1"


def _make_settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **ADMIN_SETTINGS,
    )


@contextlib.contextmanager
def _scripted_agent(
    turns: list[ScriptedTurn],
    *,
    on_request=None,
) -> Iterator[None]:
    model = ScriptedModel(turns, on_request=on_request)
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=[calculate, goal_complete],
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
    )
    agent.instructions(_context_instructions)
    with (
        agent.override(model=model),
        patch("src.workflow.chat.chat_agent", return_value=agent),
    ):
        yield


class TestGoalSteeringAndWorkerDb(SharedDbTestCase):
    async def test_mid_segment_user_message_steers_active_goal(self) -> None:
        pause = PauseAt(AFTER_TOOL_BEFORE_STORE)
        run_engine = RunEngine(faults=pause)
        app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=run_engine,
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(client.aclose)
        self.addAsyncCleanup(run_engine.shutdown)

        seen_user_texts: list[str] = []

        def on_request(messages: list[ModelMessage]) -> None:
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if (
                            isinstance(part, UserPromptPart)
                            and isinstance(part.content, str)
                            and part.content not in seen_user_texts
                        ):
                            seen_user_texts.append(part.content)

        turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="calculate",
                        args={"expression": "10 + 10"},
                        tool_call_id="st-1",
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Steered to include EUR currency."},
                        tool_call_id="st-2",
                    )
                ]
            ),
            ScriptedTurn(text="Completed with EUR currency."),
        ]
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))

        with (
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", AsyncMock()),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_agent(turns, on_request=on_request),
        ):
            goal_task = asyncio.create_task(
                client.post(
                    f"{V1}/chats/c1/messages",
                    json={
                        "message": {
                            "id": "m-steer-goal",
                            "parts": [{"type": "text", "text": "Compute totals"}],
                        },
                        "goal": True,
                    },
                )
            )
            await asyncio.wait_for(pause.reached.wait(), timeout=10)

            # Send a normal steering message while the goal segment is in flight
            steer_task = asyncio.create_task(
                client.post(
                    f"{V1}/chats/c1/messages",
                    json={
                        "message": {
                            "id": "m-steer-msg",
                            "parts": [
                                {"type": "text", "text": "Please format in EUR"}
                            ],
                        },
                        "mode": "steer",
                    },
                )
            )
            # Poll until the steering row is persisted before releasing pause
            async with asyncio.timeout(5):
                while not await MessageRepository.list_queued("c1", "u1"):
                    await asyncio.sleep(0.02)
            pause.release()

            goal_resp, steer_resp = await asyncio.gather(goal_task, steer_task)
            self.assertEqual(goal_resp.status_code, 200)
            self.assertEqual(steer_resp.status_code, 200)
            self.assertEqual(steer_resp.headers.get("x-queue-mode"), "steer")

        self.assertIn("Please format in EUR", seen_user_texts)
        goal_id = goal_resp.headers["x-goal-id"]
        done = await GoalRepository.get(goal_id)
        assert done is not None
        self.assertEqual(done.status, GOAL_COMPLETED)

    async def test_procrastinate_worker_runs_goal_segment_and_emits_realtime_event(
        self,
    ) -> None:
        run_engine = RunEngine()
        self.addAsyncCleanup(run_engine.shutdown)

        goal = await GoalRepository.create(
            goal_id="g-worker-1",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Run via background worker",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=20,
                max_duration_seconds=3600,
            ),
        )
        received_events: list[dict] = []

        async def collect_events() -> None:
            async for ev in user_events.subscribe("u1"):
                if ev is not None and ev.kind == GOAL_UPDATED:
                    received_events.append(ev.data)
                    if ev.data["goal"]["status"] == GOAL_COMPLETED:
                        return

        listener = asyncio.create_task(collect_events())
        await asyncio.sleep(0.05)

        turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Worker executed segment cleanly."},
                        tool_call_id="w-1",
                    )
                ]
            ),
            ScriptedTurn(text="Worker finished the goal."),
        ]
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))

        no_periodic = patch.object(queue_app.periodic_registry, "periodic_tasks", {})
        no_periodic.start()
        self.addCleanup(no_periodic.stop)
        replaced = queue_app.replace_connector(PsycopgConnector(conninfo=self.url))
        replaced.__enter__()
        await queue_app.open_async()
        worker_task: asyncio.Task[None] | None = None
        try:
            with (
                patch("src.runs.admission.defer_chat_title", AsyncMock()),
                patch("src.workflow.goal_run.push_notification", AsyncMock()),
                patch("src.tools.goal_complete.verify_goal_completion", verifier),
                _scripted_agent(turns),
            ):
                queued = await bg_goals.defer_active_goals()
                self.assertEqual(queued, 1)
                worker_task = asyncio.create_task(
                    queue_app.run_worker_async(
                        name="test-goal-worker",
                        install_signal_handlers=False,
                        fetch_job_polling_interval=0.1,
                        delete_jobs="successful",
                        additional_context={"run_engine": run_engine},
                    )
                )
                await asyncio.wait_for(listener, timeout=15)
        finally:
            if worker_task is not None:
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker_task
            listener.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await listener
            await queue_app.close_async()
            replaced.__exit__(None, None, None)

        done = await GoalRepository.get(goal.id)
        assert done is not None
        self.assertEqual(done.status, GOAL_COMPLETED)
        self.assertEqual(done.summary, "Worker executed segment cleanly.")
        self.assertTrue(
            any(
                ev["goal"]["id"] == goal.id and ev["goal"]["status"] == GOAL_COMPLETED
                for ev in received_events
            )
        )

    async def test_pause_waiting_goal_settles_run_and_resume_completes(self) -> None:
        from sqlalchemy import select, update

        from src.db.models import ChatRun, Goal, Notification

        run_engine = RunEngine()
        app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=run_engine,
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(client.aclose)
        self.addAsyncCleanup(run_engine.shutdown)

        goal = await GoalRepository.create(
            goal_id="g-wait-pause",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Wait then resume",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=20,
                max_duration_seconds=3600,
            ),
        )
        await ChatRunRepository.start(
            RunStart(
                id="r-wait-1",
                chat_id="c1",
                user_id="u1",
                goal_id=goal.id,
                trigger=TRIGGER_GOAL,
            )
        )
        async with self.Session.begin() as session:
            await session.execute(
                update(ChatRun)
                .where(ChatRun.id == "r-wait-1")
                .values(status=RUN_WAITING_INPUT, requests=2, total_tokens=100)
            )
            await session.execute(
                update(Goal)
                .where(Goal.id == goal.id)
                .values(status=GOAL_WAITING_INPUT)
            )

        paused = await client.post(f"{V1}/goals/{goal.id}/pause")
        self.assertEqual(paused.status_code, 200, paused.text)
        self.assertEqual(paused.json()["status"], GOAL_PAUSED)
        self.assertEqual(paused.json()["totalSteps"], 2)
        self.assertEqual(paused.json()["runsCount"], 1)

        with patch("src.api.services.goals.defer_goal_segment", AsyncMock()):
            resumed = await client.post(f"{V1}/goals/{goal.id}/resume")
            self.assertEqual(resumed.status_code, 200)
            self.assertEqual(resumed.json()["status"], GOAL_ACTIVE)

        # Next segment runs cleanly without tripping over the previously aborted waiting run
        turns = [
            ScriptedTurn(
                tool_calls=[
                    ToolCallPart(
                        tool_name="goal_complete",
                        args={"summary": "Finished after wait pause."},
                        tool_call_id="wp-1",
                    )
                ]
            ),
            ScriptedTurn(text="Done."),
        ]
        verifier = AsyncMock(return_value=GoalVerification(verified=True, missing=[]))
        with (
            patch("src.runs.engine.try_defer_goal_segment", AsyncMock()),
            patch("src.workflow.goal_run.push_notification", AsyncMock()),
            patch("src.tools.goal_complete.verify_goal_completion", verifier),
            _scripted_agent(turns),
        ):
            res = await run_goal_segment(goal.id, run_engine)
            self.assertEqual(res["status"], GOAL_COMPLETED)

        # Also verify pause_goal_on_error writes a goal_paused notification
        err_goal = await GoalRepository.create(
            goal_id="g-worker-err",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Fail after retries",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=20,
                max_duration_seconds=3600,
            ),
        )
        push_mock = AsyncMock(return_value=1)
        with patch("src.workflow.goal_run.push_notification", push_mock):
            paused_err = await pause_goal_on_error(err_goal.id, error="RuntimeError: boom")
        assert paused_err is not None
        self.assertEqual(paused_err.status, GOAL_PAUSED)
        self.assertEqual(paused_err.pause_reason, GOAL_PAUSE_ERROR)
        push_mock.assert_awaited_once()
        async with self.Session() as session:
            notifs = list(
                (
                    await session.scalars(
                        select(Notification).where(Notification.kind == "goal_paused")
                    )
                ).all()
            )
        self.assertEqual(len(notifs), 1)

    async def test_recovery_preserves_user_stop_pause_on_unsettled_abort(
        self,
    ) -> None:
        from sqlalchemy import update

        from src.db.models import ChatRun
        from src.domain.chat_run.models import RUN_ABORTED, STOP_USER_ABORT
        from src.domain.goal.models import GOAL_PAUSE_USER

        run_engine = RunEngine()
        self.addAsyncCleanup(run_engine.shutdown)

        goal = await GoalRepository.create(
            goal_id="g-user-abort-rec",
            user_id="u1",
            chat_id="c1",
            bot_id=None,
            objective="Stoppable goal",
            caps=GoalCaps(
                max_cost_usd=Decimal("5.00"),
                max_steps=20,
                max_duration_seconds=3600,
            ),
        )
        await ChatRunRepository.start(
            RunStart(
                id="r-user-abort-1",
                chat_id="c1",
                user_id="u1",
                goal_id=goal.id,
                trigger=TRIGGER_GOAL,
            )
        )
        async with self.Session.begin() as session:
            await session.execute(
                update(ChatRun)
                .where(ChatRun.id == "r-user-abort-1")
                .values(status=RUN_ABORTED, stop_reason=STOP_USER_ABORT)
            )

        outcome = await run_goal_segment(goal.id, run_engine)
        self.assertEqual(outcome["status"], GOAL_PAUSED)
        refreshed = await GoalRepository.get(goal.id)
        assert refreshed is not None
        self.assertEqual(refreshed.status, GOAL_PAUSED)
        self.assertEqual(refreshed.pause_reason, GOAL_PAUSE_USER)


if __name__ == "__main__":
    unittest.main()
