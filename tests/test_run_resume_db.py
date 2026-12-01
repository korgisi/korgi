"""End-to-end crash, recovery, resume, limits, and idempotency tests against
Alembic-migrated Postgres + the real FastAPI app and RunEngine.

Skipped when Postgres (PGHOST) is unavailable.
"""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.run_limits import RunLimits
from src.core.settings import Settings
from src.db.models import ChatRun, Message, RunRequest, ScheduledJob
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    STOP_MAX_STEPS,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.runs.engine import RunEngine
from src.tools.schedule_follow_up import schedule_follow_up
from src.workflow.run_record import build_step_records, build_user_message
from src.workflow.runner import workflow_sse_source
from test_step_loop import _ScriptedModel, _ScriptedTurn


def _parse_sse(text: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


class TestRunResumeAndLimitsDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine()
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        self.app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.run_engine.shutdown)
        self.addAsyncCleanup(self.client.aclose)

    async def _run_rows(self, run_id: str) -> tuple[ChatRun | None, list[Message]]:
        async with self.Session() as session:
            run = await session.get(ChatRun, run_id)
            rows = list(
                await session.scalars(
                    select(Message)
                    .where(Message.run_id == run_id)
                    .order_by(Message.seq)
                )
            )
        return run, rows

    async def test_kill_mid_run_keeps_completed_steps_and_resume_finishes(self) -> None:
        # Simulate a server kill after step 1 completed (tool call + tool return stored).
        user_msg = build_user_message(
            message_id="run-resume-1",
            prompt="Compute 2+2",
            parts=[{"type": "text", "text": "Compute 2+2"}],
        )
        await ChatRunRepository.start(
            RunStart(
                id="run-resume-1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=user_msg,
            )
        )
        prior_steps: list[ModelMessage] = [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="calc",
                        args={"expr": "2+2"},
                        tool_call_id="tc-1",
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="calc",
                        content="4",
                        tool_call_id="tc-1",
                    )
                ]
            ),
        ]
        await ChatRunRepository.save_steps(
            "run-resume-1",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(
                assistant_message_id="asst-1", messages=prior_steps
            ),
        )
        # Process died and restarted -> RunEngine.recover() marks it interrupted.
        self.assertEqual(await self.run_engine.recover(), ["run-resume-1"])
        interrupted_run, _ = await self._run_rows("run-resume-1")
        assert interrupted_run is not None
        self.assertEqual(interrupted_run.status, RUN_INTERRUPTED)

        tool_invocations: list[str] = []
        seen_history: list[list[str]] = []

        def on_request(msgs: list[ModelMessage]) -> None:
            seen_history.append([m.kind for m in msgs])

        model = _ScriptedModel(
            [_ScriptedTurn(text="The answer is 4.")],
            on_request=on_request,
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool_plain
        def calc(expr: str) -> str:
            tool_invocations.append(expr)
            return "4"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            response = await self.client.post("/api/v1/runs/run-resume-1/resume")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-stream-id"], "run-resume-1")
        frames = _parse_sse(response.text)

        # Already-completed tool was never re-run.
        self.assertEqual(tool_invocations, [])
        self.assertEqual(seen_history, [["request", "response", "request"]])

        status_events = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-run-status"
        ]
        self.assertEqual(
            status_events,
            [
                {"runId": "run-resume-1", "status": "running"},
                {
                    "runId": "run-resume-1",
                    "status": "completed",
                    "stopReason": "end_turn",
                },
            ],
        )

        run, rows = await self._run_rows("run-resume-1")
        assert run is not None
        self.assertEqual((run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN))
        self.assertEqual(
            [(r.id, r.seq, r.kind) for r in rows],
            [
                ("run-resume-1", 0, "request"),
                ("asst-1", 1, "response"),
                ("asst-1:1", 2, "request"),
                ("asst-1:2", 3, "response"),
            ],
        )
        self.assertEqual(rows[-1].content["parts"][0]["content"], "The answer is 4.")

    async def test_kill_between_side_effect_tool_and_stored_result_does_not_repeat_side_effect(
        self,
    ) -> None:
        # 1. Start the run and store step 1's ModelResponse calling schedule_follow_up.
        user_msg = build_user_message(
            message_id="run-side-effect",
            prompt="Remind me in an hour",
            parts=[{"type": "text", "text": "Remind me in an hour"}],
        )
        await ChatRunRepository.start(
            RunStart(
                id="run-side-effect",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=user_msg,
            )
        )
        when = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        await ChatRunRepository.save_steps(
            "run-side-effect",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(
                assistant_message_id="asst-se",
                messages=[
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="schedule_follow_up",
                                args={
                                    "title": "Follow up",
                                    "instruction": "Check back",
                                    "scheduled_for": when,
                                },
                                tool_call_id="tc-sched-1",
                            )
                        ]
                    )
                ],
            ),
        )
        # 2. The side-effecting tool actually executed and stored its job before crash,
        #    but the server died BEFORE the ToolReturnPart was saved!
        ctx = RunContext(
            deps=RunDeps(thread_id="c1", resource_id="u1", run_id="run-side-effect", timezone="UTC"),
            model=MagicMock(),
            usage=MagicMock(),
            prompt="Remind me in an hour",
            tool_call_id="tc-sched-1",
        )
        defer_mock = AsyncMock()
        with patch("src.tools.schedule_follow_up.defer_follow_up", new=defer_mock):
            first_result = await schedule_follow_up(
                ctx,
                title="Follow up",
                instruction="Check back",
                scheduled_for=when,
            )
        self.assertTrue(first_result.success)
        self.assertEqual(defer_mock.await_count, 1)

        # Process dies and restarts.
        await self.run_engine.recover()

        # 3. Resume: the cut-off call MUST be reported as interrupted (not silently re-run).
        seen_messages: list[list[ModelMessage]] = []

        def on_request(msgs: list[ModelMessage]) -> None:
            seen_messages.append(list(msgs))

        model = _ScriptedModel(
            [_ScriptedTurn(text="The reminder call was interrupted; please check.")],
            on_request=on_request,
        )
        agent: Agent[RunDeps, str] = Agent(
            model, deps_type=RunDeps, tools=[schedule_follow_up]
        )

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.tools.schedule_follow_up.defer_follow_up", new=defer_mock),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            response = await self.client.post("/api/v1/runs/run-side-effect/resume")

        self.assertEqual(response.status_code, 200, response.text)
        # No second enqueue or second scheduled_job row.
        self.assertEqual(defer_mock.await_count, 1)
        async with self.Session() as session:
            jobs = list(await session.scalars(select(ScheduledJob)))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].job_id, first_result.job_id)

        # Model saw the synthetic interrupted ToolReturnPart.
        self.assertEqual(len(seen_messages), 1)
        tool_return_msg = seen_messages[0][-1]
        self.assertIsInstance(tool_return_msg, ModelRequest)
        (part,) = tool_return_msg.parts
        self.assertIsInstance(part, ToolReturnPart)
        self.assertEqual(part.tool_call_id, "tc-sched-1")
        self.assertTrue(part.content["interrupted"])

        run, rows = await self._run_rows("run-side-effect")
        assert run is not None
        self.assertEqual((run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN))
        self.assertEqual(len(rows), 4)

    async def test_cutoff_non_readonly_mcp_tool_pauses_as_waiting_input_ask(self) -> None:
        user_msg = build_user_message(
            message_id="run-mcp-cutoff",
            prompt="Open an issue",
            parts=[{"type": "text", "text": "Open an issue"}],
        )
        await ChatRunRepository.start(
            RunStart(
                id="run-mcp-cutoff",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=user_msg,
            )
        )
        await ChatRunRepository.save_steps(
            "run-mcp-cutoff",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(
                assistant_message_id="asst-mcp",
                messages=[
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="mcp__github__create_issue",
                                args={"title": "Bug"},
                                tool_call_id="tc-mcp-1",
                            )
                        ]
                    )
                ],
            ),
        )
        await self.run_engine.recover()

        with (
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            response = await self.client.post("/api/v1/runs/run-mcp-cutoff/resume")

        self.assertEqual(response.status_code, 200, response.text)
        frames = _parse_sse(response.text)

        perm_events = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-permission"
        ]
        self.assertEqual(len(perm_events), 1)
        self.assertEqual(perm_events[0]["toolName"], "mcp__github__create_issue")
        self.assertEqual(perm_events[0]["toolCallId"], "tc-mcp-1")

        status_events = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-run-status"
        ]
        self.assertEqual(
            status_events,
            [
                {"runId": "run-mcp-cutoff", "status": "running"},
                {"runId": "run-mcp-cutoff", "status": "waiting_input"},
            ],
        )

        run, _ = await self._run_rows("run-mcp-cutoff")
        assert run is not None
        self.assertEqual(run.status, RUN_WAITING_INPUT)
        self.assertIsNone(run.stop_reason)
        self.assertIsNone(run.completed_at)

        async with self.Session() as session:
            reqs = list(
                await session.scalars(
                    select(RunRequest).where(RunRequest.run_id == "run-mcp-cutoff")
                )
            )
        self.assertEqual(len(reqs), 1)
        self.assertEqual(
            (reqs[0].kind, reqs[0].status, reqs[0].tool_name, reqs[0].tool_call_id),
            ("permission", "pending", "mcp__github__create_issue", "tc-mcp-1"),
        )

    async def test_limit_stop_stores_stop_reason_and_streams_data_run_status(self) -> None:
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="noop", args={}, tool_call_id="tc-1"
                        )
                    ]
                ),
                _ScriptedTurn(text="Should not run"),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool_plain
        def noop() -> str:
            return "ok"

        frames: list[dict | str] = []
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            async for raw in workflow_sse_source(
                stream_id="run-max-steps",
                prompt="Loop forever",
                thread_id="c1",
                user_id="u1",
                user_message_parts=[{"type": "text", "text": "Loop forever"}],
                chat_model="fake-model",
                limits=RunLimits(
                    max_steps=1,
                    max_tokens=100_000,
                    max_cost_usd=Decimal("10"),
                    timeout_seconds=60.0,
                ),
            ):
                frames.append(raw if raw == "[DONE]" else json.loads(raw))

        status_events = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-run-status"
        ]
        self.assertEqual(
            status_events,
            [
                {"runId": "run-max-steps", "status": "running"},
                {
                    "runId": "run-max-steps",
                    "status": "completed",
                    "stopReason": "max_steps",
                },
            ],
        )
        run, rows = await self._run_rows("run-max-steps")
        assert run is not None
        self.assertEqual((run.status, run.stop_reason), (RUN_COMPLETED, STOP_MAX_STEPS))
        self.assertIn("maximum number of steps", rows[-1].content["parts"][0]["content"])

    async def test_resume_api_error_cases_and_openapi(self) -> None:
        # Unknown run -> 404.
        missing = await self.client.post("/api/v1/runs/no-such-run/resume")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "not_found")

        # Completed run -> 409 conflict.
        await ChatRunRepository.start(
            RunStart(id="done-run", chat_id="c1", user_id="u1")
        )
        await ChatRunRepository.mark_failed("done-run", "boom")
        not_interrupted = await self.client.post("/api/v1/runs/done-run/resume")
        self.assertEqual(not_interrupted.status_code, 409)
        self.assertEqual(not_interrupted.json()["error"]["code"], "conflict")

        # Another run owns the chat -> 409 conflict.
        await ChatRunRepository.start(
            RunStart(id="interrupted-run", chat_id="c1", user_id="u1")
        )
        await self.run_engine.recover()
        await ChatRunRepository.start(
            RunStart(id="active-run", chat_id="c1", user_id="u1")
        )
        busy = await self.client.post("/api/v1/runs/interrupted-run/resume")
        self.assertEqual(busy.status_code, 409)
        self.assertEqual(busy.json()["error"]["code"], "conflict")

        # OpenAPI includes resumeRun.
        doc = (await self.client.get("/api/v1/openapi.json")).json()
        self.assertEqual(
            doc["paths"]["/api/v1/runs/{run_id}/resume"]["post"]["operationId"],
            "resumeRun",
        )


if __name__ == "__main__":
    unittest.main()
