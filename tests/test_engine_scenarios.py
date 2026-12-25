"""Crash, recovery, overlap and reconnect scenarios driven through the real
RunEngine, the run loop and Postgres.

A `PauseAt` fault injector holds the live run at a named checkpoint; the test
then shuts the engine down (what a server restart does) and recovers with a
fresh engine, or sends overlapping messages and reconnects a client while the
run is held. Failures name the scenario, version and run id and write a JSON
trace to SCENARIO_TRACE_DIR.

Skipped when PGHOST is unset. With AGENT_SCENARIOS_REQUIRE_DB=1 (the CI
agent-scenarios job) a missing database is an error instead of a skip.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import unittest
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.faults import FailAt, PauseAt
from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import (
    Artifact,
    ArtifactVersion,
    Chat,
    ChatRun,
    Message,
    RunRequest,
    ScheduledJob,
)
from src.deps import RunDeps
from src.domain.artifact import ArtifactRepository
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    RunRecord,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.run_request.models import (
    REQUEST_KIND_QUESTION,
    REQUEST_STATUS_ANSWERED,
    RunRequestRecord,
)
from src.domain.run_request.repository import RunRequestRepository
from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage
from src.tools.artifact import artifact_create, artifact_read
from src.tools.question import question
from src.tools.schedule_follow_up import schedule_follow_up
from src.workflow.faults import (
    AFTER_ANSWER_COMMIT,
    AFTER_RESUME_COMMIT,
    AFTER_TOOL_BEFORE_STORE,
    MID_MODEL_STREAM,
)
from src.workflow.run_record import build_step_records, build_user_message

CHAT_ID = "c1"
USER_ID = "u1"
WAIT_SECONDS = 10


def setUpModule() -> None:
    if os.environ.get("AGENT_SCENARIOS_REQUIRE_DB") == "1" and not os.environ.get(
        "PGHOST"
    ):
        raise RuntimeError("AGENT_SCENARIOS_REQUIRE_DB is set but PGHOST is not")


def _trace_dir() -> Path:
    configured = os.environ.get("SCENARIO_TRACE_DIR")
    path = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / "agent-scenario-traces"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _msg_body(message_id: str, text: str, *, mode: str | None = None) -> dict:
    payload: dict = {
        "message": {"id": message_id, "parts": [{"type": "text", "text": text}]}
    }
    if mode is not None:
        payload["mode"] = mode
    return payload


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def _kinds(messages: list[ModelMessage]) -> list[str]:
    return [message.kind for message in messages]


def _job(run_id: str, text: str) -> RunJob:
    parts = [{"type": "text", "text": text}]
    return RunJob(
        id=run_id,
        chat_id=CHAT_ID,
        user_id=USER_ID,
        messages=[{"id": run_id, "role": "user", "parts": parts}],
        user_message=UserMessage(parts=parts),
    )


def _agent(tools: list[Any]) -> Agent[RunDeps, str | DeferredToolRequests]:
    return Agent(
        ScriptedModel([]),
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        tools=tools,
    )


class TestEngineScenarios(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self._engines: list[RunEngine] = []
        self.settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )

    def _client(self, engine: RunEngine) -> httpx.AsyncClient:
        app = create_app(
            self.settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=engine,
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser(USER_ID)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(client.aclose)
        return client

    def _engine(self, **kwargs: Any) -> RunEngine:
        engine = RunEngine(**kwargs)
        self._engines.append(engine)
        return engine

    async def asyncTearDown(self) -> None:
        # Runs before the database is dropped; a run still holding a connection
        # would make DROP DATABASE fail.
        for engine in self._engines:
            await engine.shutdown()
        await super().asyncTearDown()

    @contextlib.contextmanager
    def _serving(
        self, agent: Agent[RunDeps, str], model: ScriptedModel
    ) -> Iterator[None]:
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            yield

    @contextlib.asynccontextmanager
    async def _traced(
        self, scenario: str, version: int, run_id: str
    ) -> AsyncIterator[None]:
        try:
            yield
        except Exception as exc:
            run, rows = await self._run_rows(run_id)
            trace = {
                "scenario": f"{scenario}.v{version}",
                "run_id": run_id,
                "failure": f"{type(exc).__name__}: {exc}",
                "run": None
                if run is None
                else {"status": run.status, "stop_reason": run.stop_reason},
                "rows": [[row.seq, row.kind] for row in rows],
            }
            path = _trace_dir() / f"{scenario}.v{version}.{run_id}.json"
            path.write_text(json.dumps(trace, indent=2, default=str))
            raise AssertionError(
                f"scenario {scenario}.v{version} run {run_id} failed: "
                f"{type(exc).__name__}: {exc} (trace: {path})"
            ) from exc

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

    async def _chat_runs(self) -> list[ChatRun]:
        async with self.Session() as session:
            return list(
                await session.scalars(
                    select(ChatRun)
                    .where(ChatRun.chat_id == CHAT_ID)
                    .order_by(ChatRun.started_at)
                )
            )

    async def _wait_for_queue(self, client: httpx.AsyncClient, count: int) -> None:
        for _ in range(int(WAIT_SECONDS / 0.01)):
            response = await client.get(f"/api/v1/chats/{CHAT_ID}/queue")
            if response.status_code == 200 and len(response.json()) >= count:
                return
            await asyncio.sleep(0.01)
        self.fail(f"queue never reached {count} message(s)")

    async def test_crash_mid_stream_keeps_tool_result_and_resume_does_not_rerun_tool(
        self,
    ) -> None:
        run_id = "run-crash-stream"
        async with self._traced("recovery.crash-mid-stream", 1, run_id):
            calls: list[str] = []

            def calc(expr: str) -> str:
                """Evaluate an arithmetic expression."""
                calls.append(expr)
                return "4"

            agent = _agent([calc])
            faults = PauseAt(MID_MODEL_STREAM)
            engine = self._engine(faults=faults)
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="calc",
                                args={"expr": "2+2"},
                                tool_call_id="tc-1",
                            )
                        ]
                    ),
                    ScriptedTurn(text="The answer is 4."),
                ]
            )
            with self._serving(agent, first):
                await engine.start(_job(run_id, "Compute 2+2"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            run, rows = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)
            self.assertEqual(
                [row.kind for row in rows][:3], ["request", "response", "request"]
            )

            restarted = self._engine()
            self.assertEqual(await restarted.recover(), [])
            resumed = ScriptedModel([ScriptedTurn(text="The answer is 4.")])
            with self._serving(agent, resumed):
                response = await self._client(restarted).post(
                    f"/api/v1/runs/{run_id}/resume"
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(calls, ["2+2"])
            # The partial answer was stored as a completed response, so resume does
            # not call the model. The partial-answer gap is covered by the
            # expected-failure test below.
            self.assertEqual(resumed.calls, 0)
            run, rows = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(
                (run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN)
            )
            self.assertEqual(
                rows[-1].content["parts"][0]["content"], "The answer is 4."
            )

    @unittest.expectedFailure
    async def test_resume_asks_model_to_finish_an_interrupted_answer(self) -> None:
        # Known gap: an interrupted run stores its partial answer as a completed
        # response, so resume treats the turn as finished and never asks the
        # model to finish it. Remove the decorator once resume re-asks the model.
        run_id = "run-crash-partial-answer"
        async with self._traced("recovery.resume-finishes-partial-answer", 1, run_id):
            agent = _agent([])
            faults = PauseAt(MID_MODEL_STREAM)
            engine = self._engine(faults=faults)
            first = ScriptedModel([ScriptedTurn(text="The answer is 4.")])
            with self._serving(agent, first):
                await engine.start(_job(run_id, "Compute 2+2"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            restarted = self._engine()
            await restarted.recover()
            seen: list[list[str]] = []
            resumed = ScriptedModel(
                [ScriptedTurn(text="The answer is 4.")],
                on_request=lambda msgs: seen.append(_kinds(msgs)),
            )
            with self._serving(agent, resumed):
                response = await self._client(restarted).post(
                    f"/api/v1/runs/{run_id}/resume"
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(seen, [["request", "response", "request"]])

    async def test_crash_after_side_effect_before_store_runs_side_effect_once(
        self,
    ) -> None:
        run_id = "run-crash-side-effect"
        async with self._traced("recovery.crash-after-tool-before-store", 1, run_id):
            when = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
            agent = _agent([schedule_follow_up])
            faults = PauseAt(AFTER_TOOL_BEFORE_STORE)
            engine = self._engine(faults=faults)
            defer = AsyncMock()
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="schedule_follow_up",
                                args={
                                    "title": "Follow up",
                                    "instruction": "Check back",
                                    "scheduled_for": when,
                                },
                                tool_call_id="tc-sched",
                            )
                        ]
                    ),
                    ScriptedTurn(text="Reminder scheduled."),
                ]
            )
            with (
                self._serving(agent, first),
                patch("src.tools.schedule_follow_up.defer_follow_up", new=defer),
            ):
                await engine.start(_job(run_id, "Remind me in an hour"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            self.assertEqual(defer.await_count, 1)
            run, rows = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)
            self.assertEqual([row.kind for row in rows], ["request", "response"])

            restarted = self._engine()
            await restarted.recover()
            seen: list[list[ModelMessage]] = []
            resumed = ScriptedModel(
                [ScriptedTurn(text="The reminder was interrupted; please check.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            with (
                self._serving(agent, resumed),
                patch("src.tools.schedule_follow_up.defer_follow_up", new=defer),
            ):
                response = await self._client(restarted).post(
                    f"/api/v1/runs/{run_id}/resume"
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(defer.await_count, 1)
            async with self.Session() as session:
                jobs = list(await session.scalars(select(ScheduledJob)))
            self.assertEqual(len(jobs), 1)
            (interrupted,) = seen[0][-1].parts
            self.assertIsInstance(interrupted, ToolReturnPart)
            self.assertTrue(interrupted.content["interrupted"])
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_COMPLETED)

    async def test_new_message_after_crash_mid_tool_call_repairs_history(self) -> None:
        first_run_id = "run-crash-then-new-msg"
        second_run_id = "run-after-crash-new-msg"
        async with self._traced(
            "recovery.new-message-after-cutoff-tool", 1, second_run_id
        ):

            def calc(expr: str) -> str:
                """Evaluate an arithmetic expression."""
                return "4"

            agent = _agent([calc])
            faults = PauseAt(AFTER_TOOL_BEFORE_STORE)
            engine = self._engine(faults=faults)
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="calc",
                                args={"expr": "2+2"},
                                tool_call_id="tc-orphan",
                            )
                        ]
                    ),
                    ScriptedTurn(text="The answer is 4."),
                ]
            )
            with self._serving(agent, first):
                await engine.start(_job(first_run_id, "Compute 2+2"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            run, rows = await self._run_rows(first_run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)
            self.assertEqual([row.kind for row in rows], ["request", "response"])

            restarted = self._engine()
            await restarted.recover()
            seen: list[list[ModelMessage]] = []
            follow_up = ScriptedModel(
                [ScriptedTurn(text="It is 4.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            with self._serving(agent, follow_up):
                response = await self._client(restarted).post(
                    f"/api/v1/chats/{CHAT_ID}/messages",
                    json=_msg_body(second_run_id, "Try again"),
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(seen), 1)
            tool_returns = [
                part
                for msg in seen[0]
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            self.assertEqual(len(tool_returns), 1)
            self.assertEqual(tool_returns[0].tool_call_id, "tc-orphan")
            self.assertTrue(tool_returns[0].content["interrupted"])
            second_run, _ = await self._run_rows(second_run_id)
            assert second_run is not None
            self.assertEqual(
                (second_run.status, second_run.stop_reason),
                (RUN_COMPLETED, STOP_END_TURN),
            )

    async def test_waiting_input_survives_restart_and_answer_resumes_run(self) -> None:
        run_id = "run-waiting-restart"
        async with self._traced("recovery.waiting-input-restart", 1, run_id):
            await ChatRunRepository.start(
                RunStart(
                    id=run_id,
                    chat_id=CHAT_ID,
                    user_id=USER_ID,
                    model="fake-model",
                    user_message=build_user_message(
                        message_id=run_id,
                        prompt="Set up a database",
                        parts=[{"type": "text", "text": "Set up a database"}],
                    ),
                )
            )
            question = ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="question",
                        args={"question": "Which database should I use?"},
                        tool_call_id="tc-q",
                    )
                ]
            )
            await ChatRunRepository.save(
                RunRecord(
                    id=run_id,
                    chat_id=CHAT_ID,
                    user_id=USER_ID,
                    status=RUN_WAITING_INPUT,
                    model="fake-model",
                    assistant_messages=build_step_records(
                        assistant_message_id="asst-q", messages=[question]
                    ),
                )
            )
            await RunRequestRepository.create_many(
                [
                    RunRequestRecord(
                        id="req-q",
                        run_id=run_id,
                        kind=REQUEST_KIND_QUESTION,
                        tool_call_id="tc-q",
                        tool_name="question",
                        payload={"question": "Which database should I use?"},
                    )
                ]
            )

            restarted = self._engine()
            self.assertEqual(await restarted.recover(), [])
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_WAITING_INPUT)

            seen: list[list[ModelMessage]] = []
            model = ScriptedModel(
                [ScriptedTurn(text="Configured PostgreSQL.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            agent = _agent([])
            with self._serving(agent, model):
                response = await self._client(restarted).post(
                    f"/api/v1/chats/{CHAT_ID}/messages",
                    json=_msg_body("m-answer", "Use PostgreSQL"),
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-stream-id"], run_id)
            async with self.Session() as session:
                req = await session.get(RunRequest, "req-q")
            assert req is not None
            self.assertEqual(req.status, REQUEST_STATUS_ANSWERED)
            self.assertEqual(
                _user_texts(seen[0]), ["Set up a database", "Use PostgreSQL"]
            )
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_COMPLETED)

    async def test_question_tool_waiting_input_survives_restart_and_answers_endpoint_resumes(
        self,
    ) -> None:
        run_id = "run-question-restart-answer"
        async with self._traced("recovery.question-tool-restart-answer", 1, run_id):
            agent = _agent([question])
            engine = self._engine()
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="question",
                                args={
                                    "questions": [
                                        {
                                            "question": "Which cloud provider?",
                                            "options": [
                                                {"label": "Fly.io"},
                                                {"label": "AWS"},
                                            ],
                                        }
                                    ]
                                },
                                tool_call_id="tc-q-engine",
                            )
                        ]
                    )
                ]
            )
            with (
                self._serving(agent, first),
                patch("src.runs.engine.push_input_needed", AsyncMock()) as push_input,
            ):
                ask_res = await self._client(engine).post(
                    f"/api/v1/chats/{CHAT_ID}/messages",
                    json=_msg_body(run_id, "Deploy the app"),
                )
                await asyncio.gather(*list(engine._settling), return_exceptions=True)
            self.assertEqual(ask_res.status_code, 200, ask_res.text)
            self.assertEqual(push_input.await_count, 1)

            # Shut down the process while the run is waiting for input.
            await engine.shutdown()
            restarted = self._engine()
            self.assertEqual(await restarted.recover(), [])

            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_WAITING_INPUT)
            pending = await RunRequestRepository.list_pending(run_id)
            self.assertEqual(len(pending), 1)
            request_id = pending[0].id

            seen: list[list[ModelMessage]] = []
            resumed_model = ScriptedModel(
                [ScriptedTurn(text="Deploying to Fly.io.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            with self._serving(agent, resumed_model):
                answer_res = await self._client(restarted).post(
                    f"/api/v1/runs/{run_id}/answers",
                    json={"requestId": request_id, "answer": ["Fly.io"]},
                )

            self.assertEqual(answer_res.status_code, 200, answer_res.text)
            self.assertEqual(answer_res.headers["x-stream-id"], run_id)
            tool_returns = [
                part
                for msg in seen[0]
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            self.assertEqual(len(tool_returns), 1)
            self.assertEqual(tool_returns[0].tool_call_id, "tc-q-engine")
            self.assertIn("Fly.io", str(tool_returns[0].content))
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(
                (run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN)
            )

    async def test_resume_post_commit_failure_restores_interrupted_so_retry_succeeds(
        self,
    ) -> None:
        run_id = "run-resume-post-commit-fault"
        async with self._traced("recovery.resume-post-commit-fault", 1, run_id):
            await ChatRunRepository.start(
                RunStart(
                    id=run_id,
                    chat_id=CHAT_ID,
                    user_id=USER_ID,
                    model="fake-model",
                    user_message=build_user_message(
                        message_id=run_id,
                        prompt="Continue my task",
                        parts=[{"type": "text", "text": "Continue my task"}],
                    ),
                )
            )
            await ChatRunRepository.mark_interrupted(run_id, "prior crash")

            fault = FailAt(AFTER_RESUME_COMMIT, RuntimeError("db blip after resume"))
            engine = self._engine(faults=fault)
            with self.assertRaisesRegex(RuntimeError, "db blip after resume"):
                await engine.resume(run_id, USER_ID)

            # Registration was released and DB status restored to `interrupted`.
            self.assertIsNone(engine.get(run_id))
            self.assertIsNone(engine.active_for_chat(CHAT_ID))
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)

            # Retry via `/resume` succeeds without a server restart.
            agent = _agent([])
            model = ScriptedModel([ScriptedTurn(text="Recovered and finished.")])
            with self._serving(agent, model):
                response = await self._client(engine).post(
                    f"/api/v1/runs/{run_id}/resume"
                )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("Recovered and finished.", response.text)
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(
                (run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN)
            )

    async def test_answer_post_commit_failure_restores_interrupted_preserving_answers(
        self,
    ) -> None:
        run_id = "run-answer-post-commit-fault"
        async with self._traced("recovery.answer-post-commit-fault", 1, run_id):
            agent = _agent([question])
            fault = FailAt(AFTER_ANSWER_COMMIT, RuntimeError("db blip after answer"))
            engine = self._engine(faults=fault)
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="question",
                                args={
                                    "questions": [
                                        {
                                            "question": "Pick region",
                                            "options": [
                                                {"label": "eu-central"},
                                                {"label": "us-east"},
                                            ],
                                        }
                                    ]
                                },
                                tool_call_id="tc-ans-fault",
                            )
                        ]
                    )
                ]
            )
            with (
                self._serving(agent, first),
                patch("src.runs.engine.push_input_needed", AsyncMock()),
            ):
                ask_res = await self._client(engine).post(
                    f"/api/v1/chats/{CHAT_ID}/messages",
                    json=_msg_body(run_id, "Deploy"),
                )
                await asyncio.gather(*list(engine._settling), return_exceptions=True)
            self.assertEqual(ask_res.status_code, 200, ask_res.text)
            pending = await RunRequestRepository.list_pending(run_id)
            self.assertEqual(len(pending), 1)
            request_id = pending[0].id

            # Answer commits to Postgres, then preparation fails at AFTER_ANSWER_COMMIT.
            with self.assertRaisesRegex(RuntimeError, "db blip after answer"):
                await engine.answer_request(
                    run_id,
                    USER_ID,
                    request_id=request_id,
                    answer="eu-central",
                )

            # Run is restored to `interrupted` while the committed answer stays persisted.
            self.assertIsNone(engine.get(run_id))
            self.assertIsNone(engine.active_for_chat(CHAT_ID))
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)
            async with self.Session() as session:
                req = await session.get(RunRequest, request_id)
            assert req is not None
            self.assertEqual(req.status, REQUEST_STATUS_ANSWERED)
            self.assertEqual(
                req.answer,
                {"answers": [["eu-central"]], "text": "eu-central", "via": "answer"},
            )

            # Retrying via `/resume` picks up the saved answer and completes.
            seen: list[list[ModelMessage]] = []
            resumed_model = ScriptedModel(
                [ScriptedTurn(text="Deployed to eu-central after retry.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            with self._serving(agent, resumed_model):
                resume_res = await self._client(engine).post(
                    f"/api/v1/runs/{run_id}/resume"
                )
            self.assertEqual(resume_res.status_code, 200, resume_res.text)
            self.assertIn("Deployed to eu-central after retry.", resume_res.text)
            tool_returns = [
                part
                for msg in seen[0]
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            self.assertEqual(len(tool_returns), 1)
            self.assertEqual(tool_returns[0].tool_call_id, "tc-ans-fault")
            self.assertIn("eu-central", str(tool_returns[0].content))
            run, _ = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(
                (run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN)
            )

    async def test_overlapping_message_steers_into_the_one_active_run(self) -> None:
        run_id = "run-overlap-steer"
        async with self._traced("overlap.steer-into-active-run", 1, run_id):
            agent = _agent([])
            faults = PauseAt(MID_MODEL_STREAM)
            engine = self._engine(faults=faults)
            seen: list[list[str]] = []
            model = ScriptedModel(
                [ScriptedTurn(text="First part."), ScriptedTurn(text="Second part.")],
                on_request=lambda msgs: seen.append(_user_texts(msgs)),
            )
            client = self._client(engine)
            with self._serving(agent, model):
                await engine.start(_job(run_id, "Explain it"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                steer = asyncio.create_task(
                    client.post(
                        f"/api/v1/chats/{CHAT_ID}/messages",
                        json=_msg_body("m-steer", "Also mention costs", mode="steer"),
                    )
                )
                await self._wait_for_queue(client, 1)
                faults.release()
                response = await asyncio.wait_for(steer, WAIT_SECONDS)

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-active-run-id"], run_id)
            self.assertEqual(response.headers["x-queue-mode"], "steer")
            runs = await self._chat_runs()
            self.assertEqual([r.id for r in runs], [run_id])
            self.assertEqual(runs[0].status, RUN_COMPLETED)
            self.assertEqual(seen[1], ["Explain it", "Also mention costs"])

    async def test_queued_messages_run_one_after_another_in_order(self) -> None:
        run_id = "run-overlap-queue"
        async with self._traced("overlap.queue-in-order", 1, run_id):
            agent = _agent([])
            faults = PauseAt(MID_MODEL_STREAM)
            engine = self._engine(faults=faults)
            model = ScriptedModel(
                [
                    ScriptedTurn(text="One."),
                    ScriptedTurn(text="Two."),
                    ScriptedTurn(text="Three."),
                ]
            )
            client = self._client(engine)
            with self._serving(agent, model):
                await engine.start(_job(run_id, "First question"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                second = asyncio.create_task(
                    client.post(
                        f"/api/v1/chats/{CHAT_ID}/messages",
                        json=_msg_body("m-second", "Second question", mode="queue"),
                    )
                )
                await self._wait_for_queue(client, 1)
                third = asyncio.create_task(
                    client.post(
                        f"/api/v1/chats/{CHAT_ID}/messages",
                        json=_msg_body("m-third", "Third question", mode="queue"),
                    )
                )
                await self._wait_for_queue(client, 2)
                faults.release()
                responses = await asyncio.wait_for(
                    asyncio.gather(second, third), WAIT_SECONDS
                )
                for _ in range(int(WAIT_SECONDS / 0.02)):
                    runs = await self._chat_runs()
                    if len(runs) == 3 and all(r.status == RUN_COMPLETED for r in runs):
                        break
                    await asyncio.sleep(0.02)

            self.assertEqual(
                [r.headers["x-queue-mode"] for r in responses], ["queue", "queue"]
            )
            self.assertEqual(
                [(r.id, r.status) for r in runs],
                [
                    (run_id, RUN_COMPLETED),
                    ("m-second", RUN_COMPLETED),
                    ("m-third", RUN_COMPLETED),
                ],
            )
            async with self.Session() as session:
                stored = await session.scalar(
                    select(func.count())
                    .select_from(Message)
                    .where(Message.chat_id == CHAT_ID)
                )
            self.assertEqual(stored, 6)

    async def test_reconnected_client_replays_complete_ordered_stream(self) -> None:
        run_id = "run-reconnect"
        async with self._traced("streaming.reconnect-replays-in-order", 1, run_id):
            agent = _agent([])
            faults = PauseAt(MID_MODEL_STREAM)
            engine = self._engine(faults=faults)
            model = ScriptedModel([ScriptedTurn(text="Hello there, friend.")])
            with self._serving(agent, model):
                started = await engine.start(_job(run_id, "Say hello"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                run = started.run
                assert run is not None

                early: list[str] = []
                first_client = run.broadcaster.subscribe()
                async for chunk in first_client:
                    if chunk is not None:
                        early.append(chunk)
                    if len(early) == 2:
                        break
                await first_client.aclose()
                faults.release()
                await asyncio.wait_for(run.finished.wait(), WAIT_SECONDS)

            replay = [
                chunk
                async for chunk in run.broadcaster.subscribe()
                if chunk is not None
            ]
            self.assertEqual(replay[:2], early)
            self.assertEqual(replay[-1], "[DONE]")
            types = [json.loads(chunk)["type"] for chunk in replay if chunk != "[DONE]"]
            self.assertEqual(types[0], "start")
            self.assertEqual(types[-1], "finish")
            text = "".join(
                json.loads(chunk)["delta"]
                for chunk in replay
                if chunk != "[DONE]" and json.loads(chunk)["type"] == "text-delta"
            )
            self.assertEqual(text, "Hello there, friend.")
            self.assertEqual(types.count("text-start"), 1)
            self.assertEqual(types.count("text-end"), 1)

    async def test_cutoff_artifact_create_reconciles_committed_version_and_card_on_resume(
        self,
    ) -> None:
        run_id = "run-cutoff-artifact"
        async with self._traced(
            "artifacts.cutoff-create-reconciled-on-resume", 1, run_id
        ):
            agent = _agent([artifact_create])
            faults = PauseAt(AFTER_TOOL_BEFORE_STORE)
            engine = self._engine(faults=faults)
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="artifact_create",
                                args={
                                    "title": "Status Board",
                                    "kind": "html",
                                    "summary": "Initial board",
                                    "content": "<h1>Status v1</h1>",
                                },
                                tool_call_id="tc-art-cutoff",
                            )
                        ]
                    ),
                    ScriptedTurn(text="Created Status Board."),
                ]
            )
            with self._serving(agent, first):
                await engine.start(_job(run_id, "Build a status board"))
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            run, rows = await self._run_rows(run_id)
            assert run is not None
            self.assertEqual(run.status, RUN_INTERRUPTED)
            self.assertEqual([row.kind for row in rows], ["request", "response"])
            async with self.Session() as session:
                committed_arts = list(await session.scalars(select(Artifact)))
                committed_vers = list(await session.scalars(select(ArtifactVersion)))
            self.assertEqual(len(committed_arts), 1)
            self.assertEqual(len(committed_vers), 1)
            art_id = committed_arts[0].id

            restarted = self._engine()
            await restarted.recover()
            seen: list[list[ModelMessage]] = []
            resumed = ScriptedModel(
                [ScriptedTurn(text="Status Board v1 is ready.")],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            client = self._client(restarted)
            with self._serving(agent, resumed):
                response = await client.post(f"/api/v1/runs/{run_id}/resume")

            self.assertEqual(response.status_code, 200, response.text)
            (reconciled_part,) = seen[0][-1].parts
            self.assertIsInstance(reconciled_part, ToolReturnPart)
            self.assertEqual(
                reconciled_part.content,
                {
                    "success": True,
                    "artifact_id": art_id,
                    "version": 1,
                    "title": "Status Board",
                    "kind": "html",
                    "language": None,
                    "summary": "Initial board",
                },
            )
            async with self.Session() as session:
                self.assertEqual(
                    await session.scalar(select(func.count()).select_from(Artifact)), 1
                )
                self.assertEqual(
                    await session.scalar(
                        select(func.count()).select_from(ArtifactVersion)
                    ),
                    1,
                )
            chat_detail = await client.get(f"/api/v1/chats/{CHAT_ID}")
            self.assertEqual(chat_detail.status_code, 200)
            assistant_msgs = [
                m for m in chat_detail.json()["messages"] if m["role"] == "assistant"
            ]
            self.assertEqual(len(assistant_msgs), 1)
            card_parts = [
                p
                for p in assistant_msgs[0]["parts"]
                if p.get("type") == "data-artifact"
            ]
            self.assertEqual(len(card_parts), 1)
            self.assertEqual(card_parts[0]["data"]["artifactId"], art_id)
            self.assertEqual(card_parts[0]["data"]["version"], 1)

    async def test_incognito_run_on_regular_chat_preserves_incognito_mode_after_resume(
        self,
    ) -> None:
        run_id = "run-incog-resume-guard"
        async with self._traced(
            "artifacts.incognito-preserved-across-resume", 1, run_id
        ):
            async with self.Session() as session, session.begin():
                session.add(Chat(id="c-reg-2", user_id=USER_ID, title="Other Regular"))
            reg_artifact = await ArtifactRepository.create(
                user_id=USER_ID,
                chat_id="c-reg-2",
                title="Private Plan",
                kind="markdown",
                content="# Account Plan",
                incognito=False,
            )

            def noop() -> str:
                """No-op helper used to pause before tool return persistence."""
                return "ok"

            agent = _agent([noop, artifact_create, artifact_read])
            faults = PauseAt(AFTER_TOOL_BEFORE_STORE)
            engine = self._engine(faults=faults)
            first = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="noop",
                                args={},
                                tool_call_id="tc-noop",
                            )
                        ]
                    ),
                    ScriptedTurn(text="Starting..."),
                ]
            )
            incog_job = RunJob(
                id=run_id,
                chat_id=CHAT_ID,
                user_id=USER_ID,
                messages=[
                    {
                        "id": run_id,
                        "role": "user",
                        "parts": [
                            {"type": "text", "text": "Try reading regular artifact"}
                        ],
                    }
                ],
                user_message=UserMessage(
                    parts=[{"type": "text", "text": "Try reading regular artifact"}]
                ),
                is_incognito=True,
            )
            with self._serving(agent, first):
                await engine.start(incog_job)
                await asyncio.wait_for(faults.reached.wait(), WAIT_SECONDS)
                await engine.shutdown()

            restarted = self._engine()
            await restarted.recover()
            seen: list[list[ModelMessage]] = []
            resumed = ScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="artifact_read",
                                args={"artifact_id": reg_artifact.artifact_id},
                                tool_call_id="tc-read-reg",
                            ),
                            ToolCallPart(
                                tool_name="artifact_create",
                                args={
                                    "title": "Mismatch Doc",
                                    "kind": "markdown",
                                    "content": "# Mismatch",
                                },
                                tool_call_id="tc-create-mismatch",
                            ),
                        ]
                    ),
                    ScriptedTurn(text="Blocked in incognito mode."),
                ],
                on_request=lambda msgs: seen.append(list(msgs)),
            )
            with self._serving(agent, resumed):
                response = await self._client(restarted).post(
                    f"/api/v1/runs/{run_id}/resume"
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(seen), 2)
            returns_by_id = {
                part.tool_call_id: part.model_response_str()
                for part in seen[1][-1].parts
                if isinstance(part, ToolReturnPart)
            }
            self.assertIn("artifact_not_found", returns_by_id["tc-read-reg"])
            self.assertIn(
                "incognito_mode_mismatch", returns_by_id["tc-create-mismatch"]
            )


if __name__ == "__main__":
    unittest.main()
