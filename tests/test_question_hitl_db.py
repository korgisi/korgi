"""End-to-end tests for the human-in-the-loop `question` tool: waiting_input
state, `data-question` streaming, `input_needed` push notifications,
`POST /api/v1/runs/{id}/answers`, cancel-by-message, and server restarts while
waiting — against Alembic-migrated Postgres + real FastAPI app, RunEngine and
step loop.

Skipped when Postgres (PGHOST) is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolCallPart,
    ToolReturnPart,
)
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS
from test_step_loop import _ScriptedModel, _ScriptedTurn

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import ChatRun, RunRequest
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.run_request.models import (
    REQUEST_KIND_QUESTION,
    REQUEST_STATUS_ANSWERED,
    REQUEST_STATUS_PENDING,
)
from src.runs.engine import RunEngine
from src.runs.models import ActiveRun, RunJob, RunOutcome
from src.tools.calculator import calculate
from src.tools.question import question
from src.tools.ui_prompt import ui_prompt


def _parse_sse(text: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


def _msg_body(message_id: str, text: str, *, is_incognito: bool = False) -> dict:
    payload: dict = {
        "message": {
            "id": message_id,
            "parts": [{"type": "text", "text": text}],
        }
    }
    if is_incognito:
        payload["isIncognito"] = True
    return payload


def _tool_returns(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    return [
        (part.tool_call_id, part.content)
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]


def _hitl_agent(model: _ScriptedModel, extra_tools: list | None = None) -> Agent[RunDeps, str | DeferredToolRequests]:
    return Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        tools=[question, *(extra_tools or [])],
    )


class TestHumanInTheLoopQuestionDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        self.run_engine = RunEngine()
        self._engines: list[RunEngine] = [self.run_engine]
        self.app = self._build_app(self.run_engine)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def asyncTearDown(self) -> None:
        for engine in self._engines:
            await engine.shutdown()
        await super().asyncTearDown()

    async def _wait_settled(self, engine: RunEngine | None = None) -> None:
        target = engine or self.run_engine
        while target._settling or target._by_id:
            pending = [
                task
                for task in (
                    *target._settling,
                    *(run.task for run in target._by_id.values() if run.task),
                )
                if not task.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    def _build_app(self, engine: RunEngine):
        app = create_app(
            self.settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=engine,
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        return app

    async def _db_state(self, run_id: str) -> tuple[ChatRun | None, list[RunRequest]]:
        async with self.Session() as session:
            run = await session.get(ChatRun, run_id)
            reqs = list(
                await session.scalars(
                    select(RunRequest)
                    .where(RunRequest.run_id == run_id)
                    .order_by(RunRequest.created_at, RunRequest.id)
                )
            )
        return run, reqs

    async def test_ask_emits_data_question_pushes_input_needed_and_answers_endpoint_resumes(
        self,
    ) -> None:
        seen_returns: list[list[tuple[str, object]]] = []
        question_args = {
            "questions": [
                {
                    "question": "Which database should we use?",
                    "header": "Database",
                    "options": [
                        {"label": "PostgreSQL", "description": "Relational DB"},
                        {"label": "SQLite"},
                    ],
                    "multiple": False,
                },
                {
                    "question": "Which add-ons do you want?",
                    "header": "Add-ons",
                    "options": [
                        {"label": "Auth"},
                        {"label": "Metrics"},
                        {"label": "Caching"},
                    ],
                    "multiple": True,
                },
            ]
        }
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args=question_args,
                            tool_call_id="tc-q1",
                        )
                    ]
                ),
                _ScriptedTurn(text="Set up PostgreSQL with Auth and Metrics."),
            ],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        agent = _hitl_agent(model)
        push_input = AsyncMock(return_value=1)
        push_reply = AsyncMock(return_value=1)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", push_input),
            patch("src.runs.engine.push_reply_ready", push_reply),
        ):
            first_res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-hitl-1", "Set up my backend"),
            )
            await self._wait_settled()

        self.assertEqual(first_res.status_code, 200, first_res.text)
        first_frames = _parse_sse(first_res.text)

        # Stream emitted data-question and data-run-status(waiting_input).
        question_events = [
            f["data"]
            for f in first_frames
            if isinstance(f, dict) and f.get("type") == "data-question"
        ]
        self.assertEqual(len(question_events), 1)
        q_event = question_events[0]
        request_id = q_event["requestId"]
        self.assertEqual(q_event["runId"], "run-hitl-1")
        self.assertEqual(q_event["toolCallId"], "tc-q1")
        self.assertEqual(q_event["toolName"], "question")
        self.assertEqual(len(q_event["questions"]), 2)
        self.assertEqual(q_event["questions"][1]["multiple"], True)

        statuses = [
            f["data"]
            for f in first_frames
            if isinstance(f, dict) and f.get("type") == "data-run-status"
        ]
        self.assertEqual(
            statuses,
            [
                {"runId": "run-hitl-1", "status": "running"},
                {"runId": "run-hitl-1", "status": "waiting_input"},
            ],
        )

        # Push notification fired with kind `input_needed` ids and preview.
        push_input.assert_awaited_once_with(
            user_id="u1",
            chat_id="c1",
            run_id="run-hitl-1",
            request_id=request_id,
            body="Which database should we use?",
        )
        push_reply.assert_not_awaited()

        # Persisted DB state: waiting_input + pending run_request.
        run, reqs = await self._db_state("run-hitl-1")
        assert run is not None
        self.assertEqual(run.status, RUN_WAITING_INPUT)
        self.assertIsNone(run.stop_reason)
        self.assertIsNone(run.completed_at)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(
            (reqs[0].id, reqs[0].kind, reqs[0].status, reqs[0].tool_call_id),
            (request_id, REQUEST_KIND_QUESTION, REQUEST_STATUS_PENDING, "tc-q1"),
        )

        # GET /chats, GET /chats/{id}, and GET /runs/{id} surface the waiting state
        # so the app can render pending cards after relaunch.
        chats_list = (await self.client.get("/api/v1/chats")).json()
        self.assertEqual(chats_list["today"][0]["waitingRunId"], "run-hitl-1")

        chat_detail = (await self.client.get("/api/v1/chats/c1")).json()
        self.assertEqual(len(chat_detail["pendingRequests"]), 1)
        self.assertEqual(chat_detail["pendingRequests"][0]["id"], request_id)
        self.assertEqual(chat_detail["pendingRequests"][0]["kind"], "question")

        run_detail = (await self.client.get("/api/v1/runs/run-hitl-1")).json()
        self.assertEqual(run_detail["status"], "waiting_input")
        self.assertEqual(len(run_detail["pendingRequests"]), 1)
        self.assertEqual(run_detail["pendingRequests"][0]["id"], request_id)

        # Answer via POST /api/v1/runs/{id}/answers -> resumes same run.
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.engine.push_input_needed", push_input),
            patch("src.runs.engine.push_reply_ready", push_reply),
        ):
            answer_res = await self.client.post(
                "/api/v1/runs/run-hitl-1/answers",
                json={
                    "requestId": request_id,
                    "answer": [["PostgreSQL"], ["Auth", "Metrics"]],
                },
            )

        self.assertEqual(answer_res.status_code, 200, answer_res.text)
        self.assertEqual(answer_res.headers["x-stream-id"], "run-hitl-1")
        answer_frames = _parse_sse(answer_res.text)

        tool_outputs = [
            f
            for f in answer_frames
            if isinstance(f, dict) and f.get("type") == "tool-output-available"
        ]
        self.assertEqual(len(tool_outputs), 1)
        self.assertEqual(tool_outputs[0]["toolCallId"], "tc-q1")
        self.assertIn("PostgreSQL", tool_outputs[0]["output"])
        self.assertIn("Auth, Metrics", tool_outputs[0]["output"])

        resumed_text = "".join(
            f["delta"]
            for f in answer_frames
            if isinstance(f, dict) and f.get("type") == "text-delta"
        )
        self.assertEqual(resumed_text, "Set up PostgreSQL with Auth and Metrics.")

        # Model received the formatted answer as the tool result for tc-q1.
        self.assertEqual(len(seen_returns), 2)
        self.assertEqual(seen_returns[0], [])
        self.assertEqual(len(seen_returns[1]), 1)
        call_id, content = seen_returns[1][0]
        self.assertEqual(call_id, "tc-q1")
        assert isinstance(content, str)
        self.assertIn("Which database should we use?: PostgreSQL", content)
        self.assertIn("Which add-ons do you want?: Auth, Metrics", content)

        # Run is completed, request is answered, pending lists are empty.
        run, reqs = await self._db_state("run-hitl-1")
        assert run is not None
        self.assertEqual((run.status, run.stop_reason), (RUN_COMPLETED, STOP_END_TURN))
        self.assertEqual(reqs[0].status, REQUEST_STATUS_ANSWERED)
        self.assertEqual(
            reqs[0].answer,
            {"answers": [["PostgreSQL"], ["Auth", "Metrics"]], "via": "answer"},
        )
        self.assertEqual(
            (await self.client.get("/api/v1/chats/c1")).json()["pendingRequests"], []
        )
        self.assertIsNone(
            (await self.client.get("/api/v1/chats")).json()["today"][0]["waitingRunId"]
        )

    async def test_restart_while_waiting_keeps_request_and_answer_resumes(self) -> None:
        first_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Pick a region",
                                        "options": [
                                            {"label": "eu-central"},
                                            {"label": "us-east"},
                                        ],
                                    }
                                ]
                            },
                            tool_call_id="tc-restart-q",
                        )
                    ]
                )
            ]
        )
        first_agent = _hitl_agent(first_model)

        with (
            first_agent.override(model=first_model),
            patch("src.workflow.chat.chat_agent", return_value=first_agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-restart-q", "Deploy service"),
            )
        self.assertEqual(res.status_code, 200)
        q_event = next(
            f["data"]
            for f in _parse_sse(res.text)
            if isinstance(f, dict) and f.get("type") == "data-question"
        )
        request_id = q_event["requestId"]

        # Simulate server restart: shut down old engine, start fresh engine + recover().
        await self.run_engine.shutdown()
        restarted_engine = RunEngine()
        self._engines.append(restarted_engine)
        self.assertEqual(await restarted_engine.recover(), [])

        run, reqs = await self._db_state("run-restart-q")
        assert run is not None
        self.assertEqual(run.status, RUN_WAITING_INPUT)
        self.assertEqual(reqs[0].status, REQUEST_STATUS_PENDING)

        restarted_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._build_app(restarted_engine)),
            base_url="http://test",
        )
        self.addAsyncCleanup(restarted_client.aclose)

        seen_returns: list[list[tuple[str, object]]] = []
        second_model = _ScriptedModel(
            [_ScriptedTurn(text="Deployed to eu-central.")],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        second_agent = _hitl_agent(second_model)

        with (
            second_agent.override(model=second_model),
            patch("src.workflow.chat.chat_agent", return_value=second_agent),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            ans_res = await restarted_client.post(
                "/api/v1/runs/run-restart-q/answers",
                json={"requestId": request_id, "answer": "eu-central"},
            )

        self.assertEqual(ans_res.status_code, 200, ans_res.text)
        self.assertIn("Deployed to eu-central.", ans_res.text)
        self.assertEqual(len(seen_returns), 1)
        self.assertIn("eu-central", str(seen_returns[0][0][1]))

        run, reqs = await self._db_state("run-restart-q")
        assert run is not None
        self.assertEqual(run.status, RUN_COMPLETED)
        self.assertEqual(reqs[0].status, REQUEST_STATUS_ANSWERED)

    async def test_cancel_by_normal_message_answers_question_tool_and_continues(
        self,
    ) -> None:
        seen_returns: list[list[tuple[str, object]]] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Which language?",
                                        "options": [
                                            {"label": "Python"},
                                            {"label": "Go"},
                                        ],
                                    }
                                ]
                            },
                            tool_call_id="tc-cancel-q",
                        )
                    ]
                ),
                _ScriptedTurn(text="Understood, switching to Rust instead."),
            ],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        agent = _hitl_agent(model)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            ask_res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-cancel-msg", "Write a CLI"),
            )
            self.assertEqual(ask_res.status_code, 200)

            reply_res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("msg-instead", "Actually use Rust"),
            )

        self.assertEqual(reply_res.status_code, 200, reply_res.text)
        self.assertEqual(reply_res.headers["x-stream-id"], "run-cancel-msg")
        self.assertEqual(
            seen_returns[1],
            [("tc-cancel-q", "The user replied instead: Actually use Rust")],
        )

        run, reqs = await self._db_state("run-cancel-msg")
        assert run is not None
        self.assertEqual(run.status, RUN_COMPLETED)
        self.assertEqual(reqs[0].status, REQUEST_STATUS_ANSWERED)
        self.assertEqual(
            reqs[0].answer,
            {"messageId": "msg-instead", "text": "Actually use Rust", "via": "message"},
        )

    async def test_sibling_tool_with_question_does_not_rerun_on_answer(self) -> None:
        calc_calls: list[str] = []

        def tracked_calc(expression: str):
            calc_calls.append(expression)
            return calculate(expression)

        seen_returns: list[list[tuple[str, object]]] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="tracked_calc",
                            args={"expression": "6 * 7"},
                            tool_call_id="tc-calc",
                        ),
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {"question": "Round to integer?"}
                                ]
                            },
                            tool_call_id="tc-q-sib",
                        ),
                    ]
                ),
                _ScriptedTurn(text="The rounded answer is 42."),
            ],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        agent = _hitl_agent(model, extra_tools=[tracked_calc])

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            first = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-sibling", "Compute 6*7"),
            )
            q_event = next(
                f["data"]
                for f in _parse_sse(first.text)
                if isinstance(f, dict) and f.get("type") == "data-question"
            )
            second = await self.client.post(
                "/api/v1/runs/run-sibling/answers",
                json={"requestId": q_event["requestId"], "answer": "Yes"},
            )

        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(calc_calls, ["6 * 7"])
        return_ids = [call_id for call_id, _ in seen_returns[1]]
        self.assertEqual(set(return_ids), {"tc-calc", "tc-q-sib"})

    async def test_two_pending_questions_wait_until_both_are_answered(self) -> None:
        seen_returns: list[list[tuple[str, object]]] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={"questions": [{"question": "First?"}]},
                            tool_call_id="tc-q-a",
                        ),
                        ToolCallPart(
                            tool_name="question",
                            args={"questions": [{"question": "Second?"}]},
                            tool_call_id="tc-q-b",
                        ),
                    ]
                ),
                _ScriptedTurn(text="Both answers received."),
            ],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        agent = _hitl_agent(model)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            start_res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-two-q", "Ask twice"),
            )
            q_events = [
                f["data"]
                for f in _parse_sse(start_res.text)
                if isinstance(f, dict) and f.get("type") == "data-question"
            ]
            self.assertEqual(len(q_events), 2)

            # Answering the first leaves the run waiting for the second.
            first_ans = await self.client.post(
                "/api/v1/runs/run-two-q/answers",
                json={"requestId": q_events[0]["requestId"], "answer": "One"},
            )
            self.assertEqual(first_ans.status_code, 200)
            self.assertEqual(first_ans.headers["x-active-run-id"], "run-two-q")
            self.assertEqual(_parse_sse(first_ans.text), ["[DONE]"])

            run_mid, _ = await self._db_state("run-two-q")
            assert run_mid is not None
            self.assertEqual(run_mid.status, RUN_WAITING_INPUT)

            # Answering the second resumes with both results.
            second_ans = await self.client.post(
                "/api/v1/runs/run-two-q/answers",
                json={"requestId": q_events[1]["requestId"], "answer": "Two"},
            )
            self.assertEqual(second_ans.status_code, 200, second_ans.text)
            self.assertIn("Both answers received.", second_ans.text)

        self.assertEqual({cid for cid, _ in seen_returns[1]}, {"tc-q-a", "tc-q-b"})
        run_end, reqs = await self._db_state("run-two-q")
        assert run_end is not None
        self.assertEqual(run_end.status, RUN_COMPLETED)
        self.assertTrue(all(r.status == REQUEST_STATUS_ANSWERED for r in reqs))

    async def test_incognito_question_skips_push_notification(self) -> None:
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={"questions": [{"question": "Private choice?"}]},
                            tool_call_id="tc-incog",
                        )
                    ]
                ),
                _ScriptedTurn(text="Private done."),
            ]
        )
        agent = _hitl_agent(model)
        push_input = AsyncMock(return_value=1)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", push_input),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            res = await self.client.post(
                "/api/v1/chats/c-incog/messages",
                json=_msg_body("run-incog", "Secret task", is_incognito=True),
            )
            await self._wait_settled()
        self.assertEqual(res.status_code, 200)
        push_input.assert_not_awaited()

    async def test_answers_endpoint_errors_and_openapi(self) -> None:
        # Unknown run -> 404.
        missing_run = await self.client.post(
            "/api/v1/runs/missing-run/answers",
            json={"requestId": "req-1", "answer": "Yes"},
        )
        self.assertEqual(missing_run.status_code, 404)
        self.assertEqual(missing_run.json()["error"]["code"], "not_found")

        # Non-waiting run -> 409 conflict.
        await ChatRunRepository.start(
            RunStart(id="run-not-waiting", chat_id="c1", user_id="u1")
        )
        await ChatRunRepository.mark_failed("run-not-waiting", "failed")
        not_waiting = await self.client.post(
            "/api/v1/runs/run-not-waiting/answers",
            json={"requestId": "req-1", "answer": "Yes"},
        )
        self.assertEqual(not_waiting.status_code, 409)
        self.assertEqual(not_waiting.json()["error"]["code"], "conflict")

        # Create a real waiting run with one question request.
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={"questions": [{"question": "Pick one"}]},
                            tool_call_id="tc-err",
                        )
                    ]
                ),
                _ScriptedTurn(text="Done."),
            ]
        )
        agent = _hitl_agent(model)
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            start_res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-err-cases", "Start"),
            )
            request_id = next(
                f["data"]["requestId"]
                for f in _parse_sse(start_res.text)
                if isinstance(f, dict) and f.get("type") == "data-question"
            )

            # Unknown request id -> 404.
            missing_req = await self.client.post(
                "/api/v1/runs/run-err-cases/answers",
                json={"requestId": "nope", "answer": "Yes"},
            )
            self.assertEqual(missing_req.status_code, 404)

            # Empty answer -> 400 validation_error.
            bad_ans = await self.client.post(
                "/api/v1/runs/run-err-cases/answers",
                json={"requestId": request_id, "answer": "   "},
            )
            self.assertEqual(bad_ans.status_code, 400)
            self.assertEqual(bad_ans.json()["error"]["code"], "validation_error")

            # Foreign user -> 404.
            self.app.dependency_overrides[require_user] = lambda: CurrentUser("u-other")
            try:
                foreign = await self.client.post(
                    "/api/v1/runs/run-err-cases/answers",
                    json={"requestId": request_id, "answer": "Yes"},
                )
            finally:
                self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
            self.assertEqual(foreign.status_code, 404)

            # Valid answer succeeds, then repeating it returns 409 conflict.
            ok_res = await self.client.post(
                "/api/v1/runs/run-err-cases/answers",
                json={"requestId": request_id, "answer": "Option A"},
            )
            self.assertEqual(ok_res.status_code, 200)

            repeat = await self.client.post(
                "/api/v1/runs/run-err-cases/answers",
                json={"requestId": request_id, "answer": "Option B"},
            )
            self.assertEqual(repeat.status_code, 409)
            self.assertEqual(repeat.json()["error"]["code"], "conflict")

        # OpenAPI documents answerRunRequest.
        doc = (await self.client.get("/api/v1/openapi.json")).json()
        self.assertEqual(
            doc["paths"]["/api/v1/runs/{run_id}/answers"]["post"]["operationId"],
            "answerRunRequest",
        )

    async def test_unregister_preserves_newer_active_run_with_same_id(self) -> None:
        engine = RunEngine()
        first = ActiveRun(id="r-dup", chat_id="c1", user_id="u1")
        second = ActiveRun(id="r-dup", chat_id="c1", user_id="u1")
        engine._register(first)
        engine._register(second)
        engine._unregister(first)
        self.assertIs(engine.get("r-dup"), second)
        self.assertIs(engine.active_for_chat("c1"), second)

    async def test_announce_skips_stale_waiting_input_when_run_already_completed(
        self,
    ) -> None:
        await ChatRunRepository.start(
            RunStart(id="r-raced", chat_id="c1", user_id="u1")
        )
        await ChatRunRepository.mark_interrupted("r-raced", "moved on")

        published: list[tuple] = []
        push_input = AsyncMock(return_value=1)
        run = ActiveRun(id="r-raced", chat_id="c1", user_id="u1")
        job = RunJob(id="r-raced", chat_id="c1", user_id="u1", messages=[])
        outcome = RunOutcome("completed", incognito=False)

        with (
            patch(
                "src.runs.engine.publish_run_status",
                side_effect=lambda *args: published.append(args),
            ),
            patch("src.runs.engine.push_input_needed", push_input),
        ):
            await self.run_engine._announce(
                run, job, outcome, status=RUN_WAITING_INPUT, watched=False
            )

        self.assertEqual(published, [])
        push_input.assert_not_awaited()

    async def test_ui_prompt_pauses_resumes_and_surfaces_answered_requests_on_chat_detail(
        self,
    ) -> None:
        seen_returns: list[list[tuple[str, object]]] = []
        dsl = (
            "root = Stack([env, actions])\n"
            'env = Choice("env", "Environment", ["Staging", "Production"], multiple=false, default="Staging")\n'
            "actions = Row([deployBtn])\n"
            'deployBtn = Button("Deploy", value="deploy_now", tone="primary")'
        )
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ui_prompt",
                            args={
                                "prompt": "Choose release target",
                                "ui": dsl,
                            },
                            tool_call_id="tc-ui-1",
                        )
                    ]
                ),
                _ScriptedTurn(text="Deploying to Production now."),
            ],
            on_request=lambda msgs: seen_returns.append(_tool_returns(msgs)),
        )
        agent = _hitl_agent(model, extra_tools=[ui_prompt])
        push_input = AsyncMock(return_value=1)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", push_input),
            patch("src.runs.engine.push_reply_ready", AsyncMock(return_value=1)),
        ):
            first_res = await self.client.post(
                "/api/v1/chats/c-ui/messages",
                headers={"X-Korgi-Capabilities": "openui-v1"},
                json=_msg_body("run-ui-1", "Prepare release"),
            )
            await self._wait_settled()

        self.assertEqual(first_res.status_code, 200, first_res.text)
        first_frames = _parse_sse(first_res.text)
        q_events = [
            f["data"]
            for f in first_frames
            if isinstance(f, dict) and f.get("type") == "data-question"
        ]
        self.assertEqual(len(q_events), 1)
        request_id = q_events[0]["requestId"]
        self.assertEqual(q_events[0]["toolName"], "ui_prompt")
        self.assertEqual(q_events[0]["prompt"], "Choose release target")
        self.assertEqual(q_events[0]["ui"], dsl)

        push_input.assert_awaited_once_with(
            user_id="u1",
            chat_id="c-ui",
            run_id="run-ui-1",
            request_id=request_id,
            body="Choose release target",
        )

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.engine.push_input_needed", push_input),
            patch("src.runs.engine.push_reply_ready", AsyncMock(return_value=1)),
        ):
            answer_res = await self.client.post(
                "/api/v1/runs/run-ui-1/answers",
                headers={"X-Korgi-Capabilities": "openui-v1"},
                json={
                    "requestId": request_id,
                    "answer": {
                        "button": "Deploy",
                        "value": "deploy_now",
                        "values": {"env": "Production"},
                        "note": "Zero downtime",
                    },
                },
            )
            await self._wait_settled()

        self.assertEqual(answer_res.status_code, 200, answer_res.text)
        self.assertTrue(
            any(
                "Environment (env): Production" in str(ret)
                for turns in seen_returns
                for _, ret in turns
            )
        )

        detail = (await self.client.get("/api/v1/chats/c-ui")).json()
        self.assertEqual(detail["pendingRequests"], [])
        self.assertEqual(len(detail["answeredRequests"]), 1)
        answered = detail["answeredRequests"][0]
        self.assertEqual(answered["id"], request_id)
        self.assertEqual(answered["status"], REQUEST_STATUS_ANSWERED)
        self.assertEqual(answered["toolName"], "ui_prompt")
        self.assertEqual(answered["answer"]["button"], "Deploy")
        self.assertEqual(answered["answer"]["values"], {"env": "Production"})
        self.assertIsNotNone(answered["answeredAt"])


if __name__ == "__main__":
    unittest.main()
