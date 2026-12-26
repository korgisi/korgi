"""End-to-end Postgres tests for per-chat todo settlement across terminal user
turns, scheduled routines, consumer cancellation fallbacks, and `waiting_input`
routine timeouts.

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
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS
from test_step_loop import _ScriptedModel, _ScriptedTurn

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import Chat, ChatRun
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_ABORTED, RUN_WAITING_INPUT, TRIGGER_SCHEDULED
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.todo import TodoItemRecord, TodoRepository
from src.runs.engine import RunEngine
from src.tools.calculator import calculate
from src.tools.question import question
from src.tools.todo import todo_read, todo_write
from src.workflow.runner import workflow_sse_source


def _parse_sse(text: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


def _msg_body(message_id: str, text: str) -> dict:
    return {
        "message": {
            "id": message_id,
            "parts": [{"type": "text", "text": text}],
        }
    }


def _todo_agent(model: _ScriptedModel) -> Agent[RunDeps, str | DeferredToolRequests]:
    return Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        tools=[calculate, question, todo_write, todo_read],
    )


class TestTodoSettlementEndToEndDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        async with self.Session() as session, session.begin():
            session.add(Chat(id="c2", user_id="u1", title="Chat 2"))
        self.settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        self.run_engine = RunEngine()
        self.app = create_app(
            self.settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def asyncTearDown(self) -> None:
        await self.run_engine.shutdown()
        await super().asyncTearDown()

    async def _wait_settled(self) -> None:
        while self.run_engine._settling or self.run_engine._by_id:
            pending = [
                task
                for task in (
                    *self.run_engine._settling,
                    *(run.task for run in self.run_engine._by_id.values() if run.task),
                )
                if not task.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    async def test_failed_user_turn_demotes_in_progress_todos(self) -> None:
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Fetch roles",
                                        "status": "in_progress",
                                        "priority": "high",
                                    },
                                    {
                                        "content": "Send digest",
                                        "status": "pending",
                                        "priority": "high",
                                    },
                                ]
                            },
                            tool_call_id="tc-fail-todo-1",
                        )
                    ]
                ),
                _ScriptedTurn(fault="upstream model error"),
            ]
        )
        agent = _todo_agent(model)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.workflow.runner.stream_error_explanation", AsyncMock()),
        ):
            resp = await self.client.post(
                "/api/v1/chats/chat-todo-fail/messages",
                json=_msg_body("run-fail-1", "Run multi-step search."),
            )
            self.assertEqual(resp.status_code, 200)
            frames = _parse_sse(resp.text)

        await self._wait_settled()

        todo_frames = [
            frame
            for frame in frames
            if isinstance(frame, dict) and frame.get("type") == "data-todo"
        ]
        self.assertEqual(len(todo_frames), 2)
        self.assertEqual(
            [t["status"] for t in todo_frames[-1]["data"]["todos"]],
            ["pending", "pending"],
        )

        reopen = await self.client.get("/api/v1/chats/chat-todo-fail")
        self.assertEqual(reopen.status_code, 200)
        self.assertEqual(
            [t["status"] for t in reopen.json()["todos"]],
            ["pending", "pending"],
        )

    async def test_scheduled_routine_clears_todos_on_failure_and_completion(
        self,
    ) -> None:
        failing_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Find UK-remote roles",
                                        "status": "in_progress",
                                        "priority": "high",
                                    },
                                    {
                                        "content": "Send digest",
                                        "status": "pending",
                                        "priority": "high",
                                    },
                                ]
                            },
                            tool_call_id="tc-routine-fail-1",
                        )
                    ]
                ),
                _ScriptedTurn(fault="routine provider crash"),
            ]
        )
        failing_agent = _todo_agent(failing_model)

        with (
            failing_agent.override(model=failing_model),
            patch("src.workflow.chat.chat_agent", return_value=failing_agent),
            patch("src.workflow.runner.stream_error_explanation", AsyncMock()),
        ):
            frames = [
                json.loads(chunk) if chunk != "[DONE]" else chunk
                async for chunk in workflow_sse_source(
                    thread_id="c1",
                    user_id="u1",
                    prompt="Daily job digest",
                    stream_id="routine-fail-1",
                    user_message_parts=None,
                    trigger=TRIGGER_SCHEDULED,
                )
            ]

        todo_frames = [
            f for f in frames if isinstance(f, dict) and f.get("type") == "data-todo"
        ]
        self.assertEqual(len(todo_frames), 2)
        self.assertEqual(todo_frames[-1]["data"]["todos"], [])
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])

        reopen_after_fail = await self.client.get("/api/v1/chats/c1")
        self.assertEqual(reopen_after_fail.status_code, 200)
        self.assertEqual(reopen_after_fail.json()["todos"], [])

        completing_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Check feeds",
                                        "status": "completed",
                                        "priority": "medium",
                                    }
                                ]
                            },
                            tool_call_id="tc-routine-ok-1",
                        )
                    ]
                ),
                _ScriptedTurn(text="Digest complete."),
            ]
        )
        completing_agent = _todo_agent(completing_model)

        with (
            completing_agent.override(model=completing_model),
            patch("src.workflow.chat.chat_agent", return_value=completing_agent),
        ):
            ok_frames = [
                json.loads(chunk) if chunk != "[DONE]" else chunk
                async for chunk in workflow_sse_source(
                    thread_id="c1",
                    user_id="u1",
                    prompt="Daily job digest",
                    stream_id="routine-ok-1",
                    user_message_parts=None,
                    trigger=TRIGGER_SCHEDULED,
                )
            ]

        ok_todo_frames = [
            f for f in ok_frames if isinstance(f, dict) and f.get("type") == "data-todo"
        ]
        self.assertEqual(len(ok_todo_frames), 2)
        self.assertEqual(ok_todo_frames[-1]["data"]["todos"], [])
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])

    async def test_abort_waiting_run_settles_scheduled_and_user_todos(self) -> None:
        # 1. Scheduled routine enters waiting_input with todos; timeout abort clears them.
        routine_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Ask region preference",
                                        "status": "in_progress",
                                        "priority": "high",
                                    }
                                ]
                            },
                            tool_call_id="tc-wait-todo-1",
                        ),
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Which region?",
                                        "options": [{"label": "UK"}, {"label": "EU"}],
                                    }
                                ]
                            },
                            tool_call_id="tc-wait-q-1",
                        ),
                    ]
                )
            ]
        )
        routine_agent = _todo_agent(routine_model)

        with (
            routine_agent.override(model=routine_model),
            patch("src.workflow.chat.chat_agent", return_value=routine_agent),
        ):
            _ = [
                chunk
                async for chunk in workflow_sse_source(
                    thread_id="c1",
                    user_id="u1",
                    prompt="Daily job digest",
                    stream_id="routine-waiting-1",
                    user_message_parts=None,
                    trigger=TRIGGER_SCHEDULED,
                )
            ]

        self.assertEqual(
            await ChatRunRepository.get_status("routine-waiting-1"),
            RUN_WAITING_INPUT,
        )
        self.assertEqual(len(await TodoRepository.list_for_chat("c1")), 1)

        self.assertTrue(await ChatRunRepository.abort_waiting_run("routine-waiting-1"))
        self.assertEqual(
            await ChatRunRepository.get_status("routine-waiting-1"),
            RUN_ABORTED,
        )
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])

        # 2. User run enters waiting_input with an in_progress todo; abort demotes it.
        user_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Clarify scope",
                                        "status": "in_progress",
                                        "priority": "high",
                                    }
                                ]
                            },
                            tool_call_id="tc-user-wait-todo",
                        ),
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Proceed?",
                                        "options": [{"label": "Yes"}, {"label": "No"}],
                                    }
                                ]
                            },
                            tool_call_id="tc-user-wait-q",
                        ),
                    ]
                )
            ]
        )
        user_agent = _todo_agent(user_model)

        with (
            user_agent.override(model=user_model),
            patch("src.workflow.chat.chat_agent", return_value=user_agent),
        ):
            _ = [
                chunk
                async for chunk in workflow_sse_source(
                    thread_id="c2",
                    user_id="u1",
                    prompt="Help me scope work",
                    stream_id="user-waiting-1",
                    user_message_parts=None,
                )
            ]

        self.assertTrue(await ChatRunRepository.abort_waiting_run("user-waiting-1"))
        c2_todos = await TodoRepository.list_for_chat("c2")
        self.assertEqual(len(c2_todos), 1)
        self.assertEqual(c2_todos[0].status, "pending")

        # If a newer run already replaced the chat's todos, aborting an older
        # waiting run leaves the newer todos untouched.
        async with self.Session() as session, session.begin():
            session.add(
                ChatRun(
                    id="newer-run",
                    chat_id="c2",
                    user_id="u1",
                    status="completed",
                )
            )
        await TodoRepository.replace_for_chat(
            "c2",
            [TodoItemRecord(content="Newer active item", status="in_progress")],
            run_id="newer-run",
        )
        self.assertFalse(await ChatRunRepository.abort_waiting_run("user-waiting-1"))
        c2_after = await TodoRepository.list_for_chat("c2")
        self.assertEqual(len(c2_after), 1)
        self.assertEqual(c2_after[0].status, "in_progress")


if __name__ == "__main__":
    unittest.main()
