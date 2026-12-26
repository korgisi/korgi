"""End-to-end tests for per-chat `todo_write` / `todo_read`: repository
persistence, `data-todo` SSE streaming, reopening a chat via `GET /api/v1/chats/{id}`,
cross-turn reading, and OpenAPI schema — against Alembic-migrated Postgres + real
FastAPI app, RunEngine and step loop.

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
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS
from test_step_loop import _ScriptedModel, _ScriptedTurn

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import Chat, Todo
from src.deps import RunDeps
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import TRIGGER_SCHEDULED
from src.domain.todo import TodoItemRecord, TodoRepository
from src.runs.engine import RunEngine
from src.tools.calculator import calculate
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
        tools=[calculate, todo_write, todo_read],
    )


class TestTodoRepositoryDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    Chat(id="c2", user_id="u1", title="Chat 2"),
                    Chat(id="c-other", user_id="user-2", title="Other user chat"),
                ]
            )

    async def test_replace_and_list_preserves_ids_order_and_isolates_chats(self) -> None:
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])

        initial = await TodoRepository.replace_for_chat(
            "c1",
            [
                TodoItemRecord(content="Step A", status="in_progress", priority="high", id="1"),
                TodoItemRecord(content="Step B", status="pending", priority="medium", id="2"),
            ],
        )
        self.assertEqual([row.position for row in initial], [0, 1])
        self.assertEqual([row.content for row in initial], ["Step A", "Step B"])
        first_ids = [row.id for row in initial]
        first_created = [row.created_at for row in initial]

        # Another chat passing identical LLM-invented ids ("1", "2") never collides.
        other_chat_rows = await TodoRepository.replace_for_chat(
            "c2",
            [
                TodoItemRecord(content="Other A", status="pending", priority="low", id="1"),
                TodoItemRecord(content="Other B", status="pending", priority="medium", id="2"),
            ],
        )
        self.assertEqual(len(other_chat_rows), 2)
        self.assertTrue(set(first_ids).isdisjoint({row.id for row in other_chat_rows}))

        # Updating by explicit id and by content match preserves ids and created_at.
        updated = await TodoRepository.replace_for_chat(
            "c1",
            [
                TodoItemRecord(
                    content="Step A (refined)",
                    status="completed",
                    priority="high",
                    id=first_ids[0],
                ),
                TodoItemRecord(content="Step B", status="in_progress", priority="medium"),
                TodoItemRecord(content="Step C", status="pending", priority="low"),
            ],
        )
        self.assertEqual(updated[0].id, first_ids[0])
        self.assertEqual(updated[0].created_at, first_created[0])
        self.assertEqual(updated[0].content, "Step A (refined)")
        self.assertEqual(updated[0].status, "completed")
        self.assertEqual(updated[1].id, first_ids[1])
        self.assertEqual(updated[1].created_at, first_created[1])
        self.assertEqual(updated[1].status, "in_progress")
        self.assertEqual([row.position for row in updated], [0, 1, 2])

        # Ownership scoping on list_for_user_chat.
        owned = await TodoRepository.list_for_user_chat("c1", "u1")
        self.assertEqual([row.id for row in owned], [row.id for row in updated])
        self.assertEqual(await TodoRepository.list_for_user_chat("c1", "user-2"), [])

        # Clearing with an empty list deletes all rows for that chat only.
        self.assertEqual(await TodoRepository.replace_for_chat("c1", []), [])
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])
        self.assertEqual(len(await TodoRepository.list_for_chat("c2")), 2)

    async def test_replace_for_missing_chat_raises_lookup_error(self) -> None:
        with self.assertRaises(LookupError):
            await TodoRepository.replace_for_chat(
                "missing-chat", [TodoItemRecord(content="Nope")]
            )

    async def test_deleting_chat_cascades_todos(self) -> None:
        await TodoRepository.replace_for_chat(
            "c1", [TodoItemRecord(content="Temporary step")]
        )
        deleted = await ChatRepository.delete_owned("c1", "u1")
        self.assertTrue(deleted)

        async with self.Session() as session:
            remaining = list(
                await session.scalars(select(Todo).where(Todo.chat_id == "c1"))
            )
        self.assertEqual(remaining, [])

    async def test_clear_and_reset_in_progress_for_chat(self) -> None:
        await TodoRepository.replace_for_chat(
            "c1",
            [
                TodoItemRecord(content="Active step", status="in_progress", priority="high"),
                TodoItemRecord(content="Pending step", status="pending", priority="medium"),
                TodoItemRecord(content="Done step", status="completed", priority="low"),
            ],
        )

        updated = await TodoRepository.reset_in_progress_for_chat("c1")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(
            [row.status for row in updated],
            ["pending", "pending", "completed"],
        )

        # Second call is a no-op when no items are in_progress.
        self.assertIsNone(await TodoRepository.reset_in_progress_for_chat("c1"))

        # Clearing removes all rows for the chat and returns False when already empty.
        self.assertTrue(await TodoRepository.clear_for_chat("c1"))
        self.assertEqual(await TodoRepository.list_for_chat("c1"), [])
        self.assertFalse(await TodoRepository.clear_for_chat("c1"))

    async def test_run_id_scoping_prevents_older_run_from_mutating_newer_todos(
        self,
    ) -> None:
        await TodoRepository.replace_for_chat(
            "c1",
            [TodoItemRecord(content="Newer active task", status="in_progress")],
            run_id=None,
        )
        # Clearing or resetting with a different run_id leaves newer rows untouched.
        self.assertFalse(await TodoRepository.clear_for_chat("c1", run_id="other-run"))
        self.assertIsNone(
            await TodoRepository.reset_in_progress_for_chat("c1", run_id="other-run")
        )
        remaining = await TodoRepository.list_for_chat("c1")
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].status, "in_progress")


class TestTodoEndToEndDb(SharedDbTestCase):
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
                    *(
                        run.task
                        for run in self.run_engine._by_id.values()
                        if run.task
                    ),
                )
                if not task.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    async def test_multi_step_request_streams_live_data_todo_and_persists_for_reopen(
        self,
    ) -> None:
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Calculate 14 * 9",
                                        "status": "in_progress",
                                        "priority": "high",
                                    },
                                    {
                                        "content": "Add 74 to product",
                                        "status": "pending",
                                        "priority": "medium",
                                    },
                                ]
                            },
                            tool_call_id="tc-todo-1",
                        ),
                        ToolCallPart(
                            tool_name="calculate",
                            args={"expression": "14 * 9"},
                            tool_call_id="tc-calc-1",
                        ),
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Calculate 14 * 9",
                                        "status": "completed",
                                        "priority": "high",
                                    },
                                    {
                                        "content": "Add 74 to product",
                                        "status": "in_progress",
                                        "priority": "medium",
                                    },
                                ]
                            },
                            tool_call_id="tc-todo-2",
                        ),
                        ToolCallPart(
                            tool_name="calculate",
                            args={"expression": "126 + 74"},
                            tool_call_id="tc-calc-2",
                        ),
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "content": "Calculate 14 * 9",
                                        "status": "completed",
                                        "priority": "high",
                                    },
                                    {
                                        "content": "Add 74 to product",
                                        "status": "completed",
                                        "priority": "medium",
                                    },
                                ]
                            },
                            tool_call_id="tc-todo-3",
                        )
                    ]
                ),
                _ScriptedTurn(text="All steps completed: 14 * 9 = 126, plus 74 = 200."),
            ]
        )
        agent = _todo_agent(model)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            resp = await self.client.post(
                "/api/v1/chats/chat-todo-1/messages",
                json=_msg_body("run-1", "Compute 14 * 9 then add 74."),
            )
            self.assertEqual(resp.status_code, 200)
            frames = _parse_sse(resp.text)

        await self._wait_settled()

        # Verify live data-todo frames streamed in order and ended all completed.
        todo_frames = [
            frame
            for frame in frames
            if isinstance(frame, dict) and frame.get("type") == "data-todo"
        ]
        self.assertEqual(len(todo_frames), 3)
        self.assertEqual(
            [[t["status"] for t in frame["data"]["todos"]] for frame in todo_frames],
            [
                ["in_progress", "pending"],
                ["completed", "in_progress"],
                ["completed", "completed"],
            ],
        )
        # Item ids stayed stable across all three live updates.
        first_ids = [t["id"] for t in todo_frames[0]["data"]["todos"]]
        self.assertEqual([t["id"] for t in todo_frames[1]["data"]["todos"]], first_ids)
        self.assertEqual([t["id"] for t in todo_frames[2]["data"]["todos"]], first_ids)
        self.assertEqual(todo_frames[-1]["id"], "todo:chat-todo-1")
        self.assertEqual(todo_frames[-1]["data"]["chatId"], "chat-todo-1")
        self.assertEqual(todo_frames[-1]["data"]["runId"], "run-1")

        # Reopening the chat via GET /api/v1/chats/{id} returns the latest stored list.
        reopen = await self.client.get("/api/v1/chats/chat-todo-1")
        self.assertEqual(reopen.status_code, 200)
        chat_detail = reopen.json()
        self.assertEqual(len(chat_detail["todos"]), 2)
        self.assertEqual(
            [
                (t["id"], t["content"], t["status"], t["priority"], t["position"])
                for t in chat_detail["todos"]
            ],
            [
                (first_ids[0], "Calculate 14 * 9", "completed", "high", 0),
                (first_ids[1], "Add 74 to product", "completed", "medium", 1),
            ],
        )
        self.assertIn("createdAt", chat_detail["todos"][0])
        self.assertIn("updatedAt", chat_detail["todos"][0])

        # Second turn reads the stored list via todo_read and adds a follow-up item.
        second_model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_read",
                            args={},
                            tool_call_id="tc-read-1",
                        )
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "todos": [
                                    {
                                        "id": first_ids[0],
                                        "content": "Calculate 14 * 9",
                                        "status": "completed",
                                        "priority": "high",
                                    },
                                    {
                                        "id": first_ids[1],
                                        "content": "Add 74 to product",
                                        "status": "completed",
                                        "priority": "medium",
                                    },
                                    {
                                        "content": "Verify final total",
                                        "status": "completed",
                                        "priority": "low",
                                    },
                                ]
                            },
                            tool_call_id="tc-todo-4",
                        )
                    ]
                ),
                _ScriptedTurn(text="Verified."),
            ]
        )
        second_agent = _todo_agent(second_model)

        with (
            second_agent.override(model=second_model),
            patch("src.workflow.chat.chat_agent", return_value=second_agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            resp2 = await self.client.post(
                "/api/v1/chats/chat-todo-1/messages",
                json=_msg_body("run-2", "Verify the result and update the checklist."),
            )
            self.assertEqual(resp2.status_code, 200)

        await self._wait_settled()

        reopen2 = await self.client.get("/api/v1/chats/chat-todo-1")
        self.assertEqual(reopen2.status_code, 200)
        todos_after = reopen2.json()["todos"]
        self.assertEqual(len(todos_after), 3)
        self.assertEqual(
            [t["content"] for t in todos_after],
            ["Calculate 14 * 9", "Add 74 to product", "Verify final total"],
        )
        self.assertTrue(all(t["status"] == "completed" for t in todos_after))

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
        # 1. Failed routine run writes in-progress todos then errors mid-run.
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

        # 2. Completed routine run also clears its todos so they never leak to the next turn.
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

    async def test_openapi_documents_todos_on_chat_detail(self) -> None:
        resp = await self.client.get("/api/v1/openapi.json")
        self.assertEqual(resp.status_code, 200)
        schemas = resp.json()["components"]["schemas"]
        self.assertIn("TodoItem", schemas)
        self.assertIn("todos", schemas["ChatDetail"]["properties"])


if __name__ == "__main__":
    unittest.main()
