"""Unit tests for `todo_write`, `todo_read`, argument validation, and `data-todo`
SSE events."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from typing import Any, get_type_hints
from unittest.mock import AsyncMock, patch

from pydantic import TypeAdapter, ValidationError

from src.deps import RunDeps
from src.domain.todo import TodoItemRecord, TodoRepository, assign_todo_ids
from src.tools.todo import (
    MAX_TODO_ITEMS,
    TodoError,
    TodoItemInput,
    TodoListSuccess,
    todo_read,
    todo_write,
)
from src.workflow.events import emit_todo_list


def _ctx(
    *,
    thread_id: str = "chat-1",
    run_id: str | None = "run-1",
    incognito: bool = False,
    event_queue: asyncio.Queue[str | None] | None = None,
) -> Any:
    return SimpleNamespace(
        deps=RunDeps(
            thread_id=thread_id,
            resource_id="u1",
            incognito=incognito,
            run_id=run_id,
            event_queue=event_queue,
        )
    )


def _row(
    id_: str,
    content: str,
    status: str = "pending",
    priority: str = "medium",
    position: int = 0,
) -> Any:
    return SimpleNamespace(
        id=id_,
        chat_id="chat-1",
        content=content,
        status=status,
        priority=priority,
        position=position,
    )


class TestTodoInputValidation(unittest.TestCase):
    def test_defaults_and_whitespace_stripping(self) -> None:
        item = TodoItemInput.model_validate({"content": "  Write tests  "})
        self.assertEqual(item.content, "Write tests")
        self.assertEqual(item.status, "pending")
        self.assertEqual(item.priority, "medium")
        self.assertIsNone(item.id)

    def test_rejects_blank_content_and_invalid_enums(self) -> None:
        for bad in (
            {"content": "   "},
            {"content": "Do work", "status": "done"},
            {"content": "Do work", "priority": "urgent"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                TodoItemInput.model_validate(bad)

    def test_accepts_stringified_json_list_and_wrapped_object(self) -> None:
        adapter = TypeAdapter(get_type_hints(todo_write, include_extras=True)["todos"])
        from_string = adapter.validate_python(
            '[{"content": "Step A", "status": "in_progress", "priority": "high"}]'
        )
        self.assertEqual(len(from_string), 1)
        self.assertEqual(from_string[0].content, "Step A")
        self.assertEqual(from_string[0].status, "in_progress")
        self.assertEqual(from_string[0].priority, "high")

        from_wrapped = adapter.validate_python(
            {"todos": [{"content": "Step B", "status": "completed"}]}
        )
        self.assertEqual(len(from_wrapped), 1)
        self.assertEqual(from_wrapped[0].content, "Step B")
        self.assertEqual(from_wrapped[0].status, "completed")

    def test_enforces_max_items_limit(self) -> None:
        adapter = TypeAdapter(get_type_hints(todo_write, include_extras=True)["todos"])
        too_many = [{"content": f"Item {i}"} for i in range(MAX_TODO_ITEMS + 1)]
        with self.assertRaises(ValidationError):
            adapter.validate_python(too_many)


class TestTodoTools(unittest.IsolatedAsyncioTestCase):
    async def test_todo_write_persists_emits_data_todo_and_returns_counts(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        saved_rows = [
            _row("t1", "Step 1", "completed", "high", 0),
            _row("t2", "Step 2", "in_progress", "medium", 1),
            _row("t3", "Step 3", "cancelled", "low", 2),
        ]
        replace = AsyncMock(return_value=saved_rows)

        with patch.object(TodoRepository, "replace_for_chat", replace):
            result = await todo_write(
                _ctx(thread_id="c1", run_id="r1", event_queue=queue),
                todos=[
                    TodoItemInput(content="Step 1", status="completed", priority="high"),
                    TodoItemInput(
                        content="Step 2", status="in_progress", priority="medium"
                    ),
                    TodoItemInput(content="Step 3", status="cancelled", priority="low"),
                ],
            )

        self.assertIsInstance(result, TodoListSuccess)
        assert isinstance(result, TodoListSuccess)
        self.assertEqual(result.total, 3)
        self.assertEqual(result.remaining, 1)
        self.assertEqual([item.id for item in result.todos], ["t1", "t2", "t3"])

        replace.assert_awaited_once_with(
            "c1",
            [
                TodoItemRecord(content="Step 1", status="completed", priority="high"),
                TodoItemRecord(
                    content="Step 2", status="in_progress", priority="medium"
                ),
                TodoItemRecord(content="Step 3", status="cancelled", priority="low"),
            ],
        )

        event = json.loads(await queue.get())
        self.assertEqual(
            event,
            {
                "type": "data-todo",
                "id": "todo:c1",
                "data": {
                    "id": "todo:c1",
                    "chatId": "c1",
                    "runId": "r1",
                    "todos": [
                        {
                            "id": "t1",
                            "content": "Step 1",
                            "status": "completed",
                            "priority": "high",
                            "position": 0,
                        },
                        {
                            "id": "t2",
                            "content": "Step 2",
                            "status": "in_progress",
                            "priority": "medium",
                            "position": 1,
                        },
                        {
                            "id": "t3",
                            "content": "Step 3",
                            "status": "cancelled",
                            "priority": "low",
                            "position": 2,
                        },
                    ],
                },
            },
        )

    async def test_todo_write_succeeds_without_event_queue(self) -> None:
        with patch.object(
            TodoRepository, "replace_for_chat", AsyncMock(return_value=[])
        ):
            result = await todo_write(_ctx(event_queue=None), todos=[])

        self.assertIsInstance(result, TodoListSuccess)
        assert isinstance(result, TodoListSuccess)
        self.assertEqual(result.todos, [])
        self.assertEqual(result.remaining, 0)
        self.assertEqual(result.total, 0)

    async def test_todo_write_returns_structured_error_on_failure(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with patch.object(
            TodoRepository,
            "replace_for_chat",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            result = await todo_write(
                _ctx(event_queue=queue),
                todos=[TodoItemInput(content="Step 1")],
            )

        self.assertIsInstance(result, TodoError)
        assert isinstance(result, TodoError)
        self.assertEqual(result.error, "todo_save_failed")
        self.assertTrue(queue.empty())

    async def test_todo_write_and_read_reject_missing_chat_id(self) -> None:
        write_res = await todo_write(_ctx(thread_id="   "), todos=[])
        read_res = await todo_read(_ctx(thread_id=""))
        self.assertIsInstance(write_res, TodoError)
        self.assertIsInstance(read_res, TodoError)
        assert isinstance(write_res, TodoError)
        assert isinstance(read_res, TodoError)
        self.assertEqual(write_res.error, "missing_chat_id")
        self.assertEqual(read_res.error, "missing_chat_id")

    async def test_todo_write_and_read_refuse_incognito_runs(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        replace = AsyncMock()
        list_todos = AsyncMock()
        with (
            patch.object(TodoRepository, "replace_for_chat", replace),
            patch.object(TodoRepository, "list_for_chat", list_todos),
        ):
            write_res = await todo_write(
                _ctx(incognito=True, event_queue=queue),
                todos=[TodoItemInput(content="Secret step")],
            )
            read_res = await todo_read(_ctx(incognito=True))

        self.assertIsInstance(write_res, TodoError)
        self.assertIsInstance(read_res, TodoError)
        assert isinstance(write_res, TodoError)
        assert isinstance(read_res, TodoError)
        self.assertEqual(write_res.error, "incognito_not_supported")
        self.assertEqual(read_res.error, "incognito_not_supported")
        replace.assert_not_awaited()
        list_todos.assert_not_awaited()
        self.assertTrue(queue.empty())

    async def test_todo_read_returns_current_items_and_handles_errors(self) -> None:
        rows = [
            _row("t1", "Gather facts", "completed", "high", 0),
            _row("t2", "Draft reply", "pending", "medium", 1),
        ]
        with patch.object(TodoRepository, "list_for_chat", AsyncMock(return_value=rows)):
            result = await todo_read(_ctx(thread_id="c1"))

        self.assertIsInstance(result, TodoListSuccess)
        assert isinstance(result, TodoListSuccess)
        self.assertEqual(result.total, 2)
        self.assertEqual(result.remaining, 1)
        self.assertEqual([item.content for item in result.todos], ["Gather facts", "Draft reply"])

        with patch.object(
            TodoRepository,
            "list_for_chat",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            err = await todo_read(_ctx(thread_id="c1"))
        self.assertIsInstance(err, TodoError)
        assert isinstance(err, TodoError)
        self.assertEqual(err.error, "todo_read_failed")


class TestAssignTodoIds(unittest.TestCase):
    def test_preserves_explicit_and_content_matched_ids_without_collisions(self) -> None:
        existing = [
            _row("id-a", "Step A"),
            _row("id-b", "Step B"),
            _row("id-dup-1", "Repeat"),
            _row("id-dup-2", "Repeat"),
        ]
        assigned = assign_todo_ids(
            existing,
            [
                # Explicit id matching an existing row wins even if content changed.
                TodoItemRecord(content="Step A renamed", id="id-a"),
                # Duplicate explicit id gets a fresh id instead of colliding.
                TodoItemRecord(content="Fresh copy", id="id-a"),
                # Foreign/caller-invented id is ignored; content match reuses id-b.
                TodoItemRecord(content="Step B", id="foreign-id"),
                # Duplicate contents reuse distinct unclaimed existing ids in order.
                TodoItemRecord(content="Repeat"),
                TodoItemRecord(content="Repeat"),
                # Brand-new item gets a new unique id.
                TodoItemRecord(content="Brand new", id="1"),
            ],
        )
        self.assertEqual(len(assigned), 6)
        self.assertEqual(len(set(assigned)), 6)
        self.assertEqual(assigned[0], "id-a")
        self.assertNotEqual(assigned[1], "id-a")
        self.assertEqual(assigned[2], "id-b")
        self.assertEqual(assigned[3], "id-dup-1")
        self.assertEqual(assigned[4], "id-dup-2")
        self.assertNotEqual(assigned[5], "1")


class TestTodoEvent(unittest.IsolatedAsyncioTestCase):
    async def test_emit_todo_list_omits_run_id_when_none(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        await emit_todo_list(queue, chat_id="c9", todos=[])
        event = json.loads(await queue.get())
        self.assertEqual(
            event,
            {
                "type": "data-todo",
                "id": "todo:c9",
                "data": {"id": "todo:c9", "chatId": "c9", "todos": []},
            },
        )


if __name__ == "__main__":
    unittest.main()
