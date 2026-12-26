"""Unit tests for `todo_write`, `todo_read`, argument validation, and `data-todo`
SSE events."""

from __future__ import annotations

import asyncio
import json
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any, get_type_hints
from unittest.mock import AsyncMock, patch

from pydantic import TypeAdapter, ValidationError
from pydantic_ai.messages import ModelResponse, TextPart

from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
    RUN_WAITING_INPUT,
    TRIGGER_SCHEDULED,
    TRIGGER_USER,
)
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
from src.workflow.runner import workflow_sse_source
from src.workflow.todo_lifecycle import settle_run_todos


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
            run_id="r1",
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


class TestSettleRunTodos(unittest.IsolatedAsyncioTestCase):
    async def test_scheduled_run_clears_todos_on_terminal_states_and_emits_empty(
        self,
    ) -> None:
        for status in (RUN_COMPLETED, RUN_FAILED, RUN_ABORTED):
            with self.subTest(status=status):
                queue: asyncio.Queue[str | None] = asyncio.Queue()
                clear_mock = AsyncMock(return_value=True)
                reset_mock = AsyncMock()
                with (
                    patch.object(TodoRepository, "clear_for_chat", clear_mock),
                    patch.object(
                        TodoRepository, "reset_in_progress_for_chat", reset_mock
                    ),
                ):
                    settled = await settle_run_todos(
                        chat_id="c1",
                        run_id="r-sched",
                        run_status=status,
                        trigger=TRIGGER_SCHEDULED,
                        tool_calls=[{"toolName": "todo_write"}],
                        goal_active=False,
                        incognito=False,
                        event_queue=queue,
                    )
                self.assertTrue(settled)
                clear_mock.assert_awaited_once_with("c1", run_id="r-sched")
                reset_mock.assert_not_awaited()
                event = json.loads(await queue.get())
                self.assertEqual(event["type"], "data-todo")
                self.assertEqual(event["data"]["runId"], "r-sched")
                self.assertEqual(event["data"]["todos"], [])

    async def test_scheduled_run_without_todo_write_leaves_existing_todos_alone(
        self,
    ) -> None:
        clear_mock = AsyncMock(return_value=True)
        with patch.object(TodoRepository, "clear_for_chat", clear_mock):
            await settle_run_todos(
                chat_id="c1",
                run_id="r-sched",
                run_status=RUN_COMPLETED,
                trigger=TRIGGER_SCHEDULED,
                tool_calls=[{"toolName": "calculate"}],
                goal_active=False,
                incognito=False,
                event_queue=None,
            )
        clear_mock.assert_not_awaited()

    async def test_failed_todo_write_does_not_trigger_settlement(self) -> None:
        clear_mock = AsyncMock(return_value=True)
        reset_mock = AsyncMock(return_value=[])
        with (
            patch.object(TodoRepository, "clear_for_chat", clear_mock),
            patch.object(TodoRepository, "reset_in_progress_for_chat", reset_mock),
        ):
            await settle_run_todos(
                chat_id="c1",
                run_id="r-failed-write",
                run_status=RUN_COMPLETED,
                trigger=TRIGGER_SCHEDULED,
                tool_calls=[
                    {
                        "toolName": "todo_write",
                        "output": {"success": False, "error": "todo_save_failed"},
                    }
                ],
                goal_active=False,
                incognito=False,
                event_queue=None,
            )
        clear_mock.assert_not_awaited()
        reset_mock.assert_not_awaited()

    async def test_user_run_resets_in_progress_todos_and_emits_updated_list(
        self,
    ) -> None:
        updated_rows = [
            _row("t1", "Step 1", "pending", "high", 0),
            _row("t2", "Step 2", "pending", "medium", 1),
        ]
        for status in (RUN_FAILED, RUN_ABORTED, RUN_COMPLETED):
            with self.subTest(status=status):
                queue: asyncio.Queue[str | None] = asyncio.Queue()
                reset_mock = AsyncMock(return_value=updated_rows)
                clear_mock = AsyncMock()
                with (
                    patch.object(
                        TodoRepository, "reset_in_progress_for_chat", reset_mock
                    ),
                    patch.object(TodoRepository, "clear_for_chat", clear_mock),
                ):
                    settled = await settle_run_todos(
                        chat_id="c1",
                        run_id="r-user",
                        run_status=status,
                        trigger=TRIGGER_USER,
                        tool_calls=[{"toolName": "todo_write"}],
                        goal_active=False,
                        incognito=False,
                        event_queue=queue,
                    )
                self.assertTrue(settled)
                reset_mock.assert_awaited_once_with("c1", run_id="r-user")
                clear_mock.assert_not_awaited()
                event = json.loads(await queue.get())
                self.assertEqual(event["type"], "data-todo")
                self.assertEqual(
                    [t["status"] for t in event["data"]["todos"]],
                    ["pending", "pending"],
                )

    async def test_skips_non_terminal_goal_and_incognito_runs(self) -> None:
        clear_mock = AsyncMock()
        reset_mock = AsyncMock()
        with (
            patch.object(TodoRepository, "clear_for_chat", clear_mock),
            patch.object(TodoRepository, "reset_in_progress_for_chat", reset_mock),
        ):
            for kwargs in (
                {"run_status": RUN_WAITING_INPUT, "goal_active": False, "incognito": False},
                {"run_status": RUN_INTERRUPTED, "goal_active": False, "incognito": False},
                {"run_status": RUN_FAILED, "goal_active": True, "incognito": False},
                {"run_status": RUN_FAILED, "goal_active": False, "incognito": True},
            ):
                settled = await settle_run_todos(
                    chat_id="c1",
                    run_id="r1",
                    trigger=TRIGGER_SCHEDULED,
                    tool_calls=[{"toolName": "todo_write"}],
                    event_queue=None,
                    **kwargs,
                )
                self.assertTrue(settled)
        clear_mock.assert_not_awaited()
        reset_mock.assert_not_awaited()

    async def test_returns_false_on_db_error_and_true_on_emit_error(self) -> None:
        with patch.object(
            TodoRepository,
            "clear_for_chat",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            self.assertFalse(
                await settle_run_todos(
                    chat_id="c1",
                    run_id="r-err",
                    run_status=RUN_COMPLETED,
                    trigger=TRIGGER_SCHEDULED,
                    tool_calls=[{"toolName": "todo_write"}],
                    goal_active=False,
                    incognito=False,
                    event_queue=asyncio.Queue(),
                )
            )

        with (
            patch.object(
                TodoRepository, "clear_for_chat", AsyncMock(return_value=True)
            ),
            patch(
                "src.workflow.todo_lifecycle.emit_todo_list",
                AsyncMock(side_effect=RuntimeError("queue broken")),
            ),
        ):
            self.assertTrue(
                await settle_run_todos(
                    chat_id="c1",
                    run_id="r-emit-err",
                    run_status=RUN_COMPLETED,
                    trigger=TRIGGER_SCHEDULED,
                    tool_calls=[{"toolName": "todo_write"}],
                    goal_active=False,
                    incognito=False,
                    event_queue=asyncio.Queue(),
                )
            )


class TestRunnerTodoSettlementFallback(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def _fake_turn(deps: Any) -> None:
        deps.new_messages.append(ModelResponse(parts=[TextPart(content="Done.")]))

    @contextmanager
    def _runner_patches(self, settle: Any) -> Any:
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "src.workflow.runner.MessageRepository.list_history_rows",
                    AsyncMock(return_value=[]),
                )
            )
            stack.enter_context(
                patch("src.workflow.runner.ChatRunRepository.start", AsyncMock())
            )
            stack.enter_context(
                patch(
                    "src.workflow.runner.ChatRunRepository.save",
                    AsyncMock(return_value=[]),
                )
            )
            stack.enter_context(
                patch("src.workflow.runner.run_chat_turn", side_effect=self._fake_turn)
            )
            stack.enter_context(patch("src.workflow.runner.settle_run_todos", settle))
            yield

    async def test_finally_retries_when_initial_db_settlement_fails(self) -> None:
        settle_mock = AsyncMock(side_effect=[False, True])
        with self._runner_patches(settle_mock):
            _ = [
                chunk
                async for chunk in workflow_sse_source(
                    stream_id="r-retry",
                    prompt="Digest",
                    thread_id="c1",
                    user_id="",
                    user_message_parts=None,
                    trigger=TRIGGER_SCHEDULED,
                    toolsets=[],
                )
            ]

        self.assertEqual(settle_mock.await_count, 2)
        self.assertIsNotNone(settle_mock.await_args_list[0].kwargs["event_queue"])
        self.assertIsNone(settle_mock.await_args_list[1].kwargs["event_queue"])
        self.assertEqual(
            settle_mock.await_args_list[1].kwargs["run_status"], RUN_COMPLETED
        )

    async def test_finally_settles_todos_when_cancelled_mid_settlement(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        calls: list[tuple[str, bool]] = []

        async def _fake_settle(**kwargs: Any) -> bool:
            calls.append((kwargs["run_status"], kwargs["event_queue"] is not None))
            if len(calls) == 1:
                entered.set()
                await release.wait()
            return True

        with self._runner_patches(AsyncMock(side_effect=_fake_settle)):
            stream = workflow_sse_source(
                stream_id="r-cancel-mid-settle",
                prompt="Digest",
                thread_id="c1",
                user_id="",
                user_message_parts=None,
                trigger=TRIGGER_SCHEDULED,
                toolsets=[],
            )
            first = await anext(stream)
            self.assertIn('"start"', first)
            await entered.wait()
            await stream.aclose()

        self.assertEqual(calls, [(RUN_COMPLETED, True), (RUN_COMPLETED, False)])


if __name__ == "__main__":
    unittest.main()
