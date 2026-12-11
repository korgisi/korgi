from __future__ import annotations

import asyncio
import contextlib
import json
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.core.run_limits import RunLimitOverrides
from src.workflow.runner import workflow_sse_source


def _complete(deps, text: str = "") -> None:
    """Simulate what `run_tool_capable_agent` records for a finished run."""
    if text:
        deps.final_text_collector.append(text)
    deps.new_messages[:] = [
        ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
        ModelResponse(parts=[TextPart(content=text or "ok")]),
    ]


class RunnerTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.save = AsyncMock(return_value=True)
        self.start = AsyncMock(return_value=None)
        self.mark_failed = AsyncMock(return_value=None)
        self.record_compaction = AsyncMock(return_value=None)
        self.abort_event = asyncio.Event()
        self.history_rows = AsyncMock(return_value=[])
        self.user_persona = AsyncMock(return_value=("", None))
        self.user_memories = AsyncMock(return_value=[])
        self.user_run_settings = AsyncMock(return_value=RunLimitOverrides())
        for p in (
            patch("src.workflow.runner.UserRepository.get_persona", self.user_persona),
            patch(
                "src.workflow.runner.UserRepository.get_run_settings",
                self.user_run_settings,
            ),
            patch(
                "src.workflow.runner.UserMemoryRepository.list_for_user",
                self.user_memories,
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def collect(self, chat_turn, *, extra_patches=(), **kwargs):
        params = dict(
            stream_id="stream-1",
            prompt="Find the weather",
            thread_id="thread-1",
            user_id="user-1",
            user_message_parts=[{"type": "text", "text": "Find the weather"}],
            abort_event=self.abort_event,
        )
        params.update(kwargs)
        patches = [
            patch(
                "src.workflow.runner.MessageRepository.list_history_rows",
                self.history_rows,
            ),
            patch(
                "src.workflow.runner.MessageRepository.record_compaction",
                self.record_compaction,
            ),
            patch("src.workflow.runner.run_chat_turn", side_effect=chat_turn),
            patch("src.workflow.runner.ChatRunRepository.start", self.start),
            patch("src.workflow.runner.ChatRunRepository.save", self.save),
            patch(
                "src.workflow.runner.ChatRunRepository.mark_failed", self.mark_failed
            ),
            *extra_patches,
        ]
        events: list[dict | str] = []
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            async for item in workflow_sse_source(**params):
                events.append(json.loads(item) if item != "[DONE]" else item)
        return events

    @property
    def record(self):
        self.save.assert_awaited_once()
        return self.save.await_args.args[0]


class TestWorkflowRunnerPersistence(RunnerTestCase):
    async def test_tool_only_turn_is_saved_with_cost(self) -> None:
        async def chat_turn(deps):
            deps.tool_calls_collector["call-1"] = {
                "toolCallId": "call-1",
                "toolName": "web_search",
                "input": {"query": "amsterdam weather"},
                "output": {"answer": "sunny"},
            }
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.01})
            _complete(deps)

        events = await self.collect(chat_turn)

        self.assertEqual(events[0], {"type": "start", "messageId": unittest.mock.ANY})
        self.assertEqual(
            events[1],
            {"type": "data-run-status", "data": {"runId": "stream-1", "status": "running"}},
        )
        self.assertEqual(
            events[2],
            {
                "type": "data-run-status",
                "data": {
                    "runId": "stream-1",
                    "status": "completed",
                    "stopReason": "end_turn",
                },
            },
        )
        self.assertEqual(events[3], {"type": "finish", "finishReason": "stop"})
        self.assertEqual(events[4], "[DONE]")

        record = self.record
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.trigger, "user")
        self.assertEqual(record.user_message.id, "stream-1")
        self.assertEqual(record.user_message.seq, 0)
        self.assertEqual(record.user_message.kind, "request")
        self.assertEqual(
            record.user_message.content["parts"][0]["content"], "Find the weather"
        )
        self.assertIsNone(record.user_message.content["metadata"])
        (assistant,) = record.assistant_messages
        self.assertEqual(assistant.id, events[0]["messageId"])
        self.assertEqual(record.assistant_message_id, assistant.id)
        self.assertEqual((assistant.role, assistant.seq), ("assistant", 1))
        self.assertIsNone(assistant.content["metadata"])
        # The run row carries the cost; the row was started up front.
        self.assertEqual(record.provider_cost_usd, Decimal("0.01"))
        started = self.start.await_args.args[0]
        self.assertEqual(started.id, record.id)
        # The prompt request lives on the user row only.
        self.assertEqual([m.kind for m in record.assistant_messages], ["response"])

    async def test_turn_is_stored_one_model_message_per_row(self) -> None:
        async def chat_turn(deps):
            deps.tool_calls_collector["call-1"] = {
                "toolCallId": "call-1",
                "toolName": "make_file",
                "input": {},
                "output": {
                    "success": True,
                    "s3_path": "generated/d",
                    "mime_type": "application/octet-stream",
                    "filename": "d.bin",
                },
            }
            deps.final_text_collector.append("Done")
            deps.new_messages[:] = [
                ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
                ModelResponse(
                    parts=[ToolCallPart(tool_name="make_file", tool_call_id="call-1")]
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="make_file", tool_call_id="call-1", content="ok"
                        )
                    ]
                ),
                ModelResponse(parts=[TextPart(content="Done")]),
            ]

        upload = {"type": "file", "url": "uploads/u", "mediaType": "image/png"}
        await self.collect(
            chat_turn,
            assistant_message_id="asst-1",
            user_message_parts=[{"type": "text", "text": "Find the weather"}, upload],
        )
        record = self.record
        self.assertEqual(record.user_message.content["metadata"], {"files": [upload]})
        self.assertEqual(
            [(m.id, m.role, m.seq, m.kind) for m in record.assistant_messages],
            [
                ("asst-1", "assistant", 1, "response"),
                ("asst-1:1", "assistant", 2, "request"),
                ("asst-1:2", "assistant", 3, "response"),
            ],
        )
        self.assertIsNone(record.assistant_messages[0].content["metadata"])
        self.assertEqual(
            record.assistant_messages[2].content["metadata"]["files"][0]["url"],
            "generated/d",
        )

    async def test_completed_steps_are_stored_as_they_happen(self) -> None:
        stored: list[list[str]] = []
        self.save_steps = AsyncMock(
            side_effect=lambda run_id, **kw: stored.append(
                [m.id for m in kw["messages"]]
            )
        )
        tool_call = ModelResponse(
            parts=[ToolCallPart(tool_name="make_file", tool_call_id="call-1")]
        )
        tool_return = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="make_file", tool_call_id="call-1", content="ok"
                )
            ]
        )

        async def chat_turn(deps):
            prompt = ModelRequest(parts=[UserPromptPart(content=deps.prompt)])
            await deps.persist_steps([prompt, tool_call, tool_return])
            _complete(deps, "Done")

        await self.collect(
            chat_turn,
            assistant_message_id="asst-1",
            extra_patches=[
                patch("src.workflow.runner.ChatRunRepository.save_steps", self.save_steps)
            ],
        )
        self.assertEqual(stored, [["asst-1", "asst-1:1"]])
        kwargs = self.save_steps.await_args.kwargs
        self.assertEqual((kwargs["chat_id"], kwargs["user_id"]), ("thread-1", "user-1"))
        self.assertEqual(self.save_steps.await_args.args, ("stream-1",))

    async def test_failing_step_store_does_not_stop_the_run(self) -> None:
        self.save_steps = AsyncMock(side_effect=RuntimeError("db down"))

        async def chat_turn(deps):
            prompt = ModelRequest(parts=[UserPromptPart(content=deps.prompt)])
            await deps.persist_steps([prompt, ModelResponse(parts=[TextPart(content="x")])])
            _complete(deps, "Done")

        await self.collect(
            chat_turn,
            extra_patches=[
                patch("src.workflow.runner.ChatRunRepository.save_steps", self.save_steps)
            ],
        )
        self.assertEqual(self.record.status, "completed")

    async def test_aborted_run_keeps_its_steps_and_the_text_of_the_step_in_flight(
        self,
    ) -> None:
        self.save_steps = AsyncMock()
        tool_call = ModelResponse(
            parts=[
                TextPart(content="Looking"),
                ToolCallPart(tool_name="web_search", tool_call_id="call-1"),
            ]
        )
        tool_return = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="web_search", tool_call_id="call-1", content="ok"
                )
            ]
        )

        async def chat_turn(deps):
            deps.final_text_collector.append("Looking")
            prompt = ModelRequest(parts=[UserPromptPart(content=deps.prompt)])
            await deps.persist_steps([prompt, tool_call, tool_return])
            deps.final_text_collector.append("The answ")
            self.abort_event.set()

        await self.collect(
            chat_turn,
            assistant_message_id="asst-1",
            extra_patches=[
                patch("src.workflow.runner.ChatRunRepository.save_steps", self.save_steps)
            ],
        )
        record = self.record
        self.assertEqual(record.status, "aborted")
        self.assertEqual(
            [(m.id, m.seq, m.kind) for m in record.assistant_messages],
            [
                ("asst-1", 1, "response"),
                ("asst-1:1", 2, "request"),
                ("asst-1:2", 3, "response"),
            ],
        )
        self.assertEqual(
            record.assistant_messages[2].content["parts"][0]["content"], "The answ"
        )

    async def test_persists_before_the_stream_ends(self) -> None:
        order: list[str] = []
        self.save.side_effect = lambda *_: order.append("save") or True

        async def chat_turn(deps):
            _complete(deps, "hi")

        events = await self.collect(chat_turn)
        order.append("events")
        self.assertEqual(order, ["save", "events"])
        self.assertEqual(events[-2], {"type": "finish", "finishReason": "stop"})
        self.assertEqual(events[-1], "[DONE]")

    async def test_cost_is_stored_on_the_run_not_streamed(self) -> None:
        async def chat_turn(deps):
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.01})
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.08})
            _complete(deps, "hello")

        events = await self.collect(chat_turn)
        self.assertFalse(
            any(isinstance(e, dict) and '"cost":' in json.dumps(e) for e in events)
        )
        self.assertEqual(self.record.provider_cost_usd, Decimal("0.09"))

    async def test_aborted_run_keeps_partial_text_and_cost(self) -> None:
        async def chat_turn(deps):
            deps.final_text_collector.append("partial")
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.05})
            self.abort_event.set()

        await self.collect(chat_turn)
        record = self.record
        self.assertEqual(record.status, "aborted")
        self.assertIsNone(record.error)
        self.assertEqual(record.provider_cost_usd, Decimal("0.05"))
        self.assertEqual(
            record.assistant_messages[0].content["parts"][0]["content"], "partial"
        )

    async def test_scheduled_run_stores_trigger_request_row(self) -> None:
        captured_instructions: list[str] = []

        async def chat_turn(deps):
            captured_instructions.append(deps.context_instructions)
            _complete(deps, "done")

        trigger = {"type": "data-scheduled-trigger", "data": {"jobId": "job-1"}}
        await self.collect(
            chat_turn,
            stream_id="scheduled-trigger:job-1",
            user_message_parts=[trigger],
            user_message_role="data",
            assistant_message_id="scheduled-assistant:job-1",
            trigger="scheduled",
        )
        record = self.record
        self.assertEqual(record.trigger, "scheduled")
        self.assertEqual(self.start.await_args.args[0].trigger, "scheduled")
        self.assertEqual(len(captured_instructions), 1)
        self.assertIn("Scheduled run:", captured_instructions[0])
        self.assertIn("Do NOT reply with a bare acknowledgement", captured_instructions[0])
        self.assertEqual(
            (record.user_message.id, record.user_message.role, record.user_message.seq),
            ("scheduled-trigger:job-1", "data", 0),
        )
        self.assertEqual(
            record.user_message.content["parts"][0]["content"], "Find the weather"
        )
        self.assertEqual(
            record.user_message.content["metadata"], {"dataParts": [trigger]}
        )
        self.assertEqual(record.assistant_message_id, "scheduled-assistant:job-1")
        self.assertEqual(
            [(m.id, m.kind, m.seq) for m in record.assistant_messages],
            [("scheduled-assistant:job-1", "response", 1)],
        )

    async def test_loads_history_into_deps_and_persists_compaction(self) -> None:
        captured = {}
        self.history_rows.return_value = [
            MagicMock(
                role="data",
                run_id=None,
                seq=0,
                is_summary=True,
                compacted=False,
                content={
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "user-prompt",
                            "content": "Summary of the conversation so far:\n\nEarlier summary",
                        }
                    ],
                },
            ),
            MagicMock(
                role="user",
                run_id=None,
                seq=0,
                is_summary=False,
                compacted=False,
                content={
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "old q"}],
                },
            ),
        ]

        async def chat_turn(deps):
            captured["history"] = deps.message_history
            captured["instructions"] = deps.context_instructions
            summary_msg = ModelRequest(parts=[UserPromptPart(content="Compacted")])
            captured["summary_id"] = await deps.persist_compaction(summary_msg, False)
            _complete(deps, "a")

        await self.collect(chat_turn)
        self.history_rows.assert_awaited_once_with("thread-1")
        self.assertEqual(len(captured["history"]), 2)
        self.assertIn("Earlier summary", captured["history"][0].parts[0].content)
        self.assertEqual(captured["history"][1].parts[0].content, "old q")
        self.assertIn("Today's date:", captured["instructions"])
        self.assertTrue(captured["summary_id"].startswith("compaction:"))
        self.record_compaction.assert_awaited_once()
        kwargs = self.record_compaction.await_args.kwargs
        self.assertEqual(kwargs["chat_id"], "thread-1")
        self.assertEqual(kwargs["user_id"], "user-1")
        self.assertIsNone(kwargs["before_message_id"])

    async def test_incognito_sends_no_history_and_skips_compaction_persistence(self) -> None:
        captured = {}

        async def chat_turn(deps):
            captured["history"] = deps.message_history
            captured["incognito"] = deps.incognito
            summary_msg = ModelRequest(parts=[UserPromptPart(content="Compacted")])
            captured["summary_id"] = await deps.persist_compaction(summary_msg, False)
            _complete(deps, "a")

        await self.collect(chat_turn, incognito=True)
        self.history_rows.assert_not_awaited()
        self.record_compaction.assert_not_awaited()
        self.assertEqual(captured, {"history": [], "incognito": True, "summary_id": None})

    async def test_stores_generated_files_with_the_reply(self) -> None:
        async def chat_turn(deps):
            deps.tool_calls_collector["call-1"] = {
                "toolCallId": "call-1",
                "toolName": "some_transfer",
                "input": {},
                "output": {
                    "success": True,
                    "s3_path": "generated/a",
                    "mime_type": "application/octet-stream",
                    "filename": "a.bin",
                },
            }
            _complete(deps, "Here is the file.")

        await self.collect(chat_turn)
        expected = {
            "url": "generated/a",
            "mediaType": "application/octet-stream",
            "filename": "a.bin",
        }
        # The stored turn's last response carries the UI file part.
        last = self.record.assistant_messages[-1]
        self.assertEqual(last.content["metadata"], {"files": [{"type": "file", **expected}]})

    async def test_links_scheduled_jobs_created_in_the_run(self) -> None:
        async def chat_turn(deps):
            deps.tool_calls_collector["call-1"] = {
                "toolCallId": "call-1",
                "toolName": "schedule_follow_up",
                "input": {},
                "output": {"success": True, "job_id": "job-9"},
            }
            _complete(deps, "Scheduled.")

        await self.collect(chat_turn)
        self.assertEqual(self.record.scheduled_job_ids, ("job-9",))

    async def test_incognito_omits_user_memory_from_instructions(self) -> None:
        from types import SimpleNamespace

        self.user_persona.return_value = ("Stay direct.", None)
        self.user_memories.return_value = [
            SimpleNamespace(id="mem-secret", content="Lives in Berlin")
        ]
        seen: dict[str, str] = {}

        async def chat_turn(deps):
            seen["instructions"] = deps.context_instructions
            _complete(deps, "Done.")

        await self.collect(chat_turn, incognito=True)
        self.user_memories.assert_not_awaited()
        self.assertIn("Persona:\nStay direct.", seen["instructions"])
        self.assertNotIn("Lives in Berlin", seen["instructions"])
        self.assertNotIn("User memory:", seen["instructions"])


class _FakeStreamResult:
    """Stand-in for `agent.run_stream(...)` returning a small text stream."""

    def __init__(self, deltas: list[str]):
        self._deltas = deltas

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def stream_text(self, *, delta: bool = False, debounce_by: float = 0.0):
        for d in self._deltas:
            yield d


class TestWorkflowRunnerErrorPath(RunnerTestCase):
    async def _run_failing(self, explainer) -> list[dict | str]:
        async def chat_turn(deps):
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.5})
            raise RuntimeError("workflow blew up")

        return await self.collect(
            chat_turn,
            prompt="Что-то спроси",
            extra_patches=[
                patch(
                    "src.workflow.error_utils.error_explanation_agent",
                    side_effect=lambda: explainer,
                )
            ],
        )

    def assert_failed_run_stored(self) -> None:
        record = self.record
        self.assertEqual(record.status, "failed")
        self.assertIn("workflow blew up", record.error)
        self.assertEqual(record.provider_cost_usd, Decimal("0.5"))
        self.assertEqual(record.assistant_messages, ())
        self.assertEqual(record.user_message.id, "stream-1")

    async def test_emits_text_stream_and_stores_failed_run(self) -> None:
        explainer = MagicMock()
        explainer.run_stream = MagicMock(
            return_value=_FakeStreamResult(["Прости, ", "что-то ", "пошло не так."])
        )

        events = await self._run_failing(explainer)

        text_deltas = [
            e for e in events if isinstance(e, dict) and e.get("type") == "text-delta"
        ]
        self.assertEqual(
            "".join(d["delta"] for d in text_deltas), "Прости, что-то пошло не так."
        )
        self.assertEqual(events[-2], {"type": "finish", "finishReason": "error"})
        self.assertEqual(events[-1], "[DONE]")
        self.assert_failed_run_stored()

    async def test_explainer_failure_falls_back_to_static_message(self) -> None:
        explainer = MagicMock()
        explainer.run_stream = MagicMock(side_effect=RuntimeError("explainer down"))

        events = await self._run_failing(explainer)

        joined = "".join(
            e["delta"] for e in events if isinstance(e, dict) and e.get("type") == "text-delta"
        )
        self.assertIn("something went wrong", joined.lower())
        self.assert_failed_run_stored()


class TestRunLifecycle(RunnerTestCase):
    async def test_running_row_is_created_before_the_turn(self) -> None:
        order: list[str] = []
        self.start.side_effect = lambda *_: order.append("start")

        async def chat_turn(deps):
            order.append("turn")
            _complete(deps, "hi")

        await self.collect(chat_turn)
        self.assertEqual(order, ["start", "turn"])
        started = self.start.await_args.args[0]
        self.assertEqual(started.chat_id, "thread-1")
        self.assertEqual(started.user_id, "user-1")
        self.assertEqual(self.record.id, started.id)
        self.mark_failed.assert_not_awaited()

    async def test_run_id_is_the_stream_id(self) -> None:
        seen = {}

        async def chat_turn(deps):
            seen["run_id"] = deps.run_id
            _complete(deps, "hi")

        await self.collect(chat_turn)
        started = self.start.await_args.args[0]
        self.assertEqual(seen["run_id"], "stream-1")
        self.assertEqual(started.id, "stream-1")
        self.assertEqual(self.record.user_message.id, "stream-1")
        # The request is stored with the run row, before the agent starts.
        self.assertEqual(started.user_message.id, "stream-1")

    async def test_start_failure_streams_error_and_runs_nothing(self) -> None:
        self.start.side_effect = RuntimeError("db down")
        chat_turn = AsyncMock()

        events = await self.collect(chat_turn)

        self.assertEqual(events[0]["type"], "error")
        self.assertEqual(events[-1], "[DONE]")
        chat_turn.assert_not_awaited()
        self.save.assert_not_awaited()

    async def test_persist_failure_marks_run_failed_and_streams_error(self) -> None:
        self.save.side_effect = RuntimeError("tx rolled back")
        explainer = MagicMock()
        explainer.run_stream = MagicMock(return_value=_FakeStreamResult(["Sorry."]))

        async def chat_turn(deps):
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.01})
            _complete(deps, "answer")

        events = await self.collect(
            chat_turn,
            extra_patches=[
                patch(
                    "src.workflow.error_utils.error_explanation_agent",
                    side_effect=lambda: explainer,
                )
            ],
        )

        dict_events = [e for e in events if isinstance(e, dict)]
        self.assertTrue(any(e["type"] == "error" for e in dict_events))
        self.assertEqual(events[-2], {"type": "finish", "finishReason": "error"})
        self.assertEqual(events[-1], "[DONE]")
        self.save.assert_awaited_once()
        run_id = self.save.await_args.args[0].id
        self.mark_failed.assert_awaited_once()
        self.assertEqual(self.mark_failed.await_args.args[0], run_id)
        self.assertIn("tx rolled back", self.mark_failed.await_args.args[1])
        # The user's request is kept with the failed run.
        self.assertEqual(self.mark_failed.await_args.args[2].id, "stream-1")

    async def test_client_disconnect_stores_aborted_run(self) -> None:
        release = asyncio.Event()

        async def chat_turn(deps):
            deps.final_text_collector.append("partial")
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.05})
            await deps.event_queue.put(json.dumps({"type": "text-delta", "delta": "p"}))
            await release.wait()

        params = dict(
            stream_id="stream-1",
            prompt="Find the weather",
            thread_id="thread-1",
            user_id="user-1",
            user_message_parts=[{"type": "text", "text": "Find the weather"}],
            abort_event=self.abort_event,
        )
        with contextlib.ExitStack() as stack:
            for p in [
                patch(
                    "src.workflow.runner.MessageRepository.list_history_rows",
                    self.history_rows,
                ),
                patch("src.workflow.runner.run_chat_turn", side_effect=chat_turn),
                patch("src.workflow.runner.ChatRunRepository.start", self.start),
                patch("src.workflow.runner.ChatRunRepository.save", self.save),
            ]:
                stack.enter_context(p)
            source = workflow_sse_source(**params)
            seen = 0
            async for item in source:
                seen += 1
                if json.loads(item).get("type") == "text-delta":
                    break
            await source.aclose()

        self.assertGreater(seen, 0)
        record = self.record
        self.assertEqual(record.status, "aborted")
        self.assertEqual(
            record.assistant_messages[0].content["parts"][0]["content"], "partial"
        )

    async def test_cancelled_during_shutdown_stores_interrupted_run(self) -> None:
        interrupt = asyncio.Event()
        release = asyncio.Event()

        async def chat_turn(deps):
            deps.final_text_collector.append("partial")
            await deps.event_queue.put(json.dumps({"type": "text-delta", "delta": "p"}))
            await release.wait()

        with contextlib.ExitStack() as stack:
            for p in [
                patch(
                    "src.workflow.runner.MessageRepository.list_history_rows",
                    self.history_rows,
                ),
                patch("src.workflow.runner.run_chat_turn", side_effect=chat_turn),
                patch("src.workflow.runner.ChatRunRepository.start", self.start),
                patch("src.workflow.runner.ChatRunRepository.save", self.save),
            ]:
                stack.enter_context(p)

            async def consume():
                async for _ in workflow_sse_source(
                    stream_id="stream-1",
                    prompt="hi",
                    thread_id="thread-1",
                    user_id="user-1",
                    user_message_parts=None,
                    interrupt_event=interrupt,
                ):
                    pass

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.05)
            interrupt.set()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(self.record.status, "interrupted")
        self.assertEqual(
            self.record.assistant_messages[0].content["parts"][0]["content"], "partial"
        )

    async def test_failed_persist_of_aborted_run_marks_run_failed(self) -> None:
        self.save.side_effect = RuntimeError("tx rolled back")
        explainer = MagicMock()
        explainer.run_stream = MagicMock(return_value=_FakeStreamResult(["Sorry."]))

        async def chat_turn(deps):
            deps.final_text_collector.append("partial")
            self.abort_event.set()

        await self.collect(chat_turn,
            extra_patches=[
                patch(
                    "src.workflow.error_utils.error_explanation_agent",
                    side_effect=lambda: explainer,
                )
            ],
        )
        self.mark_failed.assert_awaited_once()
        self.assertEqual(
            self.mark_failed.await_args.args[0], self.save.await_args.args[0].id
        )

    async def test_new_turn_repairs_orphaned_tool_call_in_loaded_history(self) -> None:
        from types import SimpleNamespace
        from pydantic_ai.messages import (
            ModelRequest,
            ModelResponse,
            ToolCallPart,
            ToolReturnPart,
            UserPromptPart,
        )
        from src.workflow.history import dump_model_message

        self.history_rows.return_value = [
            SimpleNamespace(
                content=dump_model_message(
                    ModelRequest(parts=[UserPromptPart(content="earlier")])
                )
            ),
            SimpleNamespace(
                content=dump_model_message(
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="calc",
                                args={"expr": "2+2"},
                                tool_call_id="tc-dangling",
                            )
                        ]
                    )
                )
            ),
        ]

        seen_history: list = []

        async def chat_turn(deps):
            seen_history.extend(deps.message_history)
            deps.final_text_collector.append("Recovered.")

        await self.collect(chat_turn)

        self.assertEqual(len(seen_history), 3)
        self.assertIsInstance(seen_history[2], ModelRequest)
        (part,) = seen_history[2].parts
        self.assertIsInstance(part, ToolReturnPart)
        self.assertEqual(part.tool_call_id, "tc-dangling")
        self.assertTrue(part.content["interrupted"])

    async def test_compacted_resume_skips_history_repair_and_keeps_mcp_permission(
        self,
    ) -> None:
        from datetime import UTC, datetime
        from types import SimpleNamespace
        from pydantic_ai.messages import (
            ModelRequest,
            ModelResponse,
            ToolCallPart,
            UserPromptPart,
        )
        from src.workflow.history import dump_model_message

        compacted_user_row = SimpleNamespace(
            id="stream-1",
            role="user",
            seq=0,
            compacted=True,
            content=dump_model_message(
                ModelRequest(parts=[UserPromptPart(content="Post update")])
            ),
        )
        summary_row = SimpleNamespace(
            id="summary-1",
            role="data",
            seq=0,
            compacted=False,
            content=dump_model_message(
                ModelRequest(parts=[UserPromptPart(content="Summary before cut-off")])
            ),
        )
        mcp_call_row = SimpleNamespace(
            id="asst-1",
            role="assistant",
            seq=1,
            compacted=False,
            content=dump_model_message(
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="mcp__slack__post_message",
                            args={"channel": "#ops"},
                            tool_call_id="tc-mcp-1",
                        )
                    ]
                )
            ),
        )
        self.history_rows.return_value = [summary_row, mcp_call_row]
        run_row = SimpleNamespace(
            started_at=datetime.now(UTC).replace(tzinfo=None),
            model="fake-model",
            trigger="user",
            usage={},
        )
        chat_turn = AsyncMock()

        with contextlib.ExitStack() as stack:
            for p in [
                patch(
                    "src.workflow.runner.ChatRunRepository.get_for_user",
                    AsyncMock(return_value=run_row),
                ),
                patch(
                    "src.workflow.runner.MessageRepository.list_run_rows",
                    AsyncMock(return_value=[compacted_user_row, mcp_call_row]),
                ),
                patch(
                    "src.workflow.runner.MessageRepository.list_history_rows",
                    self.history_rows,
                ),
                patch("src.workflow.runner.run_chat_turn", chat_turn),
                patch("src.workflow.runner.ChatRunRepository.save", self.save),
            ]:
                stack.enter_context(p)
            chunks = [
                json.loads(item)
                async for item in workflow_sse_source(
                    stream_id="stream-1",
                    prompt="",
                    thread_id="thread-1",
                    user_id="user-1",
                    user_message_parts=None,
                    resume=True,
                )
                if item != "[DONE]"
            ]

        chat_turn.assert_not_awaited()
        self.assertEqual(len(self.record.pending_requests), 1)
        (pending_req,) = self.record.pending_requests
        self.assertEqual(pending_req.kind, "permission")
        self.assertEqual(pending_req.tool_name, "mcp__slack__post_message")
        self.assertEqual(self.record.status, "waiting_input")
        self.assertTrue(any(c.get("type") == "data-permission" for c in chunks))

    async def test_run_settings_lookup_failure_propagates_without_falling_back(
        self,
    ) -> None:
        self.user_run_settings.side_effect = RuntimeError("db read failed")
        chat_turn = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "db read failed"):
            await self.collect(chat_turn)
        chat_turn.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
