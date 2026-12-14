"""Unit tests for `RunEngine` interactive `ui_prompt` queue cutoff, direct-send
retries, request-ID answer binding, and mixed deferred-tool resume behaviour."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import ModelRequest, ToolReturnPart

from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage
from src.workflow.history import dump_model_message


class TestRunEngineUiPromptQueueAndMixedResume(unittest.IsolatedAsyncioTestCase):
    async def test_pre_form_queued_message_stays_queued_on_drain_and_direct_retry_while_post_form_reply_delivers(
        self,
    ) -> None:
        engine = RunEngine()
        t0 = datetime(2026, 12, 12, 8, 0, tzinfo=UTC).replace(tzinfo=None)
        form_time = t0 + timedelta(seconds=10)
        reply_time = t0 + timedelta(seconds=20)

        waiting = SimpleNamespace(
            id="run-wait-1",
            chat_id="c1",
            user_id="u1",
            trigger="user",
            goal_id=None,
        )
        ui_req = SimpleNamespace(
            id="req-ui-1",
            run_id="run-wait-1",
            kind="question",
            status="pending",
            tool_call_id="tc-ui-1",
            tool_name="ui_prompt",
            payload={
                "prompt": "Pick tier",
                "ui": 'b = Button("Go")\nroot = Stack([b])',
            },
            created_at=form_time,
        )
        pre_queued_row = SimpleNamespace(
            id="msg-pre-queued",
            chat_id="c1",
            user_id="u1",
            queue_status="queued",
            queue_mode="queue",
            created_at=t0,
        )

        # 1. Queue drain passes `created_after=form_time` and leaves `msg-pre-queued` queued.
        claim_mock = AsyncMock(return_value=None)
        engine._queued_chats.add("c1")
        with (
            patch(
                "src.runs.engine.ChatRunRepository.get_waiting_for_chat",
                AsyncMock(return_value=waiting),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[ui_req]),
            ),
            patch(
                "src.runs.engine.MessageRepository.claim_next_queued_human", claim_mock
            ),
        ):
            drained = await engine._advance_chat_queue("c1")

        self.assertIsNone(drained)
        claim_mock.assert_awaited_once_with("c1", created_after=form_time)
        self.assertIn("c1", engine._queued_chats)

        # 2. Direct retry of `msg-pre-queued` while waiting also keeps it queued without closing the form.
        answer_mock = AsyncMock()
        retry_job = RunJob(
            id="msg-pre-queued",
            chat_id="c1",
            user_id="u1",
            messages=[{"role": "user", "content": "Run after"}],
            user_message=UserMessage(parts=[{"type": "text", "text": "Run after"}]),
        )
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[ui_req]),
            ),
            patch(
                "src.runs.engine.MessageRepository.get_by_id",
                AsyncMock(return_value=pre_queued_row),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                answer_mock,
            ),
        ):
            retry_res = await engine._handle_waiting_run(waiting, retry_job)  # type: ignore[arg-type]

        self.assertEqual(retry_res.kind, "queued")
        self.assertEqual(retry_res.queued_message_id, "msg-pre-queued")
        answer_mock.assert_not_awaited()

        # 3. A post-form queued reply (`created_at >= form_time`) is delivered and resumes the run.
        post_job = RunJob(
            id="msg-post-reply",
            chat_id="c1",
            user_id="u1",
            messages=[],
            user_message=UserMessage(
                parts=[{"type": "text", "text": "Use Pro instead"}]
            ),
            from_queue=True,
            prompt="Use Pro instead",
        )
        fake_chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=False)
        answered_ui = SimpleNamespace(
            **{
                **ui_req.__dict__,
                "status": "answered",
                "answer": {"via": "message", "text": "Use Pro instead"},
            }
        )
        stored_return_row = SimpleNamespace(
            content=dump_model_message(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="ui_prompt",
                            content="The user replied instead: Use Pro instead",
                            tool_call_id="tc-ui-1",
                        )
                    ]
                )
            )
        )
        exec_mock = AsyncMock()
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[ui_req]),
            ),
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                AsyncMock(return_value=([answered_ui], False, True)),
            ) as answer_post,
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(return_value=[stored_return_row]),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_answered",
                AsyncMock(return_value=[answered_ui]),
            ),
            patch.object(engine, "_execute_resumed", exec_mock),
        ):
            post_res = await engine._handle_waiting_run(
                waiting,  # type: ignore[arg-type]
                post_job,
                queued_created_at=reply_time,
            )
            if post_res.run and post_res.run.task:
                await post_res.run.task

        self.assertEqual(post_res.kind, "resumed")
        self.assertEqual(answer_post.await_args.kwargs["request_ids"], ["req-ui-1"])
        exec_mock.assert_awaited_once()

    async def test_mixed_structured_answer_and_chat_reply_gives_one_result_per_call_and_recovers_on_prep_failure(
        self,
    ) -> None:
        engine = RunEngine()
        now = datetime(2026, 12, 12, 9, 0, tzinfo=UTC).replace(tzinfo=None)
        waiting = SimpleNamespace(
            id="run-mixed",
            chat_id="c1",
            user_id="u1",
            trigger="user",
            goal_id=None,
        )
        fake_chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=False)
        already_answered_ui = SimpleNamespace(
            id="req-ui",
            run_id="run-mixed",
            kind="question",
            status="answered",
            tool_call_id="tc-ui",
            tool_name="ui_prompt",
            payload={
                "prompt": "Choose env",
                "ui": 'env = Choice("env", "Environment", ["Staging", "Prod"])\nb = Button("Go")\nroot = Stack([env, b])',
            },
            answer={"via": "ui", "button": "Go", "values": {"env": "Prod"}},
            created_at=now,
        )
        pending_question = SimpleNamespace(
            id="req-q",
            run_id="run-mixed",
            kind="question",
            status="pending",
            tool_call_id="tc-q",
            tool_name="question",
            payload={"questions": [{"question": "Confirm?"}]},
            created_at=now,
        )
        answered_question = SimpleNamespace(
            **{
                **pending_question.__dict__,
                "status": "answered",
                "answer": {"via": "message", "text": "Confirmed"},
            }
        )
        stored_q_return_row = SimpleNamespace(
            content=dump_model_message(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="question",
                            content="The user replied instead: Confirmed",
                            tool_call_id="tc-q",
                        )
                    ]
                )
            )
        )
        reply_job = RunJob(
            id="msg-reply-q",
            chat_id="c1",
            user_id="u1",
            messages=[{"role": "user", "content": "Confirmed"}],
            user_message=UserMessage(parts=[{"type": "text", "text": "Confirmed"}]),
        )

        # Happy path: `tc-q` already has a stored ToolReturnPart, so `deferred_tool_results`
        # carries ONLY `tc-ui` (each deferred call receives exactly one result).
        exec_mock = AsyncMock()
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[pending_question]),
            ),
            patch(
                "src.runs.engine.MessageRepository.get_by_id",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.runs.engine.prepare_user_prompt",
                AsyncMock(return_value="Confirmed"),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                AsyncMock(return_value=([answered_question], False, True)),
            ),
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(return_value=[stored_q_return_row]),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_answered",
                AsyncMock(return_value=[already_answered_ui, answered_question]),
            ),
            patch.object(engine, "_execute_resumed", exec_mock),
        ):
            res = await engine._handle_waiting_run(waiting, reply_job)  # type: ignore[arg-type]
            if res.run and res.run.task:
                await res.run.task

        self.assertEqual(res.kind, "resumed")
        deferred = exec_mock.await_args.kwargs["deferred_tool_results"]
        self.assertIsNotNone(deferred)
        self.assertEqual(set(deferred.calls.keys()), {"tc-ui"})
        self.assertIn("Environment (env): Prod", str(deferred.calls["tc-ui"]))
        engine._unregister(res.run)  # type: ignore[arg-type]

        # Failure path: preparation raises -> ActiveRun is unregistered and run is recovered.
        recover_mock = AsyncMock()
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[pending_question]),
            ),
            patch(
                "src.runs.engine.MessageRepository.get_by_id",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.runs.engine.prepare_user_prompt",
                AsyncMock(return_value="Confirmed"),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                AsyncMock(return_value=([answered_question], False, True)),
            ),
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(side_effect=RuntimeError("db down")),
            ),
            patch.object(engine, "_recover_unstarted_running", recover_mock),
            self.assertRaisesRegex(RuntimeError, "db down"),
        ):
            await engine._handle_waiting_run(waiting, reply_job)  # type: ignore[arg-type]

        self.assertIsNone(engine.active_for_chat("c1"))
        recover_mock.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
