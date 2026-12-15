"""Unit tests for `RunEngine` interactive `ui_prompt` queue cutoff, direct-send
retries, request-ID answer binding, and mixed deferred-tool resume behaviour."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import ModelRequest, ToolReturnPart

from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage
from src.workflow.history import dump_model_message


def _waiting(run_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=run_id, chat_id="c1", user_id="u1", trigger="user", goal_id=None
    )


def _stored_tool_return(
    tool_name: str, content: str, tool_call_id: str
) -> SimpleNamespace:
    return SimpleNamespace(
        content=dump_model_message(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name=tool_name,
                        content=content,
                        tool_call_id=tool_call_id,
                    )
                ]
            )
        )
    )


class TestRunEngineUiPromptQueueAndMixedResume(unittest.IsolatedAsyncioTestCase):
    async def test_pre_form_queued_message_stays_queued_on_drain_and_direct_retry_while_post_form_reply_delivers(
        self,
    ) -> None:
        engine = RunEngine()
        t0 = datetime(2026, 12, 12, 8, 0, tzinfo=UTC).replace(tzinfo=None)
        form_time = t0 + timedelta(seconds=10)
        reply_time = t0 + timedelta(seconds=20)

        waiting = _waiting("run-wait-1")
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
        stored_return_row = _stored_tool_return(
            "ui_prompt", "The user replied instead: Use Pro instead", "tc-ui-1"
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
        waiting = _waiting("run-mixed")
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
        stored_q_return_row = _stored_tool_return(
            "question", "The user replied instead: Confirmed", "tc-q"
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

    async def test_mixed_wait_drain_continues_after_partial_answered_outcome(
        self,
    ) -> None:
        engine = RunEngine()
        t0 = datetime(2026, 12, 12, 10, 0, tzinfo=UTC).replace(tzinfo=None)
        form_time = t0 + timedelta(seconds=10)
        reply_time = t0 + timedelta(seconds=20)

        waiting = _waiting("run-mixed-drain")
        req_q = SimpleNamespace(
            id="req-q-1",
            run_id="run-mixed-drain",
            kind="question",
            status="pending",
            tool_call_id="tc-q-1",
            tool_name="question",
            payload={"questions": [{"question": "Continue?"}]},
            created_at=form_time,
        )
        req_ui = SimpleNamespace(
            id="req-ui-1",
            run_id="run-mixed-drain",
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
        row_before_form = SimpleNamespace(
            id="msg-before-form",
            chat_id="c1",
            user_id="u1",
            queue_status="starting",
            queue_mode="queue",
            content={"parts": [{"type": "text", "text": "Yes continue"}]},
            created_at=t0,
        )
        row_after_form = SimpleNamespace(
            id="msg-after-form",
            chat_id="c1",
            user_id="u1",
            queue_status="starting",
            queue_mode="queue",
            content={"parts": [{"type": "text", "text": "Go with Pro"}]},
            created_at=reply_time,
        )

        answered_q = SimpleNamespace(
            **{
                **req_q.__dict__,
                "status": "answered",
                "answer": {"via": "message", "text": "Yes continue"},
            }
        )
        answered_ui = SimpleNamespace(
            **{
                **req_ui.__dict__,
                "status": "answered",
                "answer": {"via": "message", "text": "Go with Pro"},
            }
        )
        fake_chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=False)
        stored_q_row = _stored_tool_return("question", "Yes continue", "tc-q-1")
        stored_ui_row = _stored_tool_return("ui_prompt", "Go with Pro", "tc-ui-1")
        exec_mock = AsyncMock()
        claim_mock = AsyncMock(side_effect=[row_before_form, row_after_form])
        pending_state = [req_q, req_ui]
        answered_state: list[Any] = []

        async def _fake_answer(
            *_args: Any, **kwargs: Any
        ) -> tuple[list[Any], bool, bool]:
            req_ids = kwargs["request_ids"]
            if req_ids == ["req-q-1"]:
                pending_state[:] = [req_ui]
                answered_state.append(answered_q)
                return ([answered_q], True, False)
            pending_state[:] = []
            answered_state.append(answered_ui)
            return ([answered_ui], False, True)

        answer_mock = AsyncMock(side_effect=_fake_answer)

        engine._queued_chats.add("c1")
        with (
            patch(
                "src.runs.engine.ChatRunRepository.get_waiting_for_chat",
                AsyncMock(return_value=waiting),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(side_effect=lambda _run_id: list(pending_state)),
            ),
            patch(
                "src.runs.engine.MessageRepository.claim_next_queued_human",
                claim_mock,
            ),
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                answer_mock,
            ),
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(return_value=[stored_q_row, stored_ui_row]),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_answered",
                AsyncMock(side_effect=lambda _run_id: list(answered_state)),
            ),
            patch.object(engine, "_execute_resumed", exec_mock),
        ):
            resumed = await engine._advance_chat_queue("c1")
            if resumed and resumed.task:
                await resumed.task

        self.assertIsNotNone(resumed)
        exec_mock.assert_awaited_once()
        engine._unregister(resumed)  # type: ignore[arg-type]
        self.assertEqual(claim_mock.await_count, 2)
        self.assertEqual(claim_mock.await_args_list[0].kwargs, {})
        self.assertEqual(
            claim_mock.await_args_list[1].kwargs, {"created_after": form_time}
        )
        self.assertEqual(
            answer_mock.await_args_list[0].kwargs["request_ids"], ["req-q-1"]
        )
        self.assertEqual(
            answer_mock.await_args_list[1].kwargs["request_ids"], ["req-ui-1"]
        )

    async def test_fresh_chat_send_in_mixed_wait_leaves_untargeted_form_pending(
        self,
    ) -> None:
        engine = RunEngine()
        now = datetime(2026, 12, 12, 11, 0, tzinfo=UTC).replace(tzinfo=None)
        waiting = _waiting("run-mixed-fresh")
        fake_chat = SimpleNamespace(id="c1", user_id="u1", is_incognito=False)
        req_q = SimpleNamespace(
            id="req-q-1",
            run_id="run-mixed-fresh",
            kind="question",
            status="pending",
            tool_call_id="tc-q-1",
            tool_name="question",
            payload={"questions": [{"question": "Confirm?"}]},
            created_at=now,
        )
        req_ui = SimpleNamespace(
            id="req-ui-1",
            run_id="run-mixed-fresh",
            kind="question",
            status="pending",
            tool_call_id="tc-ui-1",
            tool_name="ui_prompt",
            payload={
                "prompt": "Pick tier",
                "ui": 'b = Button("Go")\nroot = Stack([b])',
            },
            created_at=now,
        )
        answered_q = SimpleNamespace(**{**req_q.__dict__, "status": "answered"})
        answered_ui = SimpleNamespace(**{**req_ui.__dict__, "status": "answered"})

        # 1. Fresh send during mixed wait answers ONLY the ordinary question; form stays pending.
        first_job = RunJob(
            id="msg-fresh-1",
            chat_id="c1",
            user_id="u1",
            messages=[{"role": "user", "content": "Yes"}],
            user_message=UserMessage(parts=[{"type": "text", "text": "Yes"}]),
        )
        first_answer = AsyncMock(return_value=([answered_q], True, False))
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[req_q, req_ui]),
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
                AsyncMock(return_value="Yes"),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                first_answer,
            ),
        ):
            res1 = await engine._handle_waiting_run(waiting, first_job)  # type: ignore[arg-type]

        self.assertEqual(res1.kind, "answered")
        self.assertIsNone(res1.run)
        self.assertEqual(res1.waiting_run_id, "run-mixed-fresh")
        self.assertEqual(first_answer.await_args.kwargs["request_ids"], ["req-q-1"])

        # 2. Once only the form remains, a fresh text reply still overrides it and resumes.
        second_job = RunJob(
            id="msg-fresh-2",
            chat_id="c1",
            user_id="u1",
            messages=[{"role": "user", "content": "Skip form, use Pro"}],
            user_message=UserMessage(
                parts=[{"type": "text", "text": "Skip form, use Pro"}]
            ),
        )
        second_answer = AsyncMock(return_value=([answered_ui], False, True))
        exec_mock = AsyncMock()
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[req_ui]),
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
                AsyncMock(return_value="Skip form, use Pro"),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.answer_waiting_questions",
                second_answer,
            ),
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(return_value=[]),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_answered",
                AsyncMock(return_value=[]),
            ),
            patch.object(engine, "_execute_resumed", exec_mock),
        ):
            res2 = await engine._handle_waiting_run(waiting, second_job)  # type: ignore[arg-type]
            if res2.run and res2.run.task:
                await res2.run.task

        self.assertEqual(res2.kind, "resumed")
        self.assertEqual(second_answer.await_args.kwargs["request_ids"], ["req-ui-1"])
        exec_mock.assert_awaited_once()
        engine._unregister(res2.run)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
