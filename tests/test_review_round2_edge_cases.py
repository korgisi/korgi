"""Focused regression tests for selective child denial on steering, parent save-failure
child cleanup, renamed-bot checkpoint resume, empty-chat rollback on final concurrency
rejection, and continuous capped-backoff scheduled settlement recovery."""

from __future__ import annotations

import asyncio
import contextlib
import unittest
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from shared_db_case import SharedDbTestCase

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.goals import CreateGoalRequest
from src.api.services.goals import GoalsService
from src.db.models import Chat, ChatRun, Goal, Message, RunRequest
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_FAILED,
    RUN_WAITING_INPUT,
    MessageRecord,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.run_request.models import (
    REQUEST_STATUS_ANSWERED,
    REQUEST_STATUS_PENDING,
)
from src.runs.models import RunOutcome, StartResult
from src.workflow import scheduled_run as scheduled_run_mod
from src.workflow.bot_consult import run_bot_consult
from src.workflow.history import dump_model_message
from src.workflow.state import WorkflowDeps


class TestReviewRound2UnitCases(unittest.IsolatedAsyncioTestCase):
    async def test_renamed_bot_resumes_by_checkpoint_bot_id(self) -> None:
        renamed_bot = SimpleNamespace(
            id="bot-ops",
            user_id="u1",
            name="Operations Renamed",
            avatar=None,
            persona="Handle ops.",
            default_model_id=None,
            approved_mcp_server_ids=[],
        )
        parent_deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="chat-1",
            resource_id="u1",
            prompt="Parent prompt",
            context_instructions="",
            final_text_collector=[],
            tool_calls_collector={},
            usage_collector=[],
            message_history=[],
            incognito=False,
            run_id="parent-run-1",
            chat_model="openrouter:test",
            persist_child_runs=False,
        )
        paused_step = dump_model_message(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="mcp__ext__write",
                        args={},
                        tool_call_id="tc-child",
                    )
                ]
            )
        )
        ctx = SimpleNamespace(
            deps=parent_deps,
            tool_call_id="tc-parent",
            tool_call_approved=True,
            tool_call_metadata={
                "child_checkpoint": {
                    "kind": "bot_consult",
                    "childRunId": "child-run-1",
                    "botId": "bot-ops",
                    "prompt": "Do ops",
                    "activeToolCallId": "tc-child",
                    "steps": [paused_step],
                    "usage": [],
                    "startedAt": datetime.now(UTC).isoformat(),
                },
                "child_answer": {"decision": "deny", "approved": False},
                "child_payload": {"botId": "bot-ops", "botName": "Ops"},
            },
        )
        model = ScriptedModel([ScriptedTurn(text="Resumed under new name.")])
        with (
            patch(
                "src.workflow.bot_consult.BotRepository.get_owned",
                AsyncMock(return_value=renamed_bot),
            ) as get_owned_mock,
            patch(
                "src.workflow.bot_consult.BotRepository.get_by_name",
                AsyncMock(return_value=None),
            ) as get_by_name_mock,
            patch(
                "src.workflow.bot_consult.UserMemoryRepository.list_for_user",
                AsyncMock(return_value=[]),
            ),
        ):
            res = await run_bot_consult(
                ctx,  # type: ignore[arg-type]
                bot_name="Ops",
                prompt="Do ops",
                model_override=model,
            )
        get_owned_mock.assert_awaited_once_with("bot-ops", "u1")
        get_by_name_mock.assert_not_awaited()
        self.assertTrue(res.success)
        self.assertEqual(res.bot_id, "bot-ops")
        self.assertEqual(res.bot_name, "Operations Renamed")

    async def test_scheduled_settlement_recovery_retries_past_four_failures(
        self,
    ) -> None:
        attempts = 0

        async def _flaky_settle(_run_id: str, *, incognito: bool = False) -> bool:
            nonlocal attempts
            attempts += 1
            if attempts < 6:
                raise RuntimeError("db still down")
            return True

        scheduled_run_mod._pending_settle_retries.clear()
        with (
            patch.object(
                scheduled_run_mod, "settle_scheduled_run", side_effect=_flaky_settle
            ),
            patch.object(
                scheduled_run_mod,
                "defer_follow_up",
                AsyncMock(side_effect=RuntimeError("queue also down")),
            ),
            patch.object(scheduled_run_mod.asyncio, "sleep", AsyncMock()),
        ):
            settled = await scheduled_run_mod.settle_scheduled_run_with_retry(
                "scheduled-trigger:job-outage", incognito=False
            )
            self.assertFalse(settled)
            task = scheduled_run_mod._pending_settle_retries.get("job-outage")
            self.assertIsNotNone(task)
            assert task is not None
            await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(attempts, 6)
        self.assertNotIn("job-outage", scheduled_run_mod._pending_settle_retries)

    async def test_engine_announce_settles_scheduled_run_even_when_status_is_none(
        self,
    ) -> None:
        from src.runs.engine import RunEngine

        engine = RunEngine()
        run = SimpleNamespace(id="scheduled-trigger:job-null-status")
        job = SimpleNamespace(
            kind="scheduled_job",
            user_id="u1",
            chat_id="c1",
        )
        outcome = RunOutcome(status="completed", incognito=False)
        with patch(
            "src.workflow.scheduled_run.settle_scheduled_run_with_retry",
            AsyncMock(return_value=True),
        ) as settle_mock:
            await engine._announce(run, job, outcome, status=None, watched=False)  # type: ignore[arg-type]
        settle_mock.assert_awaited_once_with(
            "scheduled-trigger:job-null-status", incognito=False
        )


class TestReviewRound2DbCases(SharedDbTestCase):
    async def test_deny_waiting_permissions_aborts_only_pending_checkpoint_children(
        self,
    ) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        async with self.Session() as session:
            session.add_all(
                [
                    ChatRun(
                        id="parent-run",
                        chat_id="c1",
                        user_id="u1",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    ChatRun(
                        id="child-approved",
                        chat_id="c1",
                        user_id="u1",
                        parent_run_id="parent-run",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    ChatRun(
                        id="child-pending",
                        chat_id="c1",
                        user_id="u1",
                        parent_run_id="parent-run",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    ChatRun(
                        id="child-pending-nested",
                        chat_id="c1",
                        user_id="u1",
                        parent_run_id="child-pending",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    RunRequest(
                        id="req-approved",
                        run_id="parent-run",
                        kind="permission",
                        status=REQUEST_STATUS_ANSWERED,
                        tool_call_id="tc-a",
                        tool_name="task",
                        payload={"reason": "mcp_tool_approval"},
                        checkpoint={"childRunId": "child-approved"},
                        answer={"decision": "allow", "approved": True},
                    ),
                    RunRequest(
                        id="req-pending",
                        run_id="parent-run",
                        kind="permission",
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id="tc-b",
                        tool_name="task",
                        payload={"reason": "mcp_tool_approval"},
                        checkpoint={
                            "childRunId": "child-pending",
                            "nestedCheckpoints": {
                                "tc-inner": {"childRunId": "child-pending-nested"}
                            },
                        },
                    ),
                ]
            )
            await session.commit()

        user_msg = MessageRecord(
            id="msg-steer",
            role="user",
            seq=1,
            content={"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "Pivot"}]},
        )
        denied, has_rem, resumed = await ChatRunRepository.deny_waiting_permissions(
            "parent-run",
            chat_id="c1",
            user_id="u1",
            note="Pivot",
            build_tool_return=lambda _reqs, _names: None,
            user_message=user_msg,
        )
        self.assertEqual(len(denied), 1)
        self.assertFalse(has_rem)
        self.assertTrue(resumed)

        async with self.Session() as session:
            child_a = await session.get(ChatRun, "child-approved")
            child_b = await session.get(ChatRun, "child-pending")
            child_b_nested = await session.get(ChatRun, "child-pending-nested")
            assert child_a and child_b and child_b_nested
            self.assertEqual(child_a.status, RUN_WAITING_INPUT)
            self.assertEqual(child_b.status, RUN_ABORTED)
            self.assertEqual(child_b_nested.status, RUN_ABORTED)

    async def test_fail_paused_children_preserves_usage_and_marks_nested_failed(
        self,
    ) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        usage_payload = {
            "total": {"input": 100, "output": 50},
            "calls": [{"model": "openrouter:test", "costUsd": "0.02"}],
        }
        async with self.Session() as session:
            session.add_all(
                [
                    ChatRun(
                        id="parent-save-fail",
                        chat_id="c1",
                        user_id="u1",
                        status=RUN_FAILED,
                        started_at=now,
                    ),
                    ChatRun(
                        id="child-p1",
                        chat_id="c1",
                        user_id="u1",
                        parent_run_id="parent-save-fail",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                        usage=usage_payload,
                        provider_cost_usd=Decimal("0.02"),
                    ),
                    ChatRun(
                        id="child-p1-nested",
                        chat_id="c1",
                        user_id="u1",
                        parent_run_id="child-p1",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                        usage=usage_payload,
                        provider_cost_usd=Decimal("0.01"),
                    ),
                ]
            )
            await session.commit()

        ids = ChatRunRepository.checkpoint_child_run_ids(
            [
                {
                    "childRunId": "child-p1",
                    "nestedCheckpoints": {
                        "tc-nested": {"childRunId": "child-p1-nested"}
                    },
                }
            ]
        )
        updated = await ChatRunRepository.fail_paused_children(
            ids, error="parent persist failed"
        )
        self.assertEqual(updated, 2)

        async with self.Session() as session:
            c1 = await session.get(ChatRun, "child-p1")
            c2 = await session.get(ChatRun, "child-p1-nested")
            assert c1 and c2
            self.assertEqual(c1.status, RUN_FAILED)
            self.assertEqual(c2.status, RUN_FAILED)
            self.assertEqual(c1.usage, usage_payload)
            self.assertEqual(c1.provider_cost_usd, Decimal("0.02"))
            self.assertEqual(c2.provider_cost_usd, Decimal("0.01"))

    async def test_goal_final_concurrency_rejection_removes_only_newly_created_empty_chat(
        self,
    ) -> None:
        settings = MagicMock()
        settings.max_concurrent_runs = 2
        settings.goal_max_cost_usd = Decimal("5.00")
        settings.goal_max_steps = 50
        settings.goal_max_duration_seconds = 600
        engine = MagicMock()
        engine.enter_chat_mutation.side_effect = lambda _cid: contextlib.nullcontext(
            True
        )
        engine.active_for_chat.return_value = None
        engine.active_runs.return_value = []
        engine.start = AsyncMock(return_value=StartResult(kind="concurrency_limit"))

        svc = GoalsService(engine, settings, rate_limiter=None)
        with self.assertRaises(ApiError) as err:
            await svc.create(
                "brand-new-goal-chat",
                "u1",
                CreateGoalRequest(objective="Investigate incident"),
            )
        self.assertEqual(err.exception.code, ApiErrorCode.RATE_LIMITED)
        self.assertIsNone(await ChatRepository.get_chat("brand-new-goal-chat"))

        # Existing chats are NEVER deleted on final concurrency rejection.
        with self.assertRaises(ApiError):
            await svc.create(
                "c1",
                "u1",
                CreateGoalRequest(objective="Investigate incident"),
            )
        self.assertIsNotNone(await ChatRepository.get_chat("c1"))

        # A populated chat is NEVER deleted by `delete_if_empty`.
        async with self.Session() as session:
            session.add(Chat(id="populated-chat", user_id="u1", title="Populated"))
            session.add(
                Message(
                    id="m-pop",
                    chat_id="populated-chat",
                    user_id="u1",
                    role="assistant",
                    kind="response",
                    seq=1,
                    content=ModelResponse(parts=[TextPart(content="hi")]).model_dump(
                        mode="json"
                    )
                    if hasattr(ModelResponse, "model_dump")
                    else {"kind": "response", "parts": []},
                )
            )
            await session.commit()
        self.assertFalse(await ChatRepository.delete_if_empty("populated-chat", "u1"))
        self.assertIsNotNone(await ChatRepository.get_chat("populated-chat"))

        # Also verify no orphaned Goal rows remain for `brand-new-goal-chat`.
        async with self.Session() as session:
            goals = list(
                await session.scalars(
                    Goal.__table__.select().where(Goal.chat_id == "brand-new-goal-chat")
                )
            )
            self.assertEqual(goals, [])


if __name__ == "__main__":
    unittest.main()
