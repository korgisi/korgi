"""Overlap recovery unit tests and Postgres settlement tests for bot routines."""

from __future__ import annotations

import asyncio
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from shared_db_case import SharedDbTestCase

from evals.harness.routine_fakes import ScenarioRoutineStore
from src.background.routines import run_routine
from src.deps import RunDeps
from src.domain.bot.repository import BotRepository
from src.domain.routine.models import DueRoutine
from src.domain.routine.repository import RoutineRepository
from src.runs.models import ActiveRun, StartResult
from src.tools.routines import RoutineSuccess, routine
from src.workflow.routine_run import (
    occurrence_job_id,
    routine_trigger_message_id,
    run_routine_occurrence,
)


class TestRoutineOverlapAndRecovery(unittest.IsolatedAsyncioTestCase):
    def _due_routine(self, next_run_at: datetime) -> DueRoutine:
        return DueRoutine(
            id="r-1",
            user_id="user-1",
            bot_id="bot-1",
            chat_id="chat-1",
            title="Morning briefing",
            instruction="Summarize updates.",
            cron="0 8 * * 1-5",
            timezone="UTC",
            next_run_at=next_run_at,
        )

    async def test_attached_occurrence_waits_for_completion_instead_of_raising_busy(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        run_id = routine_trigger_message_id(occurrence_job_id(due.id, slot))
        active = ActiveRun(
            id=run_id,
            chat_id="chat-1",
            user_id="user-1",
            kind="scheduled_job",
        )
        start_entered = asyncio.Event()

        async def _fake_start(_job):
            start_entered.set()
            return StartResult("attached", active)

        engine = MagicMock()
        engine.get.return_value = None
        engine.start = AsyncMock(side_effect=_fake_start)

        with (
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "src.workflow.routine_run.ChatRepository.get_chat",
                new=AsyncMock(
                    return_value=SimpleNamespace(
                        id="chat-1", user_id="user-1", bot_id="bot-1"
                    )
                ),
            ),
            patch(
                "src.workflow.routine_run.UserRepository.get_contact",
                new=AsyncMock(return_value=SimpleNamespace(id="user-1")),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(
                    return_value=(
                        "completed",
                        [
                            {
                                "kind": "response",
                                "parts": [
                                    {"part_kind": "text", "content": "Briefing ready"}
                                ],
                            }
                        ],
                    )
                ),
            ) as reply_mock,
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
            patch("src.workflow.routine_run.publish_chat_updated"),
            patch("src.workflow.routine_run.publish_bot_updated"),
        ):
            task = asyncio.create_task(run_routine_occurrence(due, slot, engine))
            try:
                await start_entered.wait()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                reply_mock.assert_not_awaited()
                notify_mock.assert_not_awaited()
                active.finished.set()
                result = await task
            finally:
                active.finished.set()
                if not task.done():
                    await task

        self.assertEqual(result["status"], "completed")
        notify_mock.assert_awaited_once()
        self.assertEqual(notify_mock.await_args.kwargs["kind"], "routine_completed")

    async def test_nonterminal_reply_during_reconcile_skips_notification_and_settlement(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        engine = MagicMock()
        engine.get.return_value = None
        engine.start = AsyncMock()

        with (
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(
                    return_value=("running", [{"kind": "response", "parts": []}])
                ),
            ),
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
        ):
            result = await run_routine_occurrence(due, slot, engine)

        self.assertEqual(result, {"status": "in_progress", "error": None})
        engine.start.assert_not_awaited()
        notify_mock.assert_not_awaited()

        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})
        with (
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(return_value={"status": "in_progress", "error": None}),
            ),
            patch(
                "src.background.routines.RoutineRepository.record_run_outcome",
                new=AsyncMock(),
            ) as record_mock,
            patch(
                "src.background.routines._notify_failure", new=AsyncMock()
            ) as notify_fail,
            patch(
                "src.background.routines.try_defer_routine", new=AsyncMock()
            ) as defer_mock,
        ):
            await run_routine(context, "r-1", slot.isoformat())

        record_mock.assert_not_awaited()
        notify_fail.assert_not_awaited()
        defer_mock.assert_not_awaited()

    async def test_waiting_input_occurrence_expires_after_next_tick(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        run_id = routine_trigger_message_id(occurrence_job_id(due.id, slot))
        engine = MagicMock()
        engine.get.return_value = None

        fake_dt_before = MagicMock(wraps=datetime)
        fake_dt_before.now.return_value = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
        with (
            patch("src.workflow.routine_run.datetime", fake_dt_before),
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(return_value=("waiting_input", [])),
            ),
            patch(
                "src.workflow.routine_run.ChatRunRepository.abort_waiting_run",
                new=AsyncMock(),
            ) as abort_mock,
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
        ):
            before_result = await run_routine_occurrence(due, slot, engine)

        self.assertEqual(before_result, {"status": "in_progress", "error": None})
        abort_mock.assert_not_awaited()
        notify_mock.assert_not_awaited()

        fake_dt_after = MagicMock(wraps=datetime)
        fake_dt_after.now.return_value = datetime(2026, 6, 2, 8, 5, tzinfo=UTC)
        with (
            patch("src.workflow.routine_run.datetime", fake_dt_after),
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(return_value=("waiting_input", [])),
            ),
            patch(
                "src.workflow.routine_run.ChatRunRepository.abort_waiting_run",
                new=AsyncMock(return_value=True),
            ) as abort_mock,
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
            patch("src.workflow.routine_run.publish_chat_updated"),
            patch("src.workflow.routine_run.publish_bot_updated"),
        ):
            after_result = await run_routine_occurrence(due, slot, engine)

        abort_mock.assert_awaited_once_with(run_id)
        notify_mock.assert_awaited_once()
        self.assertEqual(notify_mock.await_args.kwargs["kind"], "routine_failed")
        self.assertEqual(after_result["status"], "failed")

    async def test_waiting_input_abort_race_reloads_outcome(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        engine = MagicMock()
        engine.get.return_value = None
        fake_dt = MagicMock(wraps=datetime)
        fake_dt.now.return_value = datetime(2026, 6, 2, 8, 5, tzinfo=UTC)

        # Case 1: user answered right before abort, so run is now running.
        with (
            patch("src.workflow.routine_run.datetime", fake_dt),
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(side_effect=[("waiting_input", []), ("running", [])]),
            ),
            patch(
                "src.workflow.routine_run.ChatRunRepository.abort_waiting_run",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
        ):
            resumed = await run_routine_occurrence(due, slot, engine)

        self.assertEqual(resumed, {"status": "in_progress", "error": None})
        notify_mock.assert_not_awaited()

        # Case 2: user answered and run already completed before abort ran.
        completed_contents = [
            {
                "kind": "response",
                "parts": [{"part_kind": "text", "content": "Answered and done"}],
            }
        ]
        with (
            patch("src.workflow.routine_run.datetime", fake_dt),
            patch(
                "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.message_exists",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workflow.routine_run.MessageRepository.get_run_reply",
                new=AsyncMock(
                    side_effect=[
                        ("waiting_input", []),
                        ("completed", completed_contents),
                    ]
                ),
            ),
            patch(
                "src.workflow.routine_run.ChatRunRepository.abort_waiting_run",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
            patch("src.workflow.routine_run.publish_chat_updated"),
            patch("src.workflow.routine_run.publish_bot_updated"),
        ):
            finished = await run_routine_occurrence(due, slot, engine)

        self.assertEqual(finished["status"], "completed")
        notify_mock.assert_awaited_once()
        self.assertEqual(notify_mock.await_args.kwargs["kind"], "routine_completed")

    async def test_create_defaults_omitted_instruction_to_title(self) -> None:
        store = ScenarioRoutineStore()
        ctx = SimpleNamespace(
            deps=RunDeps(
                thread_id="chat-1",
                resource_id="user-1",
                bot_id="bot-1",
                incognito=False,
                timezone="UTC",
                run_id="run-1",
            ),
            tool_call_id="call-1",
        )
        with (
            patch(
                "src.tools.routines.BotRepository.get_with_chat_state",
                new=AsyncMock(return_value=SimpleNamespace(chat_id="chat-1")),
            ),
            patch("src.tools.routines.RoutineRepository", store),
            patch(
                "src.tools.routines.try_defer_routine", new=AsyncMock(return_value=True)
            ),
            patch("src.tools.routines.publish_bot_updated"),
        ):
            res = await routine(
                ctx,  # type: ignore[arg-type]
                action="create",
                title="Check weather",
                cron="0 8 * * *",
            )
        self.assertIsInstance(res, RoutineSuccess)
        assert isinstance(res, RoutineSuccess) and res.routine is not None
        self.assertEqual(res.routine.instruction, "Check weather")


class TestRoutineRepositoryDb(SharedDbTestCase):
    async def _create_bot_and_routine(self, *, next_run_at: datetime):
        bot = await BotRepository.create(user_id="u1", name="Ops")
        chat_id = await BotRepository.get_chat_id_for_bot(bot.id, "u1")
        assert chat_id is not None
        created = await RoutineRepository.create(
            user_id="u1",
            bot_id=bot.id,
            chat_id=chat_id,
            title="Morning briefing",
            instruction="Summarize updates.",
            cron="0 8 * * 1-5",
            timezone="UTC",
            enabled=True,
            next_run_at=next_run_at,
        )
        return bot, created

    async def test_record_run_outcome_advances_matching_enabled_slot(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        bot, created = await self._create_bot_and_routine(next_run_at=slot)

        updated, advanced = await RoutineRepository.record_run_outcome(
            created.id,
            expected_run_at=slot,
            ran_at=datetime(2026, 6, 1, 8, 1, tzinfo=UTC),
            status="completed",
            error=None,
        )

        expected_next = datetime(2026, 6, 2, 8, 0, tzinfo=UTC)
        self.assertTrue(advanced)
        assert updated is not None
        self.assertEqual(updated.next_run_at, expected_next)
        self.assertEqual(updated.last_run_status, "completed")

        stored = await RoutineRepository.get_owned(created.id, "u1", bot_id=bot.id)
        assert stored is not None
        self.assertEqual(stored.next_run_at, expected_next)

    async def test_record_run_outcome_does_not_overwrite_mismatched_edited_slot(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        bot, created = await self._create_bot_and_routine(next_run_at=slot)

        edited = await RoutineRepository.update_owned(
            created.id,
            "u1",
            bot_id=bot.id,
            fields={"cron": "0 9 * * 1"},
            recompute_schedule=True,
        )
        assert edited is not None
        edited_next = edited.next_run_at
        self.assertIsNotNone(edited_next)
        self.assertNotEqual(edited_next, slot)

        updated, advanced = await RoutineRepository.record_run_outcome(
            created.id,
            expected_run_at=slot,
            ran_at=datetime(2026, 6, 1, 8, 2, tzinfo=UTC),
            status="completed",
            error=None,
        )

        self.assertFalse(advanced)
        assert updated is not None
        self.assertEqual(updated.next_run_at, edited_next)

        stored = await RoutineRepository.get_owned(created.id, "u1", bot_id=bot.id)
        assert stored is not None
        self.assertEqual(stored.next_run_at, edited_next)
        self.assertEqual(stored.last_run_status, "completed")

    async def test_record_run_outcome_keeps_paused_routine_unscheduled(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        bot, created = await self._create_bot_and_routine(next_run_at=slot)

        await RoutineRepository.update_owned(
            created.id,
            "u1",
            bot_id=bot.id,
            fields={"enabled": False, "next_run_at": None},
        )

        updated, advanced = await RoutineRepository.record_run_outcome(
            created.id,
            expected_run_at=slot,
            ran_at=datetime(2026, 6, 1, 8, 2, tzinfo=UTC),
            status="completed",
            error=None,
        )

        self.assertFalse(advanced)
        assert updated is not None
        self.assertFalse(updated.enabled)
        self.assertIsNone(updated.next_run_at)

        stored = await RoutineRepository.get_owned(created.id, "u1", bot_id=bot.id)
        assert stored is not None
        self.assertIsNone(stored.next_run_at)
