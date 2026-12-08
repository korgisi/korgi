"""Unit tests for bot routines: schedule calculation, agent tool, runner, and REST API."""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from sqlalchemy.ext.asyncio import create_async_engine
from test_api_app import make_settings

from evals.harness.routine_fakes import ScenarioRoutineStore
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.background.routines import defer_enabled_routines, run_routine
from src.deps import RunDeps
from src.domain.routine.models import (
    DueRoutine,
    InvalidCronError,
    InvalidTimezoneError,
)
from src.domain.routine.schedule import (
    compute_next_run_at,
    normalize_cron,
    normalize_timezone,
)
from src.runs.models import ThreadBusy
from src.tools.routines import RoutineError, RoutineSuccess, routine
from src.workflow.routine_run import run_routine_occurrence


def _make_ctx(
    *,
    bot_id: str | None = "bot-1",
    user_id: str | None = "user-1",
    thread_id: str = "chat-1",
    incognito: bool = False,
    timezone: str | None = "UTC",
    event_queue: asyncio.Queue[str | None] | None = None,
    run_id: str = "run-1",
    tool_call_id: str = "call-1",
) -> SimpleNamespace:
    deps = RunDeps(
        thread_id=thread_id,
        resource_id=user_id,
        bot_id=bot_id,
        incognito=incognito,
        timezone=timezone,
        event_queue=event_queue,
        run_id=run_id,
    )
    return SimpleNamespace(deps=deps, tool_call_id=tool_call_id)


class TestRoutineSchedule(unittest.TestCase):
    def test_normalize_cron_accepts_five_fields_and_collapses_spaces(self) -> None:
        self.assertEqual(normalize_cron("  0   8 * * 1-5  "), "0 8 * * 1-5")

    def test_normalize_cron_rejects_six_fields_or_garbage(self) -> None:
        with self.assertRaises(InvalidCronError):
            normalize_cron("0 0 8 * * 1-5")
        with self.assertRaises(InvalidCronError):
            normalize_cron("not a cron")

    def test_normalize_timezone_defaults_to_utc_and_rejects_invalid(self) -> None:
        self.assertEqual(normalize_timezone(None), "UTC")
        self.assertEqual(normalize_timezone("   "), "UTC")
        self.assertEqual(normalize_timezone("Europe/London"), "Europe/London")
        with self.assertRaises(InvalidTimezoneError):
            normalize_timezone("Mars/Phobos")

    def test_compute_next_run_at_respects_timezone(self) -> None:
        base = datetime(2026, 6, 1, 6, 0, tzinfo=UTC)  # Monday 06:00 UTC = 07:00 BST
        nxt = compute_next_run_at("0 8 * * 1-5", "Europe/London", after=base)
        self.assertEqual(nxt, datetime(2026, 6, 1, 7, 0, tzinfo=UTC))

    def test_compute_next_run_at_rejects_sub_five_minute_cadence(self) -> None:
        base = datetime(2026, 6, 1, 12, 1, tzinfo=UTC)
        with self.assertRaises(InvalidCronError):
            compute_next_run_at("* * * * *", "UTC", after=base)
        with self.assertRaises(InvalidCronError):
            compute_next_run_at("*/2 * * * *", "UTC", after=base)
        # Non-adjacent first two ticks (12:10 -> 13:00), followed by 13:00 -> 13:01 (1 min gap).
        with self.assertRaises(InvalidCronError):
            compute_next_run_at("0,1,10 * * * *", "UTC", after=base)
        nxt = compute_next_run_at("*/5 * * * *", "UTC", after=base)
        self.assertEqual(nxt, datetime(2026, 6, 1, 12, 5, tzinfo=UTC))


class TestRoutineTool(unittest.IsolatedAsyncioTestCase):
    async def test_guards_reject_incognito_and_non_bot_chats(self) -> None:
        res_incognito = await routine(
            _make_ctx(incognito=True),
            action="list",  # type: ignore[arg-type]
        )
        self.assertIsInstance(res_incognito, RoutineError)
        assert isinstance(res_incognito, RoutineError)
        self.assertEqual(res_incognito.error, "routine_disabled_in_incognito")

        res_regular = await routine(
            _make_ctx(bot_id=None),
            action="list",  # type: ignore[arg-type]
        )
        self.assertIsInstance(res_regular, RoutineError)
        assert isinstance(res_regular, RoutineError)
        self.assertEqual(res_regular.error, "routine_requires_bot")

    async def test_full_tool_lifecycle_uses_canonical_chat_and_emits_events(
        self,
    ) -> None:
        store = ScenarioRoutineStore()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        defer_mock = AsyncMock(return_value=True)
        # Simulate a handoff turn where thread_id differs from the bot's canonical chat.
        ctx = _make_ctx(
            thread_id="other-chat-handoff",
            event_queue=queue,
            timezone="Europe/London",
        )

        with (
            patch("src.tools.routines.RoutineRepository", store),
            patch(
                "src.tools.routines.BotRepository.get_with_chat_state",
                new=AsyncMock(
                    return_value=SimpleNamespace(chat_id="canonical-bot-chat")
                ),
            ),
            patch("src.tools.routines.try_defer_routine", defer_mock),
            patch("src.tools.routines.publish_bot_updated") as pub_mock,
        ):
            created = await routine(
                ctx,  # type: ignore[arg-type]
                action="create",
                title="Morning briefing",
                instruction="Summarize overnight updates.",
                cron="0 8 * * 1-5",
            )
            self.assertIsInstance(created, RoutineSuccess)
            assert isinstance(created, RoutineSuccess) and created.routine is not None
            rid = created.routine.id
            self.assertEqual(store.rows[0].chat_id, "canonical-bot-chat")
            self.assertEqual(created.routine.timezone, "Europe/London")
            self.assertTrue(created.routine.enabled)
            self.assertIsNotNone(created.routine.next_run_at)
            self.assertEqual(defer_mock.await_count, 1)

            paused = await routine(
                ctx,
                action="pause",
                routine_id=rid,  # type: ignore[arg-type]
            )
            self.assertIsInstance(paused, RoutineSuccess)
            assert isinstance(paused, RoutineSuccess) and paused.routine is not None
            self.assertFalse(paused.routine.enabled)
            self.assertIsNone(paused.routine.next_run_at)

            resumed = await routine(
                ctx,
                action="resume",
                routine_id=rid,  # type: ignore[arg-type]
            )
            self.assertIsInstance(resumed, RoutineSuccess)
            assert isinstance(resumed, RoutineSuccess) and resumed.routine is not None
            self.assertTrue(resumed.routine.enabled)
            self.assertIsNotNone(resumed.routine.next_run_at)
            self.assertEqual(defer_mock.await_count, 2)

            updated = await routine(
                ctx,  # type: ignore[arg-type]
                action="update",
                routine_id=rid,
                title="Weekday briefing",
                cron="30 8 * * 1-5",
            )
            self.assertIsInstance(updated, RoutineSuccess)
            assert isinstance(updated, RoutineSuccess) and updated.routine is not None
            self.assertEqual(updated.routine.title, "Weekday briefing")
            self.assertEqual(updated.routine.cron, "30 8 * * 1-5")

            deleted = await routine(
                ctx,
                action="delete",
                routine_id=rid,  # type: ignore[arg-type]
            )
            self.assertIsInstance(deleted, RoutineSuccess)
            assert isinstance(deleted, RoutineSuccess)
            self.assertEqual(deleted.deleted_id, rid)
            self.assertEqual(pub_mock.call_count, 5)

        emitted: list[dict] = []
        while not queue.empty():
            raw = queue.get_nowait()
            if raw:
                emitted.append(json.loads(raw))
        self.assertEqual(
            [e["data"]["action"] for e in emitted],
            ["create", "pause", "resume", "update", "delete"],
        )
        self.assertTrue(all(e["type"] == "data-routine" for e in emitted))

    async def test_rejected_schedule_update_preserves_fake_store_fields(self) -> None:
        store = ScenarioRoutineStore(
            initial=[
                {
                    "id": "r-1",
                    "bot_id": "bot-1",
                    "user_id": "user-1",
                    "title": "Original title",
                    "cron": "0 8 * * 1-5",
                    "timezone": "UTC",
                }
            ]
        )
        ctx = _make_ctx(thread_id="chat-1")
        with patch("src.tools.routines.RoutineRepository", store):
            res = await routine(
                ctx,  # type: ignore[arg-type]
                action="update",
                routine_id="r-1",
                title="Mutated title",
                cron="* * * * *",
            )
        self.assertIsInstance(res, RoutineError)
        assert isinstance(res, RoutineError)
        self.assertEqual(res.error, "invalid_cron")
        self.assertEqual(store.rows[0].title, "Original title")
        self.assertEqual(store.rows[0].cron, "0 8 * * 1-5")


class TestRoutineBackgroundRunner(unittest.IsolatedAsyncioTestCase):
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

    async def test_failed_occurrence_still_advances_and_requeues_next_tick(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        next_slot = datetime(2026, 6, 2, 8, 0, tzinfo=UTC)
        updated_row = SimpleNamespace(id="r-1", enabled=True, next_run_at=next_slot)
        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})

        with (
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(side_effect=RuntimeError("provider 503")),
            ),
            patch(
                "src.background.routines._notify_failure", new=AsyncMock()
            ) as notify_mock,
            patch(
                "src.background.routines.RoutineRepository.record_run_outcome",
                new=AsyncMock(return_value=(updated_row, True)),
            ) as record_mock,
            patch(
                "src.background.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ) as defer_mock,
            patch("src.background.routines.publish_bot_updated"),
        ):
            await run_routine(context, "r-1", slot.isoformat())

        notify_mock.assert_awaited_once()
        record_mock.assert_awaited_once()
        self.assertEqual(record_mock.await_args.kwargs["status"], "failed")
        self.assertEqual(record_mock.await_args.kwargs["expected_run_at"], slot)
        defer_mock.assert_awaited_once_with(
            "r-1", expected_run_at=next_slot, schedule_at=next_slot
        )

    async def test_edited_schedule_during_run_is_not_requeued_by_old_occurrence(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        edited_slot = datetime(2026, 6, 8, 9, 0, tzinfo=UTC)
        updated_row = SimpleNamespace(id="r-1", enabled=True, next_run_at=edited_slot)
        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})

        with (
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(return_value={"status": "completed", "error": None}),
            ),
            patch(
                "src.background.routines.RoutineRepository.record_run_outcome",
                new=AsyncMock(return_value=(updated_row, False)),
            ),
            patch(
                "src.background.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ) as defer_mock,
            patch("src.background.routines.publish_bot_updated"),
        ):
            await run_routine(context, "r-1", slot.isoformat())

        defer_mock.assert_not_awaited()

    async def test_stale_slot_is_ignored(self) -> None:
        current_slot = datetime(2026, 6, 2, 8, 0, tzinfo=UTC)
        stale_slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(current_slot)
        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})

        with (
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(),
            ) as run_mock,
        ):
            await run_routine(context, "r-1", stale_slot.isoformat())

        run_mock.assert_not_awaited()

    async def test_busy_chat_retries_shortly_before_next_tick(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        frozen_now = datetime(2026, 6, 1, 8, 0, 10, tzinfo=UTC)
        due = self._due_routine(slot)
        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})
        fake_dt = MagicMock(wraps=datetime)
        fake_dt.now.return_value = frozen_now

        with (
            patch("src.background.routines.datetime", fake_dt),
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(side_effect=ThreadBusy("active-run")),
            ),
            patch(
                "src.background.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ) as defer_mock,
        ):
            await run_routine(context, "r-1", slot.isoformat())

        defer_mock.assert_awaited_once()
        self.assertTrue(defer_mock.await_args.kwargs["retry_busy"])

    async def test_busy_chat_expired_notifies_and_advances(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        frozen_now = datetime(2026, 6, 2, 8, 5, tzinfo=UTC)
        due = self._due_routine(slot)
        next_slot = datetime(2026, 6, 3, 8, 0, tzinfo=UTC)
        updated_row = SimpleNamespace(id="r-1", enabled=True, next_run_at=next_slot)
        context = SimpleNamespace(additional_context={"run_engine": MagicMock()})
        fake_dt = MagicMock(wraps=datetime)
        fake_dt.now.return_value = frozen_now

        with (
            patch("src.background.routines.datetime", fake_dt),
            patch(
                "src.background.routines.RoutineRepository.get_runnable",
                new=AsyncMock(return_value=due),
            ),
            patch(
                "src.background.routines.run_routine_occurrence",
                new=AsyncMock(side_effect=ThreadBusy("active-run")),
            ),
            patch(
                "src.background.routines._notify_failure", new=AsyncMock()
            ) as notify_mock,
            patch(
                "src.background.routines.RoutineRepository.record_run_outcome",
                new=AsyncMock(return_value=(updated_row, True)),
            ),
            patch(
                "src.background.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ),
            patch("src.background.routines.publish_bot_updated"),
        ):
            await run_routine(context, "r-1", slot.isoformat())

        notify_mock.assert_awaited_once_with(due, slot)

    async def test_duplicate_failed_notification_preserves_failed_status(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        with patch(
            "src.workflow.routine_run.NotificationRepository.get_kind_for_job",
            new=AsyncMock(return_value="routine_failed"),
        ):
            result = await run_routine_occurrence(due, slot, MagicMock())
        self.assertEqual(result["status"], "failed")

    async def test_existing_reply_without_notification_recovers_notification(
        self,
    ) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        engine = MagicMock()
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
                    return_value=(
                        "completed",
                        [
                            {
                                "kind": "response",
                                "parts": [{"part_kind": "text", "content": "Done"}],
                            }
                        ],
                    )
                ),
            ),
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
            patch("src.workflow.routine_run.publish_chat_updated"),
            patch("src.workflow.routine_run.publish_bot_updated"),
        ):
            result = await run_routine_occurrence(due, slot, engine)

        engine.start.assert_not_awaited()
        notify_mock.assert_awaited_once()
        self.assertEqual(result["status"], "completed")

    async def test_defer_enabled_routines_queues_each_enabled_row(self) -> None:
        future_slot = datetime.now(UTC) + timedelta(hours=1)
        due = self._due_routine(future_slot)
        with (
            patch(
                "src.background.routines.RoutineRepository.list_enabled",
                new=AsyncMock(return_value=[due]),
            ),
            patch(
                "src.background.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ) as defer_mock,
        ):
            queued = await defer_enabled_routines()
        self.assertEqual(queued, 1)
        defer_mock.assert_awaited_once_with(
            "r-1", expected_run_at=future_slot, schedule_at=future_slot
        )


class TestRoutinesApiRoutes(unittest.IsolatedAsyncioTestCase):
    async def test_routines_http_crud_patch_and_pause_resume(self) -> None:
        store = ScenarioRoutineStore()
        app = create_app(
            make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
        )
        app.dependency_overrides[require_user] = lambda: CurrentUser("user-1")
        bot_state = SimpleNamespace(chat_id="chat-1")

        with (
            patch(
                "src.api.services.routines.BotRepository.get_with_chat_state",
                new=AsyncMock(return_value=bot_state),
            ),
            patch("src.api.services.routines.RoutineRepository", store),
            patch(
                "src.api.services.routines.try_defer_routine",
                new=AsyncMock(return_value=True),
            ),
            patch("src.api.services.routines.publish_bot_updated"),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                create_resp = await client.post(
                    "/api/v1/bots/bot-1/routines",
                    json={
                        "title": "Weekly summary",
                        "instruction": "Summarize the week.",
                        "cron": "0 9 * * 1",
                        "timezone": "UTC",
                    },
                )
                self.assertEqual(create_resp.status_code, 201)
                created = create_resp.json()
                self.assertEqual(created["title"], "Weekly summary")
                self.assertTrue(created["enabled"])
                self.assertIsNotNone(created["nextRunAt"])
                rid = created["id"]

                list_resp = await client.get("/api/v1/bots/bot-1/routines")
                self.assertEqual(list_resp.status_code, 200)
                self.assertEqual(len(list_resp.json()), 1)

                # PATCH schedule and verify omitted fields remain unchanged.
                patch_resp = await client.patch(
                    f"/api/v1/bots/bot-1/routines/{rid}",
                    json={"cron": "30 8 * * 1-5", "timezone": "Europe/London"},
                )
                self.assertEqual(patch_resp.status_code, 200)
                patched = patch_resp.json()
                self.assertEqual(patched["title"], "Weekly summary")
                self.assertEqual(patched["instruction"], "Summarize the week.")
                self.assertEqual(patched["cron"], "30 8 * * 1-5")
                self.assertEqual(patched["timezone"], "Europe/London")
                self.assertEqual(store.rows[0].cron, "30 8 * * 1-5")
                self.assertEqual(store.rows[0].timezone, "Europe/London")

                # Explicit null for non-nullable field returns 400 validation_error.
                null_patch = await client.patch(
                    f"/api/v1/bots/bot-1/routines/{rid}",
                    json={"title": None},
                )
                self.assertEqual(null_patch.status_code, 400)
                self.assertEqual(null_patch.json()["error"]["code"], "validation_error")

                pause_resp = await client.post(
                    f"/api/v1/bots/bot-1/routines/{rid}/pause"
                )
                self.assertEqual(pause_resp.status_code, 200)
                self.assertFalse(pause_resp.json()["enabled"])
                self.assertIsNone(pause_resp.json()["nextRunAt"])

                resume_resp = await client.post(
                    f"/api/v1/bots/bot-1/routines/{rid}/resume"
                )
                self.assertEqual(resume_resp.status_code, 200)
                self.assertTrue(resume_resp.json()["enabled"])
                self.assertIsNotNone(resume_resp.json()["nextRunAt"])

                bad_cron = await client.post(
                    "/api/v1/bots/bot-1/routines",
                    json={
                        "title": "Too fast",
                        "instruction": "Ping.",
                        "cron": "* * * * *",
                        "timezone": "UTC",
                    },
                )
                self.assertEqual(bad_cron.status_code, 400)
                self.assertEqual(bad_cron.json()["error"]["code"], "validation_error")

                del_resp = await client.delete(f"/api/v1/bots/bot-1/routines/{rid}")
                self.assertEqual(del_resp.status_code, 200)
                self.assertTrue(del_resp.json()["ok"])


if __name__ == "__main__":
    unittest.main()
