from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from src.core.config import resolve_db_pool_sizing
from src.runs import engine as engine_mod
from src.runs.admission import Admitted
from src.runs.engine import INTERRUPTED_ERROR, RunEngine
from src.runs.models import RunJob
from src.runs.slots import (
    PRIORITY_BACKGROUND,
    PRIORITY_HANDOFF,
    PRIORITY_INTERACTIVE,
    RunSlotLimiter,
    run_priority_for_job,
)


def _job(
    msg_id: str,
    chat_id: str,
    *,
    kind: str = "chat",
    target_bot_id: str | None = None,
) -> RunJob:
    return RunJob(
        id=msg_id,
        chat_id=chat_id,
        user_id="u1",
        messages=[
            {
                "id": msg_id,
                "role": "user",
                "parts": [{"type": "text", "text": "hello"}],
            }
        ],
        kind=kind,  # type: ignore[arg-type]
        target_bot_id=target_bot_id,
    )


async def _collect_chunks(run) -> list[str]:
    out: list[str] = []
    async for chunk in run.broadcaster.subscribe():
        out.append(chunk)
    return out


class TestRunPriorityAndPoolSizing(unittest.TestCase):
    def test_run_priority_for_job(self) -> None:
        self.assertEqual(
            run_priority_for_job(_job("m1", "c1", kind="chat")),
            PRIORITY_INTERACTIVE,
        )
        self.assertEqual(
            run_priority_for_job(
                _job("m2", "c2", kind="chat", target_bot_id="bot-1")
            ),
            PRIORITY_HANDOFF,
        )
        self.assertEqual(
            run_priority_for_job(_job("m3", "c3", kind="scheduled_job")),
            PRIORITY_BACKGROUND,
        )
        self.assertEqual(
            run_priority_for_job(_job("m4", "c4", kind="goal")),
            PRIORITY_BACKGROUND,
        )

    def test_resolve_db_pool_sizing(self) -> None:
        self.assertEqual(resolve_db_pool_sizing(None, 12), (16, 16))
        self.assertEqual(resolve_db_pool_sizing(None, 5), (10, 10))
        self.assertEqual(resolve_db_pool_sizing(None, 50), (30, 30))
        self.assertEqual(resolve_db_pool_sizing(None, 0), (20, 20))
        self.assertEqual(resolve_db_pool_sizing(25, 12), (25, 25))
        self.assertEqual(resolve_db_pool_sizing(0, 12), (1, 10))


class TestRunSlotLimiter(unittest.IsolatedAsyncioTestCase):
    async def test_unlimited_mode_always_acquires(self) -> None:
        for cap in (0, None):
            limiter = RunSlotLimiter(max_concurrent=cap)
            self.assertEqual(limiter.max_concurrent, 0)
            for _ in range(20):
                self.assertTrue(limiter.try_acquire(PRIORITY_BACKGROUND))
                self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))
            limiter.release()
            self.assertEqual(limiter.in_use, 0)

    async def test_small_caps_still_allow_background_runs(self) -> None:
        one = RunSlotLimiter(max_concurrent=1, interactive_headroom=2)
        self.assertEqual(one.background_limit, 1)
        self.assertTrue(one.try_acquire(PRIORITY_BACKGROUND))
        self.assertFalse(one.try_acquire(PRIORITY_BACKGROUND))
        one.release()

        two = RunSlotLimiter(max_concurrent=2, interactive_headroom=2)
        self.assertEqual(two.background_limit, 1)
        self.assertTrue(two.try_acquire(PRIORITY_BACKGROUND))
        self.assertFalse(two.try_acquire(PRIORITY_BACKGROUND))
        self.assertTrue(two.try_acquire(PRIORITY_INTERACTIVE))
        two.release()
        two.release()

    async def test_priority_ordering_and_fifo_within_priority(self) -> None:
        limiter = RunSlotLimiter(max_concurrent=1, interactive_headroom=0)
        self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))

        order: list[str] = []
        never = asyncio.Event()

        async def waiter(name: str, priority: int) -> None:
            outcome = await limiter.acquire_wait(
                priority, abort_event=never, interrupt_event=never
            )
            self.assertEqual(outcome, "acquired")
            order.append(name)
            limiter.release()

        tasks = [
            asyncio.create_task(waiter("bg-1", PRIORITY_BACKGROUND)),
            asyncio.create_task(waiter("handoff-1", PRIORITY_HANDOFF)),
            asyncio.create_task(waiter("bg-2", PRIORITY_BACKGROUND)),
            asyncio.create_task(waiter("user-1", PRIORITY_INTERACTIVE)),
            asyncio.create_task(waiter("handoff-2", PRIORITY_HANDOFF)),
            asyncio.create_task(waiter("user-2", PRIORITY_INTERACTIVE)),
        ]
        # Allow all tasks to register in the heap in exact creation order.
        await asyncio.sleep(0)
        self.assertEqual(limiter.waiting_count, 6)

        limiter.release()
        await asyncio.gather(*tasks)

        self.assertEqual(
            order,
            ["user-1", "user-2", "handoff-1", "handoff-2", "bg-1", "bg-2"],
        )
        self.assertEqual(limiter.in_use, 0)
        self.assertEqual(limiter.waiting_count, 0)

    async def test_background_headroom_reserves_slots_for_interactive(self) -> None:
        limiter = RunSlotLimiter(max_concurrent=4, interactive_headroom=2)
        self.assertEqual(limiter.background_limit, 2)

        self.assertTrue(limiter.try_acquire(PRIORITY_BACKGROUND))
        self.assertTrue(limiter.try_acquire(PRIORITY_BACKGROUND))
        self.assertFalse(limiter.try_acquire(PRIORITY_BACKGROUND))

        # Two slots remain reserved for interactive (or handoff) runs.
        self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))
        self.assertTrue(limiter.try_acquire(PRIORITY_HANDOFF))
        self.assertFalse(limiter.try_acquire(PRIORITY_INTERACTIVE))
        self.assertEqual(limiter.in_use, 4)

        for _ in range(4):
            limiter.release()
        self.assertEqual(limiter.in_use, 0)

    async def test_abort_while_waiting_does_not_leak_slot(self) -> None:
        limiter = RunSlotLimiter(max_concurrent=1, interactive_headroom=0)
        self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))

        abort_ev = asyncio.Event()
        never = asyncio.Event()

        # Pre-set abort returns immediately.
        already_aborted = asyncio.Event()
        already_aborted.set()
        self.assertEqual(
            await limiter.acquire_wait(
                PRIORITY_INTERACTIVE,
                abort_event=already_aborted,
                interrupt_event=never,
            ),
            "aborted",
        )

        # Waiter aborted while waiting wakes immediately and leaves slot free.
        task = asyncio.create_task(
            limiter.acquire_wait(
                PRIORITY_BACKGROUND, abort_event=abort_ev, interrupt_event=never
            )
        )
        await asyncio.sleep(0)
        self.assertEqual(limiter.waiting_count, 1)
        abort_ev.set()
        self.assertEqual(await task, "aborted")
        self.assertEqual(limiter.waiting_count, 0)

        limiter.release()
        self.assertEqual(limiter.in_use, 0)

        # Same-tick race: release() resolves slot_fut AND abort_ev is set before
        # acquire_wait resumes. The slot must be released back.
        self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))
        race_abort = asyncio.Event()
        race_task = asyncio.create_task(
            limiter.acquire_wait(
                PRIORITY_INTERACTIVE, abort_event=race_abort, interrupt_event=never
            )
        )
        await asyncio.sleep(0)
        limiter.release()
        race_abort.set()
        self.assertEqual(await race_task, "aborted")
        self.assertEqual(limiter.in_use, 0)

    async def test_interrupt_while_waiting_returns_interrupted_without_leak(
        self,
    ) -> None:
        limiter = RunSlotLimiter(max_concurrent=1, interactive_headroom=0)
        self.assertTrue(limiter.try_acquire(PRIORITY_INTERACTIVE))

        never = asyncio.Event()
        interrupt_ev = asyncio.Event()
        task = asyncio.create_task(
            limiter.acquire_wait(
                PRIORITY_BACKGROUND, abort_event=never, interrupt_event=interrupt_ev
            )
        )
        await asyncio.sleep(0)
        interrupt_ev.set()
        self.assertEqual(await task, "interrupted")
        self.assertEqual(limiter.waiting_count, 0)

        limiter.release()
        self.assertEqual(limiter.in_use, 0)


class TestRunEngineSlotScheduling(unittest.IsolatedAsyncioTestCase):
    async def test_interactive_turn_enters_headroom_and_preempts_background(
        self,
    ) -> None:
        started_order: list[str] = []
        started_events: dict[str, asyncio.Event] = {}
        release_events: dict[str, asyncio.Event] = {}
        already_started_flags: dict[str, bool] = {}

        def source(**kwargs):
            run_id = kwargs["stream_id"]
            already_started_flags[run_id] = bool(kwargs.get("run_already_started"))
            started_order.append(run_id)
            ev = started_events.setdefault(run_id, asyncio.Event())
            ev.set()
            gate = release_events.setdefault(run_id, asyncio.Event())

            async def gen():
                yield json.dumps({"type": "start", "messageId": f"a-{run_id}"})
                await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=3, interactive_headroom=1
        )
        # background_limit = 2, max_concurrent = 3
        start_mock = AsyncMock()
        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(engine_mod.ChatRunRepository, "start", start_mock),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="completed"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            r_bg1 = (
                await engine.start(_job("bg1", "c-bg1", kind="scheduled_job"))
            ).run
            r_bg2 = (await engine.start(_job("bg2", "c-bg2", kind="goal"))).run
            r_bg3 = (
                await engine.start(_job("bg3", "c-bg3", kind="scheduled_job"))
            ).run
            await asyncio.sleep(0.02)

            # bg1 and bg2 hold the 2 background slots; bg3 is persisted & queued.
            self.assertEqual(set(started_order), {"bg1", "bg2"})
            self.assertEqual(engine.slots.in_use, 2)
            self.assertEqual(engine.slots.waiting_count, 1)
            self.assertEqual(start_mock.await_count, 1)
            self.assertEqual(start_mock.await_args_list[0].args[0].id, "bg3")

            # An interactive user turn enters the reserved headroom slot immediately.
            r_user = (await engine.start(_job("u1", "c-u1", kind="chat"))).run
            await asyncio.sleep(0.02)
            self.assertIn("u1", started_order)
            self.assertEqual(engine.slots.in_use, 3)

            # A second interactive turn queues ahead of bg3 (and handoff ahead of bg3).
            r_handoff = (
                await engine.start(
                    _job("h1", "c-h1", kind="chat", target_bot_id="b1")
                )
            ).run
            r_user2 = (await engine.start(_job("u2", "c-u2", kind="chat"))).run
            await asyncio.sleep(0.02)
            self.assertEqual(engine.slots.waiting_count, 3)

            # Release active runs one by one and confirm dequeue priority:
            # u2 -> h1 -> bg3.
            release_events["u1"].set()
            await r_user.finished.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(started_order[-1], "u2")
            self.assertTrue(already_started_flags["u2"])

            release_events["u2"].set()
            await r_user2.finished.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(started_order[-1], "h1")
            self.assertTrue(already_started_flags["h1"])

            # Releasing bg1 drops in_use to 2 (== background_limit), so headroom
            # stays reserved for interactive/handoff turns and bg3 waits.
            release_events["bg1"].set()
            await r_bg1.finished.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(engine.slots.in_use, 2)
            self.assertEqual(engine.slots.waiting_count, 1)
            self.assertNotIn("bg3", started_order)

            # Releasing bg2 drops in_use to 1 (< background_limit), so bg3 starts.
            release_events["bg2"].set()
            await r_bg2.finished.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(started_order[-1], "bg3")
            self.assertTrue(already_started_flags["bg3"])

            release_events["bg3"].set()
            release_events["h1"].set()
            await asyncio.gather(
                r_bg3.finished.wait(),
                r_handoff.finished.wait(),
            )
            await engine.shutdown()

        # Verify queued -> running status transition on bg3's stream.
        bg3_chunks = await _collect_chunks(r_bg3)
        statuses = [
            json.loads(c)["data"]["status"]
            for c in bg3_chunks
            if c != "[DONE]" and json.loads(c).get("type") == "data-run-status"
        ]
        self.assertEqual(statuses, ["queued", "running"])

    async def test_shutdown_interrupts_queued_run_and_persists_user_message(
        self,
    ) -> None:
        gate = asyncio.Event()
        source_calls: list[str] = []

        def source(**kwargs):
            run_id = kwargs["stream_id"]
            source_calls.append(run_id)

            async def gen():
                yield json.dumps({"type": "start", "messageId": f"a-{run_id}"})
                await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=1, interactive_headroom=0
        )
        start_mock = AsyncMock()
        mark_interrupted_mock = AsyncMock(return_value=True)
        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(engine_mod.ChatRunRepository, "start", start_mock),
            patch.object(
                engine_mod.ChatRunRepository,
                "mark_interrupted",
                mark_interrupted_mock,
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="interrupted"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            r1 = (await engine.start(_job("m1", "c1"))).run
            r2 = (await engine.start(_job("m2", "c2"))).run
            await asyncio.sleep(0.02)

            self.assertEqual(source_calls, ["m1"])
            self.assertEqual(start_mock.await_count, 1)
            persisted = start_mock.await_args_list[0].args[0]
            self.assertEqual(persisted.id, "m2")
            self.assertIsNotNone(persisted.user_message)

            await engine.shutdown()
            await asyncio.gather(r1.finished.wait(), r2.finished.wait())

        self.assertEqual(source_calls, ["m1"])
        mark_interrupted_mock.assert_awaited_once_with("m2", INTERRUPTED_ERROR)

    async def test_stop_queued_new_goal_settles_goal_to_paused(self) -> None:
        from types import SimpleNamespace

        gate = asyncio.Event()
        source_calls: list[str] = []

        def source(**kwargs):
            run_id = kwargs["stream_id"]
            source_calls.append(run_id)

            async def gen():
                yield json.dumps({"type": "start", "messageId": f"a-{run_id}"})
                await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=1, interactive_headroom=0
        )
        paused_goal = SimpleNamespace(id="g1", status="paused")
        abort_unstarted_mock = AsyncMock(return_value=True)
        settle_mock = AsyncMock(return_value=(paused_goal, False))
        mark_active_mock = AsyncMock()
        goal_job = RunJob(
            id="g-run-1",
            chat_id="c-goal",
            user_id="u1",
            messages=[{"id": "g-run-1", "role": "user", "parts": [{"type": "text", "text": "go"}]}],
            kind="goal",
            goal_id="g1",
        )
        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("go", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(engine_mod.ChatRunRepository, "start", AsyncMock()),
            patch.object(
                engine_mod.ChatRunRepository, "abort_unstarted", abort_unstarted_mock
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="aborted"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "list_run_rows",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                engine_mod.GoalRepository,
                "mark_active_from_waiting",
                mark_active_mock,
            ),
            patch.object(engine_mod, "settle_goal_segment", settle_mock),
            patch.object(
                engine_mod, "serialize_goal", lambda g: {"id": g.id, "status": g.status}
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            r1 = (await engine.start(_job("m1", "c1"))).run
            r_goal = (await engine.start(goal_job)).run
            await asyncio.sleep(0.02)

            self.assertTrue(engine.stop("g-run-1", "u1"))
            await r_goal.finished.wait()
            gate.set()
            await r1.finished.wait()
            await engine.shutdown()

        self.assertEqual(source_calls, ["m1"])
        abort_unstarted_mock.assert_awaited_once_with("g-run-1")
        mark_active_mock.assert_not_awaited()
        settle_mock.assert_awaited_once_with(
            "g1",
            "g-run-1",
            run_status="aborted",
            stop_reason="user_abort",
            messages=[],
            incognito=False,
        )
        chunks = await _collect_chunks(r_goal)
        parsed = [json.loads(c) for c in chunks if c != "[DONE]"]
        goal_chunks = [p for p in parsed if p.get("type") == "data-goal"]
        self.assertEqual(len(goal_chunks), 1)
        self.assertEqual(goal_chunks[0]["data"]["status"], "paused")

    async def test_stop_queued_resumed_goal_activates_waiting_goal_then_settles(
        self,
    ) -> None:
        from types import SimpleNamespace

        from src.runs.models import ActiveRun

        gate = asyncio.Event()
        source_calls: list[str] = []
        call_order: list[str] = []

        def source(**kwargs):
            run_id = kwargs["stream_id"]
            source_calls.append(run_id)

            async def gen():
                yield json.dumps({"type": "start", "messageId": f"a-{run_id}"})
                await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=1, interactive_headroom=0
        )
        resumed_goal = SimpleNamespace(id="g2", status="active")
        paused_goal = SimpleNamespace(id="g2", status="paused")

        async def _mark_active(gid: str):
            call_order.append(f"mark_active:{gid}")
            return resumed_goal

        async def _settle(gid: str, run_id: str, **kwargs):
            call_order.append(f"settle:{gid}:{run_id}:{kwargs['run_status']}")
            return paused_goal, False

        chat_run = SimpleNamespace(
            id="g-run-2",
            chat_id="c-goal-2",
            goal_id="g2",
            bot_id=None,
            model=None,
            trigger="goal",
        )
        chat = SimpleNamespace(
            id="c-goal-2",
            user_id="u1",
            bot_id=None,
            model_id=None,
            is_incognito=False,
        )
        active_resumed = ActiveRun(
            id="g-run-2",
            chat_id="c-goal-2",
            user_id="u1",
            kind="goal",
            goal_id="g2",
        )
        active_resumed.ready.set()
        engine._register(active_resumed)

        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(
                engine_mod.ChatRunRepository,
                "abort_unstarted",
                AsyncMock(return_value=True),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="aborted"),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "list_run_rows",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                engine_mod.GoalRepository,
                "mark_active_from_waiting",
                side_effect=_mark_active,
            ),
            patch.object(engine_mod, "settle_goal_segment", side_effect=_settle),
            patch.object(
                engine_mod, "serialize_goal", lambda g: {"id": g.id, "status": g.status}
            ),
            patch.object(engine_mod, "publish_goal_updated"),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            self.assertTrue(engine.slots.try_acquire(PRIORITY_INTERACTIVE))
            drive_task = asyncio.create_task(
                engine._execute_resumed(
                    active_resumed,
                    chat_run,
                    chat,
                    timezone=None,
                    limits=None,
                )
            )
            await asyncio.sleep(0.02)
            self.assertTrue(engine.stop("g-run-2", "u1"))
            await drive_task
            engine.slots.release()
            await engine.shutdown()

        self.assertEqual(source_calls, [])
        self.assertEqual(
            call_order,
            ["mark_active:g2", "settle:g2:g-run-2:aborted"],
        )
        chunks = await _collect_chunks(active_resumed)
        parsed = [json.loads(c) for c in chunks if c != "[DONE]"]
        goal_chunks = [p for p in parsed if p.get("type") == "data-goal"]
        self.assertEqual(len(goal_chunks), 1)
        self.assertEqual(goal_chunks[0]["data"]["status"], "paused")

    async def test_preparation_failure_after_slot_acquire_marks_preinserted_run_failed(
        self,
    ) -> None:
        gate = asyncio.Event()

        def source(**kwargs):
            run_id = kwargs["stream_id"]

            async def gen():
                if run_id == "m2":
                    raise RuntimeError("history query failed")
                yield json.dumps({"type": "start", "messageId": f"a-{run_id}"})
                await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=1, interactive_headroom=0
        )
        mark_failed_mock = AsyncMock()
        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(engine_mod.ChatRunRepository, "start", AsyncMock()),
            patch.object(
                engine_mod.ChatRunRepository, "mark_failed", mark_failed_mock
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="failed"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            r1 = (await engine.start(_job("m1", "c1"))).run
            r2 = (await engine.start(_job("m2", "c2"))).run
            await asyncio.sleep(0.02)
            gate.set()
            await asyncio.gather(r1.finished.wait(), r2.finished.wait())
            await engine.shutdown()

        mark_failed_mock.assert_awaited_once_with("m2", "history query failed")
        self.assertEqual(engine.slots.in_use, 0)
        chunks = await _collect_chunks(r2)
        error_events = [
            json.loads(c)
            for c in chunks
            if c != "[DONE]" and json.loads(c).get("type") == "error"
        ]
        self.assertTrue(error_events)

    async def test_cancellation_after_slot_acquire_marks_preinserted_run_interrupted(
        self,
    ) -> None:
        gate = asyncio.Event()
        m2_entered = asyncio.Event()

        def source(**kwargs):
            run_id = kwargs["stream_id"]

            async def gen():
                if run_id == "m2":
                    m2_entered.set()
                    await gate.wait()
                else:
                    await gate.wait()
                yield json.dumps({"type": "finish", "finishReason": "stop"})
                yield "[DONE]"

            return gen()

        engine = RunEngine(
            source=source, max_concurrent_runs=1, interactive_headroom=0
        )
        mark_interrupted_mock = AsyncMock(return_value=True)
        with (
            patch.object(
                engine_mod,
                "admit_run",
                AsyncMock(return_value=Admitted("hi", "openrouter:x", False)),
            ),
            patch.object(RunEngine, "_already_ran", AsyncMock(return_value=False)),
            patch.object(engine_mod.ChatRunRepository, "start", AsyncMock()),
            patch.object(
                engine_mod.ChatRunRepository,
                "mark_interrupted",
                mark_interrupted_mock,
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(return_value="interrupted"),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(engine_mod, "push_reply_ready", AsyncMock()),
        ):
            r1 = (await engine.start(_job("m1", "c1"))).run
            r2 = (await engine.start(_job("m2", "c2"))).run
            await asyncio.sleep(0.02)
            # Free m1's slot so m2 acquires and enters source preparation.
            gate.set()
            await r1.finished.wait()
            gate.clear()
            await m2_entered.wait()
            await engine.shutdown()
            await r2.finished.wait()

        mark_interrupted_mock.assert_awaited_once_with("m2", INTERRUPTED_ERROR)
        self.assertEqual(engine.slots.in_use, 0)

    async def test_workflow_sse_source_run_already_started_skips_insert_and_excludes_self_from_history(
        self,
    ) -> None:
        from types import SimpleNamespace

        from src.workflow import runner as runner_mod

        start_mock = AsyncMock()
        history_mock = AsyncMock(return_value=[])
        save_mock = AsyncMock(return_value=[])

        async def fake_run_chat_turn(deps):
            deps.final_text_collector.append("ok")
            await deps.event_queue.put(
                json.dumps({"type": "text-delta", "id": "t1", "delta": "ok"})
            )

        with (
            patch.object(runner_mod.ChatRunRepository, "start", start_mock),
            patch.object(runner_mod.ChatRunRepository, "save", save_mock),
            patch.object(
                runner_mod.MessageRepository, "list_history_rows", history_mock
            ),
            patch.object(
                runner_mod.UserRepository,
                "get_persona",
                AsyncMock(return_value=(None, None)),
            ),
            patch.object(
                runner_mod.UserRepository,
                "get_run_settings",
                AsyncMock(
                    return_value=SimpleNamespace(
                        max_steps=None, max_cost_usd=None, timeout_seconds=None
                    )
                ),
            ),
            patch.object(
                runner_mod.UserRepository,
                "get_retrieval_model",
                AsyncMock(return_value=None),
            ),
            patch.object(
                runner_mod.UserMemoryRepository,
                "list_for_user",
                AsyncMock(return_value=[]),
            ),
            patch.object(runner_mod, "run_chat_turn", fake_run_chat_turn),
            patch.object(runner_mod, "settle_run_todos", AsyncMock(return_value=True)),
        ):
            chunks = [
                chunk
                async for chunk in runner_mod.workflow_sse_source(
                    stream_id="m-queued",
                    prompt="hello",
                    thread_id="c-queued",
                    user_id="u1",
                    user_message_parts=[{"type": "text", "text": "hello"}],
                    run_already_started=True,
                )
            ]

        start_mock.assert_not_awaited()
        history_mock.assert_awaited_once_with(
            "c-queued",
            before_message_id=None,
            exclude_run_id="m-queued",
        )
        run_status_chunks = [
            json.loads(c)
            for c in chunks
            if c != "[DONE]" and json.loads(c).get("type") == "data-run-status"
        ]
        # `running` was already emitted by RunEngine when acquiring the slot,
        # so workflow_sse_source must not emit a duplicate `running` event.
        self.assertFalse(
            any(ev["data"]["status"] == "running" for ev in run_status_chunks)
        )
        self.assertEqual(chunks[-1], "[DONE]")
