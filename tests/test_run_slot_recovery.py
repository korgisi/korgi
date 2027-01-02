from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.runs import engine as engine_mod
from src.runs.admission import Admitted
from src.runs.engine import INTERRUPTED_ERROR, RunEngine
from src.runs.models import ActiveRun, RunJob
from src.runs.slots import PRIORITY_INTERACTIVE
from src.workflow import runner as runner_mod


def _job(msg_id: str, chat_id: str) -> RunJob:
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
    )


async def _collect_chunks(run: ActiveRun) -> list[str]:
    out: list[str] = []
    async for chunk in run.broadcaster.subscribe():
        out.append(chunk)
    return out


class TestRunSlotRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_stop_queued_new_goal_settles_goal_to_paused(self) -> None:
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
            messages=[
                {
                    "id": "g-run-1",
                    "role": "user",
                    "parts": [{"type": "text", "text": "go"}],
                }
            ],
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
