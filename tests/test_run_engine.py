"""The in-process run engine: registry, admission, output fan-out, stop and
restarts."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.core.chat_model import DEFAULT_CHAT_MODEL_ID
from src.runs import admission as admission_mod
from src.runs import engine as engine_mod
from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage


def _job(run_id: str = "m1", **overrides) -> RunJob:
    data = {
        "id": run_id,
        "chat_id": "th1",
        "user_id": "r1",
        "messages": [],
    }
    data.update(overrides)
    return RunJob(**data)


def _chat(
    user_id: str = "r1",
    *,
    is_incognito: bool = False,
    model_id="~x/stored",
    bot_id: str | None = None,
):
    return SimpleNamespace(
        id="th1",
        user_id=user_id,
        is_incognito=is_incognito,
        model_id=model_id,
        bot_id=bot_id,
    )


async def collect(run) -> list[str | None]:
    return [chunk async for chunk in run.broadcaster.subscribe()]


class EngineCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.source_kwargs: list[dict] = []
        self.stored: set[str] = set()
        self.titles: list[dict] = []
        self.pushes: list[dict] = []
        self.input_pushes: list[dict] = []
        self.statuses: list[tuple] = []
        self.updated: list[tuple] = []
        self.chat = _chat()
        self.release = asyncio.Event()
        self.block = False

        async def message_exists(msg_id):
            return msg_id in self.stored

        def fake_source(**kwargs):
            self.source_kwargs.append(kwargs)

            async def gen():
                yield '{"type":"start"}'
                if self.block:
                    await self.release.wait()
                yield "[DONE]"

            return gen()

        async def push_reply_ready(**kwargs):
            self.pushes.append(kwargs)
            return 1

        async def push_input_needed(**kwargs):
            self.input_pushes.append(kwargs)
            return 1

        self.run_status = "completed"
        self.queued: dict[str, SimpleNamespace] = {}

        async def get_by_id(msg_id):
            if msg_id in self.queued:
                return self.queued[msg_id]
            return None

        async def enqueue(record):
            if record.id in self.queued:
                return self.queued[record.id], False
            row = SimpleNamespace(
                id=record.id,
                chat_id=record.chat_id,
                user_id=record.user_id,
                run_id=record.run_id,
                queue_mode=record.mode,
                queue_status="queued",
                content=record.content,
            )
            self.queued[record.id] = row
            return row, True

        async def claim_next_queued(chat_id):
            for msg_id, row in list(self.queued.items()):
                if row.chat_id == chat_id and row.queue_status == "queued":
                    row.queue_status = "starting"
                    return row
            return None

        patches = [
            patch.object(engine_mod, "push_reply_ready", push_reply_ready),
            patch.object(engine_mod, "push_input_needed", push_input_needed),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_status",
                AsyncMock(side_effect=lambda _id: self.run_status),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "get_waiting_for_chat",
                AsyncMock(return_value=None),
            ),
            patch.object(
                engine_mod.ChatRunRepository,
                "has_non_terminal_run",
                AsyncMock(return_value=True),
            ),
            patch.object(
                engine_mod,
                "publish_run_status",
                lambda *args: self.statuses.append(args),
            ),
            patch.object(
                engine_mod,
                "publish_chat_updated",
                lambda *args: self.updated.append(args),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "message_exists",
                AsyncMock(side_effect=message_exists),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "get_by_id",
                AsyncMock(side_effect=get_by_id),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "enqueue",
                AsyncMock(side_effect=enqueue),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "claim_next_queued",
                AsyncMock(side_effect=claim_next_queued),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "reset_starting_to_queued",
                AsyncMock(return_value=0),
            ),
            patch.object(
                engine_mod.MessageRepository,
                "list_queued_chat_ids",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                engine_mod,
                "prepare_user_prompt",
                AsyncMock(return_value="hi"),
            ),
            patch.object(
                admission_mod.ChatRepository,
                "get_chat",
                AsyncMock(side_effect=lambda _: self.chat),
            ),
            patch.object(
                admission_mod.ChatRepository,
                "create_if_missing",
                AsyncMock(side_effect=lambda **_: (self.chat, False)),
            ),
            patch.object(admission_mod.ChatRepository, "set_model", AsyncMock()),
            patch.object(
                admission_mod,
                "defer_chat_title",
                AsyncMock(side_effect=lambda **kw: self.titles.append(kw)),
            ),
            patch.object(
                admission_mod, "claim_uploads", AsyncMock(side_effect=lambda m, *_: m)
            ),
            patch.object(admission_mod, "process_attachments", AsyncMock(return_value=[])),
            patch.object(admission_mod, "extract_last_user_message", return_value="hi"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.engine = RunEngine(source=fake_source)

    async def run_to_end(self, job: RunJob):
        result = await self.engine.start(job)
        self.assertEqual(result.kind, "started")
        await result.run.finished.wait()
        return result.run


class TestRunLifecycle(EngineCase):
    async def test_streams_the_run_and_hands_the_chat_back(self) -> None:
        run = await self.run_to_end(
            _job("m1", timezone="Europe/Ljubljana", model_id="~x/model")
        )
        self.assertEqual(await collect(run), ['{"type":"start"}', "[DONE]"])
        self.assertEqual(run.outcome.status, "completed")
        self.assertIsNone(self.engine.active_for_chat("th1"))
        self.assertIsNone(self.engine.get("m1"))
        kwargs = self.source_kwargs[-1]
        self.assertEqual(kwargs["stream_id"], "m1")
        self.assertEqual(kwargs["timezone"], "Europe/Ljubljana")
        self.assertEqual(kwargs["trigger"], "user")
        self.assertEqual(kwargs["chat_model"], "openrouter:~x/model")
        self.assertIs(kwargs["abort_event"], run.abort_event)

    async def test_announces_status_and_chat_update(self) -> None:
        await self.run_to_end(_job("m1"))
        self.assertEqual(
            self.statuses,
            [("r1", "th1", "m1", "running"), ("r1", "th1", "m1", "completed")],
        )
        self.assertEqual(self.updated, [("r1", "th1")])

    async def test_one_active_run_per_chat(self) -> None:
        self.block = True
        first = await self.engine.start(_job("m1"))
        self.assertEqual(first.kind, "started")
        self.assertIs(self.engine.active_for_chat("th1"), first.run)
        self.assertIsNone(self.engine.active_for_chat("th1", "other"))
        self.assertIs(self.engine.active_for_chat("th1", "m1"), first.run)

        same = await self.engine.start(_job("m1"))
        scheduled_busy = await self.engine.start(
            _job("sched-1", kind="scheduled_job")
        )
        queued = await self.engine.start(_job("m2", mode="queue"))
        self.assertEqual((same.kind, same.run), ("attached", first.run))
        self.assertEqual((scheduled_busy.kind, scheduled_busy.run), ("busy", first.run))
        self.assertEqual((queued.kind, queued.run, queued.queued_message_id), ("queued", first.run, "m2"))
        self.assertEqual(len(self.source_kwargs), 1)

        self.release.set()
        await first.run.finished.wait()
        # `m2` was queued with `mode="queue"`, so it starts automatically right after `m1`.
        next_run = self.engine.active_for_chat("th1")
        if next_run is not None:
            self.assertEqual(next_run.id, "m2")
            await next_run.finished.wait()
        self.assertEqual([kw["stream_id"] for kw in self.source_kwargs], ["m1", "m2"])

    async def test_concurrent_starts_claim_the_chat_once(self) -> None:
        self.block = True
        results = await asyncio.gather(
            self.engine.start(_job("m1")), self.engine.start(_job("m2"))
        )
        self.assertEqual(sorted(r.kind for r in results), ["queued", "started"])
        self.release.set()
        for r in results:
            if r.kind == "started":
                await r.run.finished.wait()
        follow = self.engine.active_for_chat("th1")
        if follow is not None:
            await follow.finished.wait()

    async def test_other_chats_run_side_by_side(self) -> None:
        self.block = True
        a = await self.engine.start(_job("m1", chat_id="a"))
        b = await self.engine.start(_job("m2", chat_id="b"))
        self.assertEqual((a.kind, b.kind), ("started", "started"))
        self.release.set()
        await asyncio.gather(a.run.finished.wait(), b.run.finished.wait())

    async def test_a_resubmitted_message_is_a_duplicate(self) -> None:
        self.stored.add("m1")
        result = await self.engine.start(_job("m1"))
        self.assertEqual(result.kind, "duplicate")
        self.assertEqual(self.source_kwargs, [])
        self.assertIsNone(self.engine.active_for_chat("th1"))

    async def test_a_stored_assistant_message_is_a_duplicate(self) -> None:
        self.stored.add("a1")
        result = await self.engine.start(_job("m1", assistant_message_id="a1"))
        self.assertEqual(result.kind, "duplicate")

    async def test_failure_ends_the_stream_with_an_error(self) -> None:
        def broken(**_):
            raise RuntimeError("boom")

        self.engine = RunEngine(source=broken)
        with self.assertLogs("src.runs.engine", level="ERROR"):
            run = await self.run_to_end(_job("m1"))
        chunks = await collect(run)
        self.assertEqual(json.loads(chunks[0])["type"], "error")
        self.assertEqual(chunks[-1], "[DONE]")
        self.assertEqual(run.outcome.status, "failed")
        self.assertIsNone(self.engine.active_for_chat("th1"))

    async def test_stream_that_ends_without_done_is_terminated(self) -> None:
        async def endless_less(**_):
            yield '{"type":"start"}'

        self.engine = RunEngine(source=endless_less)
        run = await self.run_to_end(_job("m1"))
        self.assertEqual((await collect(run))[-1], "[DONE]")


class TestAdmission(EngineCase):
    async def test_reply_push_only_when_no_client_watched(self) -> None:
        await self.run_to_end(_job("m1"))
        self.assertEqual(
            self.pushes, [{"user_id": "r1", "chat_id": "th1", "run_id": "m1"}]
        )

        self.pushes.clear()
        self.block = True
        result = await self.engine.start(_job("m2"))
        watcher = asyncio.create_task(collect(result.run))
        await asyncio.sleep(0.01)
        self.release.set()
        await result.run.finished.wait()
        await watcher
        self.assertEqual(self.pushes, [])

    async def test_no_reply_push_for_scheduled_or_incognito_runs(self) -> None:
        await self.run_to_end(_job("m1", kind="scheduled_job"))
        await self.run_to_end(_job("m2", is_incognito=True))
        self.chat = _chat(is_incognito=True)
        await self.run_to_end(_job("m3"))
        self.assertEqual(self.pushes, [])

    async def test_input_needed_push_when_waiting_with_pending_request(self) -> None:
        self.run_status = "waiting_input"
        pending = [
            SimpleNamespace(
                id="req-1",
                kind="question",
                tool_name="question",
                payload={"questions": [{"question": "Which option?"}]},
            )
        ]
        with patch.object(
            engine_mod.RunRequestRepository,
            "list_pending",
            AsyncMock(return_value=pending),
        ):
            await self.run_to_end(_job("m1"))
            self.assertEqual(
                self.input_pushes,
                [
                    {
                        "user_id": "r1",
                        "chat_id": "th1",
                        "run_id": "m1",
                        "request_id": "req-1",
                        "body": "Which option?",
                    }
                ],
            )
            self.assertEqual(self.pushes, [])

            # Incognito chats never push.
            self.input_pushes.clear()
            await self.run_to_end(_job("m2", is_incognito=True))
            self.assertEqual(self.input_pushes, [])

        # Already-answered runs with no remaining pending requests skip the push.
        with patch.object(
            engine_mod.RunRequestRepository,
            "list_pending",
            AsyncMock(return_value=[]),
        ):
            await self.run_to_end(_job("m3"))
            self.assertEqual(self.input_pushes, [])

    async def test_any_model_id_is_accepted(self) -> None:
        await self.run_to_end(_job("m1", model_id=" ~vendor/any-model "))
        self.assertEqual(
            self.source_kwargs[-1]["chat_model"], "openrouter:~vendor/any-model"
        )
        admission_mod.ChatRepository.set_model.assert_awaited_once_with(
            "th1", "~vendor/any-model"
        )

    async def test_omitted_model_falls_back_to_the_default(self) -> None:
        self.chat = _chat(model_id=None)
        await self.run_to_end(_job("m1"))
        self.assertEqual(
            self.source_kwargs[-1]["chat_model"],
            f"openrouter:{DEFAULT_CHAT_MODEL_ID}",
        )

    async def test_omitted_model_uses_bot_default_model_when_chat_not_overridden(
        self,
    ) -> None:
        self.chat = _chat(model_id=None, bot_id="bot-1")
        bot = SimpleNamespace(
            id="bot-1",
            user_id="r1",
            name="Coder",
            persona="Write clean code.",
            default_model_id="~vendor/bot-model",
        )
        with patch.object(
            admission_mod.BotRepository,
            "get_owned",
            AsyncMock(return_value=bot),
        ):
            await self.run_to_end(_job("m1", bot_id="bot-1"))
        self.assertEqual(
            self.source_kwargs[-1]["chat_model"], "openrouter:~vendor/bot-model"
        )
        self.assertEqual(self.source_kwargs[-1]["bot_id"], "bot-1")
        self.assertEqual(self.source_kwargs[-1]["bot_name"], "Coder")
        admission_mod.ChatRepository.set_model.assert_not_awaited()

    async def test_scheduled_run_uses_stored_model_and_chat_incognito(self) -> None:
        self.chat = _chat(is_incognito=True)
        await self.run_to_end(_job("m1", kind="scheduled_job"))
        kwargs = self.source_kwargs[-1]
        self.assertTrue(kwargs["incognito"])
        self.assertEqual(kwargs["trigger"], "scheduled")
        self.assertEqual(kwargs["chat_model"], "openrouter:~x/stored")
        admission_mod.ChatRepository.create_if_missing.assert_not_awaited()

    async def test_scheduled_run_without_stored_model_uses_the_default(self) -> None:
        self.chat = _chat(model_id=None)
        await self.run_to_end(_job("m1", kind="scheduled_job"))
        self.assertEqual(
            self.source_kwargs[-1]["chat_model"],
            f"openrouter:{DEFAULT_CHAT_MODEL_ID}",
        )

    async def test_request_marking_incognito_wins_over_chat_row(self) -> None:
        await self.run_to_end(_job("m1", is_incognito=True))
        self.assertTrue(self.source_kwargs[-1]["incognito"])

    async def test_new_chat_gets_title_unless_incognito(self) -> None:
        admission_mod.ChatRepository.create_if_missing.side_effect = lambda **_: (
            self.chat,
            True,
        )
        await self.run_to_end(
            _job(
                "m1",
                user_message=UserMessage(
                    parts=[{"type": "text", "text": "Plan a trip"}]
                ),
            )
        )
        self.assertEqual(
            self.titles, [{"chat_id": "th1", "user_id": "r1", "text": "Plan a trip"}]
        )
        admission_mod.ChatRepository.set_model.assert_not_awaited()

        self.titles.clear()
        self.chat = _chat(is_incognito=True)
        await self.run_to_end(_job("m2"))
        self.assertEqual(self.titles, [])

    async def test_existing_chat_gets_new_model(self) -> None:
        await self.run_to_end(_job("m1", model_id="~x/model"))
        admission_mod.ChatRepository.set_model.assert_awaited_once_with(
            "th1", "~x/model"
        )
        self.assertEqual(self.titles, [])

    async def test_unknown_or_foreign_chat_is_rejected(self) -> None:
        for chat in (None, _chat("someone-else")):
            self.chat = chat
            run = await self.run_to_end(_job("m1", kind="scheduled_job"))
            self.assertEqual(run.outcome.status, "rejected")
            chunks = await collect(run)
            self.assertEqual(json.loads(chunks[0])["errorText"], "Chat not found")
            self.assertEqual(chunks[-1], "[DONE]")
        self.assertEqual(self.source_kwargs, [])
        self.assertEqual(self.statuses, [])

    async def test_unclaimable_upload_is_rejected(self) -> None:
        admission_mod.claim_uploads.side_effect = admission_mod.AttachmentNotAllowed(
            "uploads/x"
        )
        run = await self.run_to_end(_job("m1"))
        self.assertEqual(run.outcome.reason, "attachment_not_found")
        self.assertEqual(self.source_kwargs, [])

    async def test_attachment_failure_is_rejected(self) -> None:
        admission_mod.process_attachments.side_effect = RuntimeError("s3 down")
        with self.assertLogs("src.runs.admission", level="ERROR"):
            run = await self.run_to_end(_job("m1"))
        self.assertEqual(run.outcome.reason, "attachment_failed")

    async def test_user_message_parts_reach_the_run(self) -> None:
        parts = [{"type": "text", "text": "hi"}]
        await self.run_to_end(_job("m1", user_message=UserMessage(parts=parts)))
        kwargs = self.source_kwargs[-1]
        self.assertEqual(kwargs["user_message_parts"], parts)
        self.assertEqual(kwargs["user_message_role"], "user")
        self.assertEqual(kwargs["prompt"], "hi")
        self.assertEqual(kwargs["user_id"], "r1")


class TestStopAndShutdown(EngineCase):
    async def test_stop_sets_the_runs_abort_event(self) -> None:
        self.block = True
        result = await self.engine.start(_job("m1"))
        self.assertFalse(self.engine.stop("m1", "someone-else"))
        self.assertFalse(self.engine.stop("nope", "r1"))
        self.assertFalse(result.run.abort_event.is_set())
        self.assertTrue(self.engine.stop("m1", "r1"))
        self.assertTrue(result.run.abort_event.is_set())
        self.release.set()
        await result.run.finished.wait()
        self.assertFalse(self.engine.stop("m1", "r1"))

    async def test_shutdown_cancels_runs_and_flags_the_interruption(self) -> None:
        self.block = True
        result = await self.engine.start(_job("m1"))
        await asyncio.sleep(0.01)
        await self.engine.shutdown()
        self.assertTrue(result.run.finished.is_set())
        self.assertTrue(self.source_kwargs[-1]["interrupt_event"].is_set())
        self.assertEqual((await collect(result.run))[-1], "[DONE]")
        self.assertIsNone(self.engine.active_for_chat("th1"))

    async def test_recover_marks_leftover_runs_interrupted(self) -> None:
        with patch.object(
            engine_mod.ChatRunRepository,
            "interrupt_running",
            AsyncMock(return_value=["old"]),
        ) as interrupt:
            with self.assertLogs("src.runs.engine", level="WARNING"):
                self.assertEqual(await self.engine.recover(), ["old"])
        interrupt.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
