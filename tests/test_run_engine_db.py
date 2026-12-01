"""Run lifecycle against the Alembic-migrated database: the user's request and
completed steps are stored while a run is running, and a run a dead process
left behind becomes `interrupted` with them intact. Skipped without Postgres
(PGHOST); see `shared_db_case`."""

import unittest
from datetime import UTC, datetime, timedelta

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.db.models import ChatRun, Message, ScheduledJob
from src.domain.chat_run.models import RunRecord, RunStart
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.runs.engine import RunEngine
from src.workflow.run_record import build_step_records, build_user_message


def user_message(run_id: str = "run-1"):
    return build_user_message(
        message_id=run_id,
        prompt="Write a report",
        parts=[{"type": "text", "text": "Write a report"}],
    )


def steps():
    return [
        ModelResponse(parts=[ToolCallPart(tool_name="web_search", tool_call_id="c1")]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="web_search", tool_call_id="c1", content="ok")
            ]
        ),
    ]


class RunsDbCase(SharedDbTestCase):
    async def start(self, run_id: str = "run-1", chat_id: str = "c1") -> None:
        await ChatRunRepository.start(
            RunStart(
                id=run_id,
                chat_id=chat_id,
                user_id="u1",
                user_message=user_message(run_id),
            )
        )

    async def messages(self):
        async with self.Session() as session:
            return list(
                await session.scalars(
                    select(Message).order_by(Message.created_at, Message.seq)
                )
            )


class TestStoredWhileRunning(RunsDbCase):
    async def test_start_stores_the_request_with_the_run(self) -> None:
        await self.start()
        (message,) = await self.messages()
        self.assertEqual((message.id, message.role, message.seq), ("run-1", "user", 0))
        self.assertEqual(message.run_id, "run-1")
        self.assertEqual(await ChatRunRepository.get_status("run-1"), "running")
        self.assertIsNone(await ChatRunRepository.get_status("nope"))

    async def test_steps_are_stored_once_and_in_order(self) -> None:
        await self.start()
        records = build_step_records(assistant_message_id="a1", messages=steps())
        for _ in range(2):
            await ChatRunRepository.save_steps(
                "run-1", chat_id="c1", user_id="u1", messages=records
            )
        rows = await self.messages()
        self.assertEqual(
            [(m.id, m.role, m.kind, m.seq) for m in rows],
            [
                ("run-1", "user", "request", 0),
                ("a1", "assistant", "response", 1),
                ("a1:1", "assistant", "request", 2),
            ],
        )

    async def test_final_record_completes_what_the_steps_stored(self) -> None:
        await self.start()
        await ChatRunRepository.save_steps(
            "run-1",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(assistant_message_id="a1", messages=steps()),
        )
        final = [*steps(), ModelResponse(parts=[TextPart(content="Done")])]
        await ChatRunRepository.save(
            RunRecord(
                id="run-1",
                chat_id="c1",
                user_id="u1",
                status="completed",
                user_message=user_message(),
                assistant_messages=build_step_records(
                    assistant_message_id="a1", messages=final
                ),
            )
        )
        rows = await self.messages()
        self.assertEqual([m.id for m in rows], ["run-1", "a1", "a1:1", "a1:2"])
        self.assertEqual(rows[-1].content["parts"][0]["content"], "Done")
        self.assertEqual(await ChatRunRepository.get_status("run-1"), "completed")

    async def test_one_running_run_per_chat(self) -> None:
        await self.start("run-1")
        with self.assertRaises(IntegrityError):
            await self.start("run-2")


class TestRestartRecovery(RunsDbCase):
    async def test_killed_run_becomes_interrupted_with_its_steps_stored(self) -> None:
        await self.start("run-1", "c1")
        await ChatRunRepository.save_steps(
            "run-1",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(assistant_message_id="a1", messages=steps()),
        )
        # A finished run and a run waiting for the user stay as they are.
        await ChatRunRepository.start(
            RunStart(id="done", chat_id="thread-1", user_id="user-1")
        )
        await ChatRunRepository.mark_failed("done", "x")
        async with self.Session.begin() as session:
            session.add(
                ChatRun(id="waiting", chat_id="thread-1", user_id="user-1", status="waiting_input")
            )

        # The process died here; the next one starts up.
        recovered = await RunEngine().recover()

        self.assertEqual(recovered, ["run-1"])
        async with self.Session() as session:
            runs = {r.id: r for r in await session.scalars(select(ChatRun))}
        self.assertEqual(runs["run-1"].status, "interrupted")
        self.assertIsNotNone(runs["run-1"].completed_at)
        self.assertIn("restarted", runs["run-1"].error)
        self.assertEqual(runs["done"].status, "failed")
        self.assertEqual(runs["waiting"].status, "waiting_input")
        self.assertEqual(
            [m.id for m in await self.messages()], ["run-1", "a1", "a1:1"]
        )
        # The chat is free for the next run.
        await self.start("run-2", "c1")

    async def test_nothing_to_recover(self) -> None:
        self.assertEqual(await RunEngine().recover(), [])


class TestPendingFollowUps(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        when = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        async with self.Session.begin() as session:
            session.add_all(
                [
                    ScheduledJob(
                        id="s1", chat_id="c1", job_id="late", title="Late",
                        instruction="b", scheduled_for=when + timedelta(hours=1),
                    ),
                    ScheduledJob(
                        id="s2", chat_id="c1", job_id="early", title=None,
                        instruction="a", scheduled_for=when, timezone="UTC",
                    ),
                    ScheduledJob(
                        id="s3", chat_id="c1", job_id="no-instruction",
                        scheduled_for=when - timedelta(hours=2),
                    ),
                ]
            )

    async def test_lists_pending_jobs_with_their_owner_oldest_first(self) -> None:
        pending = await ScheduledJobRepository.list_pending()
        self.assertEqual([j.job_id for j in pending], ["early", "late"])
        self.assertEqual(
            (pending[0].title, pending[0].user_id), ("Scheduled follow-up", "u1")
        )
        self.assertEqual(pending[0].timezone, "UTC")

    async def test_gets_one_pending_job(self) -> None:
        job = await ScheduledJobRepository.get_pending("late")
        assert job is not None
        self.assertEqual((job.title, job.instruction), ("Late", "b"))
        self.assertIsNone(await ScheduledJobRepository.get_pending("no-instruction"))
        self.assertIsNone(await ScheduledJobRepository.get_pending("missing"))


if __name__ == "__main__":
    unittest.main()
