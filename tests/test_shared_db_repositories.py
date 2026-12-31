"""Repositories over a database migrated with Alembic.

Each test class gets a throwaway database; skipped when Postgres (PGHOST) is
unavailable.
"""

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select

from src.db.models import ChatRun, Message, ScheduledJob
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import MessageRecord, RunRecord, RunStart
from src.domain.chat_run.models import RunNotRunningError
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.message.repository import MessageRepository
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.workflow.compaction import build_summary_message
from src.workflow.history import dump_model_message
from shared_db_case import SharedDbTestCase


class RunsTestCase(SharedDbTestCase):
    def _run(self, **overrides) -> RunRecord:
        values = dict(
            id=str(uuid.uuid4()),
            chat_id="c1",
            user_id="u1",
            status="completed",
            model="openrouter:test",
            started_at=datetime.now(UTC).replace(tzinfo=None),
            usage=[{"tokens": {"input": 10, "output": 5}, "requests": 1, "costUsd": 0.01}],
            provider_cost_usd=Decimal("0.01"),
            user_message=MessageRecord(
                id=f"user-{uuid.uuid4()}",
                role="user",
                seq=0,
                content={
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "hi"}],
                },
            ),
        )
        assistant_id = f"asst-{uuid.uuid4()}"
        values["assistant_messages"] = (
            MessageRecord(
                id=assistant_id,
                role="assistant",
                seq=1,
                content={
                    "kind": "response",
                    "parts": [
                        {
                            "part_kind": "tool-call",
                            "tool_name": "t",
                            "args": {},
                            "tool_call_id": "c1",
                        }
                    ],
                },
            ),
            MessageRecord(
                id=f"{assistant_id}:1",
                role="assistant",
                seq=2,
                content={
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "tool-return",
                            "tool_name": "t",
                            "content": "ok",
                            "tool_call_id": "c1",
                        }
                    ],
                },
            ),
            MessageRecord(
                id=f"{assistant_id}:2",
                role="assistant",
                seq=3,
                content={
                    "kind": "response",
                    "parts": [{"part_kind": "text", "content": "hello"}],
                },
            ),
        )
        values.update(overrides)
        return RunRecord(**values)

    async def _start(self, run: RunRecord) -> None:
        await ChatRunRepository.start(
            RunStart(
                id=run.id,
                chat_id=run.chat_id,
                user_id=run.user_id,
                model=run.model,
                started_at=run.started_at,
                trigger=run.trigger,
            )
        )

    async def _start_and_save(self, run: RunRecord) -> None:
        await self._start(run)
        await ChatRunRepository.save(run)


class TestChatRunRepository(RunsTestCase):
    async def test_start_inserts_running_row(self):
        run = self._run()
        await self._start(run)
        async with self.Session() as session:
            stored = await session.get(ChatRun, run.id)
        self.assertEqual(stored.status, "running")
        self.assertIsNone(stored.completed_at)

    async def test_completed_run_saves_messages_usage_and_cost(self):
        run = self._run()
        await self._start_and_save(run)

        async with self.Session() as session:
            stored = await session.get(ChatRun, run.id)
            messages = list(
                await session.scalars(select(Message).where(Message.run_id == run.id))
            )
        self.assertEqual(stored.status, "completed")
        self.assertEqual(stored.input_tokens, 10)
        self.assertEqual(stored.output_tokens, 5)
        self.assertEqual(stored.total_tokens, 15)
        self.assertEqual(stored.model, "openrouter:test")
        self.assertEqual(stored.provider_cost_usd, Decimal("0.01"))
        self.assertEqual(stored.usage["calls"][0]["costUsd"], 0.01)
        self.assertIsNotNone(stored.completed_at)
        self.assertEqual(
            sorted((m.seq, m.role, m.kind) for m in messages),
            [
                (0, "user", "request"),
                (1, "assistant", "response"),
                (2, "assistant", "request"),
                (3, "assistant", "response"),
            ],
        )
        by_seq = {m.seq: m for m in messages}
        self.assertEqual(by_seq[1].id, run.assistant_message_id)
        self.assertEqual(by_seq[3].content["parts"][0]["content"], "hello")
        self.assertEqual(stored.trigger, "user")
        self.assertIsNone(stored.error)
        self.assertEqual(stored.requests, 1)
        self.assertEqual(stored.provider, "openrouter")

    async def test_failed_run_keeps_its_usage_and_cost(self):
        run = self._run(status="failed", error="boom", assistant_messages=())
        await self._start_and_save(run)
        async with self.Session() as session:
            stored = await session.get(ChatRun, run.id)
            self.assertEqual((stored.status, stored.error), ("failed", "boom"))
            self.assertEqual(stored.model, "openrouter:test")
            self.assertEqual(stored.input_tokens, 10)
            self.assertEqual(stored.provider_cost_usd, Decimal("0.01"))
            self.assertEqual(stored.usage["calls"][0]["costUsd"], 0.01)
            self.assertIsNotNone(stored.completed_at)

    async def test_aborted_run_keeps_partial_output(self):
        run = self._run(status="aborted")
        await self._start_and_save(run)
        async with self.Session() as session:
            stored = await session.get(ChatRun, run.id)
            self.assertEqual(stored.status, "aborted")
            self.assertIsNone(stored.error)
            self.assertEqual(stored.output_tokens, 5)
            self.assertIsNotNone(stored.completed_at)
            self.assertEqual(
                len(
                    list(
                        await session.scalars(
                            select(Message).where(Message.run_id == run.id)
                        )
                    )
                ),
                4,
            )

    async def test_scheduled_trigger_is_stored(self):
        run = self._run(trigger="scheduled")
        await self._start(run)
        async with self.Session() as session:
            self.assertEqual((await session.get(ChatRun, run.id)).trigger, "scheduled")
        await ChatRunRepository.save(run)
        async with self.Session() as session:
            self.assertEqual((await session.get(ChatRun, run.id)).trigger, "scheduled")

    async def test_replayed_assistant_message_is_not_stored_twice(self):
        first = self._run()
        await self._start_and_save(first)
        replay = self._run(
            assistant_messages=first.assistant_messages, user_message=None
        )
        await self._start_and_save(replay)
        async with self.Session() as session:
            rows = list(await session.scalars(select(Message)))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row.run_id == first.id for row in rows))

    async def test_failure_rolls_back_and_mark_failed_records_it(self):
        bad = MessageRecord(
            id=f"bad-{uuid.uuid4()}",
            role="assistant",
            seq=4,
            content={"kind": "not-a-kind", "parts": []},
        )
        run = self._run()
        run = self._run(assistant_messages=run.assistant_messages + (bad,))
        await self._start(run)
        with self.assertRaises(Exception):
            await ChatRunRepository.save(run)
        async with self.Session() as session:
            self.assertEqual((await session.get(ChatRun, run.id)).status, "running")
            self.assertEqual(len(list(await session.scalars(select(Message)))), 0)

        await ChatRunRepository.mark_failed(run.id, "persist failed: LookupError")
        async with self.Session() as session:
            stored = await session.get(ChatRun, run.id)
        self.assertEqual(stored.status, "failed")
        self.assertEqual(stored.error, "persist failed: LookupError")
        self.assertIsNotNone(stored.completed_at)

    async def test_save_requires_a_running_row(self):
        run = self._run()
        with self.assertRaises(RunNotRunningError):
            await ChatRunRepository.save(run)
        await self._start_and_save(run)
        with self.assertRaises(RunNotRunningError):
            await ChatRunRepository.save(run)

    async def test_mark_failed_leaves_finished_runs_alone(self):
        run = self._run()
        await self._start_and_save(run)
        await ChatRunRepository.mark_failed(run.id, "late")
        async with self.Session() as session:
            self.assertEqual((await session.get(ChatRun, run.id)).status, "completed")

    async def test_links_scheduled_jobs_to_assistant_message(self):
        await ScheduledJobRepository.create(chat_id="c1", job_id="job-1")
        run = self._run(scheduled_job_ids=("job-1",))
        await self._start_and_save(run)
        async with self.Session() as session:
            job = await session.scalar(select(ScheduledJob))
        self.assertEqual(job.source_message_id, run.assistant_message_id)

    async def test_scheduled_job_records_its_run_and_request(self):
        run = self._run()
        await self._start(run)
        when = datetime(2030, 1, 1, 9, tzinfo=UTC)
        await ScheduledJobRepository.create(
            chat_id="c1",
            job_id="job-2",
            run_id=run.id,
            instruction="Report back",
            scheduled_for=when,
            timezone="Europe/London",
        )
        async with self.Session() as session:
            job = await session.scalar(select(ScheduledJob))
        self.assertEqual(
            (job.run_id, job.instruction, job.scheduled_for, job.timezone),
            (run.id, "Report back", when, "Europe/London"),
        )

    async def test_scheduled_job_enforces_per_chat_and_total_caps(self):
        from src.domain.scheduled_job.models import ScheduledJobLimitError

        self.assertTrue(
            await ScheduledJobRepository.create(
                chat_id="c1", job_id="cap-1", max_per_chat=2, max_total=3
            )
        )
        self.assertTrue(
            await ScheduledJobRepository.create(
                chat_id="c1", job_id="cap-2", max_per_chat=2, max_total=3
            )
        )
        # Idempotent retry of an existing job_id returns False even at the per-chat cap.
        self.assertFalse(
            await ScheduledJobRepository.create(
                chat_id="c1", job_id="cap-2", max_per_chat=2, max_total=3
            )
        )
        with self.assertRaises(ScheduledJobLimitError):
            await ScheduledJobRepository.create(
                chat_id="c1", job_id="cap-3", max_per_chat=2, max_total=3
            )

        # Exercise the per-user cap independently using a second chat for the same user.
        await ChatRepository.create_if_missing(
            chat_id="c2",
            user_id="u1",
            title="Second chat",
            model_id=None,
            is_incognito=False,
        )
        self.assertTrue(
            await ScheduledJobRepository.create(
                chat_id="c2", job_id="cap-4", max_per_chat=2, max_total=3
            )
        )
        # Retrying an existing job still returns False at the per-user cap.
        self.assertFalse(
            await ScheduledJobRepository.create(
                chat_id="c2", job_id="cap-4", max_per_chat=2, max_total=3
            )
        )
        # c2 is still below max_per_chat=2, so this rejection comes from max_total=3.
        with self.assertRaises(ScheduledJobLimitError):
            await ScheduledJobRepository.create(
                chat_id="c2", job_id="cap-5", max_per_chat=2, max_total=3
            )


class TestHistoryAndCompaction(RunsTestCase):
    async def test_loads_whole_chat_without_summary_and_from_newest_summary_after_compaction(
        self,
    ):
        run1 = self._run()
        await self._start_and_save(run1)
        run2 = self._run()
        await self._start_and_save(run2)

        run1_ids = [run1.user_message.id] + [m.id for m in run1.assistant_messages]
        run2_ids = [run2.user_message.id] + [m.id for m in run2.assistant_messages]

        # Without any summary row, the entire chat is loaded in chat order.
        rows = await MessageRepository.list_history_rows("c1")
        self.assertEqual([row.id for row in rows], run1_ids + run2_ids)

        # Compact everything before run 2 (pre-flight compaction): run 1 rows
        # are marked compacted, the summary row sits before run 2, and run 2
        # stays uncompacted.
        await MessageRepository.record_compaction(
            chat_id="c1",
            user_id="u1",
            summary_id="compaction:1",
            summary_content=dump_model_message(build_summary_message("Summary 1")),
            before_message_id=run2.user_message.id,
        )

        after_first = await MessageRepository.list_history_rows("c1")
        self.assertEqual([row.id for row in after_first], ["compaction:1", *run2_ids])
        self.assertTrue(after_first[0].is_summary)
        self.assertFalse(after_first[0].compacted)

        # Compact everything so far (mid-run / full compaction), then add run 3.
        await MessageRepository.record_compaction(
            chat_id="c1",
            user_id="u1",
            summary_id="compaction:2",
            summary_content=dump_model_message(build_summary_message("Summary 2")),
        )
        run3 = self._run()
        await self._start_and_save(run3)
        run3_ids = [run3.user_message.id] + [m.id for m in run3.assistant_messages]

        after_second = await MessageRepository.list_history_rows("c1")
        self.assertEqual([row.id for row in after_second], ["compaction:2", *run3_ids])

        # Every original row is still in the chat for UI display, marked compacted.
        all_rows = await MessageRepository.list_chat_rows("c1")
        by_id = {row.id: row for row in all_rows}
        for msg_id in (*run1_ids, "compaction:1", *run2_ids):
            self.assertTrue(by_id[msg_id].compacted)
        for msg_id in ("compaction:2", *run3_ids):
            self.assertFalse(by_id[msg_id].compacted)

        # Resume scoping excludes the run being resumed and anything from it on.
        before_run3 = await MessageRepository.list_history_rows(
            "c1",
            before_message_id=run3.user_message.id,
            exclude_run_id=run3.id,
        )
        self.assertEqual([row.id for row in before_run3], ["compaction:2"])
