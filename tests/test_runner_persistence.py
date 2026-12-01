"""The runner against the Alembic-migrated database.

Only the agent turn is faked: `chat_run`, `message`,
`file` and `scheduled_job` rows are real, so the foreign
keys from tool writes to `chat_run.id` are exercised. Skipped when Postgres
(PGHOST) is unavailable.
"""

import asyncio
import contextlib
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from sqlalchemy import select

from src.db.models import ChatRun, File, Message, ScheduledJob
from src.domain.file.repository import FileRepository
from src.domain.scheduled_job.repository import ScheduledJobRepository
from src.workflow.runner import workflow_sse_source
from shared_db_case import SharedDbTestCase


def _complete(deps, text_: str) -> None:
    deps.final_text_collector.append(text_)
    deps.new_messages[:] = [
        ModelRequest(parts=[UserPromptPart(content=deps.prompt)]),
        ModelResponse(parts=[TextPart(content=text_)]),
    ]


class TestRunnerPersistence(SharedDbTestCase):
    async def _run(self, chat_turn, **kwargs) -> list[str]:
        params = dict(
            stream_id="user-msg-1",
            prompt="Write a report",
            thread_id="c1",
            user_id="u1",
            user_message_parts=[{"type": "text", "text": "Write a report"}],
        )
        params.update(kwargs)
        events: list[str] = []
        with contextlib.ExitStack() as stack:
            for p in (
                patch("src.workflow.runner.run_chat_turn", side_effect=chat_turn),
                patch(
                    "src.workflow.error_utils.stream_error_explanation",
                    side_effect=lambda **_: asyncio.sleep(0),
                ),
                patch(
                    "src.workflow.runner.stream_error_explanation",
                    side_effect=lambda **_: asyncio.sleep(0),
                ),
            ):
                stack.enter_context(p)
            async for item in workflow_sse_source(**params):
                events.append(item)
        return events

    async def _rows(self):
        async with self.Session() as session:
            runs = list(await session.scalars(select(ChatRun)))
            messages = list(
                await session.scalars(select(Message).order_by(Message.seq))
            )
        return runs, messages

    async def test_run_saves_user_request_and_response_with_its_run_id(self):
        async def chat_turn(deps):
            _complete(deps, "Done")

        await self._run(chat_turn)
        runs, messages = await self._rows()
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, "completed")
        self.assertEqual(runs[0].id, "user-msg-1")
        self.assertEqual(
            [(m.id, m.role, m.kind, m.seq, m.run_id) for m in messages],
            [
                ("user-msg-1", "user", "request", 0, runs[0].id),
                (messages[1].id, "assistant", "response", 1, runs[0].id),
            ],
        )
        self.assertEqual(
            messages[0].content["parts"][0]["content"], "Write a report"
        )

    async def test_failed_run_still_saves_the_user_request(self):
        async def chat_turn(deps):
            raise RuntimeError("model down")

        await self._run(chat_turn)
        runs, messages = await self._rows()
        self.assertEqual([r.status for r in runs], ["failed"])
        self.assertEqual(
            [(m.id, m.role, m.seq, m.run_id) for m in messages],
            [("user-msg-1", "user", 0, runs[0].id)],
        )

    async def test_rolled_back_run_keeps_the_user_request_with_the_failed_run(self):
        async def chat_turn(deps):
            deps.usage_collector.append({"agent": "chat", "costUsd": 0.01})
            _complete(deps, "Done")

        # Storing the reply fails, rolling back the final transaction; the run
        # is then marked failed on its own.
        with patch(
            "src.domain.chat_run.repository.ChatRunRepository._insert_message",
            side_effect=RuntimeError("db down"),
        ):
            await self._run(chat_turn)
        runs, messages = await self._rows()
        self.assertEqual([r.status for r in runs], ["failed"])
        self.assertEqual(
            [(m.id, m.seq, m.run_id) for m in messages],
            [("user-msg-1", 0, runs[0].id)],
        )

    async def test_tool_writes_reference_the_chat_run(self):
        seen = {}

        async def chat_turn(deps):
            seen["run_id"] = deps.run_id
            await ScheduledJobRepository.create(
                chat_id="c1",
                job_id="job-1",
                run_id=deps.run_id,
                instruction="Follow up",
                scheduled_for=datetime(2030, 1, 1, tzinfo=UTC),
                timezone="UTC",
            )
            _complete(deps, "Created")

        await self._run(chat_turn)
        runs, messages = await self._rows()
        self.assertEqual(runs[0].status, "completed")
        self.assertEqual(seen["run_id"], runs[0].id)
        async with self.Session() as session:
            job = await session.scalar(select(ScheduledJob))
        self.assertEqual(job.run_id, runs[0].id)

    async def test_user_upload_is_linked_to_the_stored_request(self):
        await FileRepository.create(
            s3_key="uploads/abc", user_id="u1", chat_id="c1", filename="a.pdf"
        )

        async def chat_turn(deps):
            _complete(deps, "Read it")

        upload = {"type": "file", "url": "uploads/abc", "mediaType": "application/pdf"}
        await self._run(
            chat_turn,
            user_message_parts=[{"type": "text", "text": "Summarise"}, upload],
        )
        async with self.Session() as session:
            file_row = await session.scalar(select(File))
            user_row = await session.get(Message, "user-msg-1")
        self.assertEqual(file_row.message_id, "user-msg-1")
        self.assertEqual(user_row.content["metadata"], {"files": [upload]})

    async def test_scheduled_trigger_row_is_written_by_the_api(self):
        async def chat_turn(deps):
            _complete(deps, "Reminder sent")

        trigger = {"type": "data-scheduled-trigger", "data": {"jobId": "job-9"}}
        await self._run(
            chat_turn,
            stream_id="scheduled-trigger:job-9",
            prompt="Remind me",
            user_message_parts=[trigger],
            user_message_role="data",
            assistant_message_id="scheduled-assistant:job-9",
            trigger="scheduled",
        )
        runs, messages = await self._rows()
        self.assertEqual(
            [(m.id, m.role, m.seq, m.run_id) for m in messages],
            [
                ("scheduled-trigger:job-9", "data", 0, runs[0].id),
                ("scheduled-assistant:job-9", "assistant", 1, runs[0].id),
            ],
        )
        self.assertEqual(messages[0].content["metadata"], {"dataParts": [trigger]})
        self.assertEqual((runs[0].status, runs[0].trigger), ("completed", "scheduled"))

    async def test_incognito_run_sends_no_history_but_stores_its_request(self):
        async def first(deps):
            _complete(deps, "First")

        await self._run(first)
        seen = {}

        async def second(deps):
            seen["history"] = list(deps.message_history)
            _complete(deps, "Second")

        await self._run(second, stream_id="user-msg-2", incognito=True)
        self.assertEqual(seen["history"], [])
        runs, messages = await self._rows()
        self.assertEqual(len(runs), 2)
        self.assertIn("user-msg-2", {m.id for m in messages if m.seq == 0})
