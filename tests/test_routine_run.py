"""Unit tests for routine occurrence trigger execution."""

from __future__ import annotations

import asyncio
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from src.domain.routine.models import DueRoutine
from src.workflow.routine_run import (
    routine_assistant_message_id,
    routine_trigger_message_id,
    routine_trigger_prompt,
    run_routine_occurrence,
)


class TestRoutineOccurrenceTrigger(unittest.IsolatedAsyncioTestCase):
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

    async def test_occurrence_sends_actionable_trigger_prompt_and_card(self) -> None:
        slot = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        due = self._due_routine(slot)
        job_id = f"routine:{due.id}:{int(slot.timestamp())}"
        run_id = routine_trigger_message_id(job_id)
        reply_id = routine_assistant_message_id(job_id)

        finished = asyncio.Event()
        finished.set()
        active_run = SimpleNamespace(finished=finished, outcome=None)
        started_jobs: list[Any] = []

        async def _start(run_job: Any) -> SimpleNamespace:
            started_jobs.append(run_job)
            return SimpleNamespace(kind="started", run=active_run)

        engine = MagicMock()
        engine.get.return_value = None
        engine.start = AsyncMock(side_effect=_start)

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
                                    {"part_kind": "text", "content": "Summary ready."}
                                ],
                            }
                        ],
                    )
                ),
            ),
            patch(
                "src.workflow.routine_run._notify_routine", new=AsyncMock()
            ) as notify_mock,
            patch("src.workflow.routine_run.publish_chat_updated") as chat_pub,
            patch("src.workflow.routine_run.publish_bot_updated") as bot_pub,
        ):
            result = await run_routine_occurrence(due, slot, engine)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(started_jobs), 1)
        run_job = started_jobs[0]
        self.assertEqual(run_job.id, run_id)
        self.assertEqual(run_job.assistant_message_id, reply_id)
        self.assertEqual(run_job.kind, "scheduled_job")
        self.assertEqual(run_job.user_message.role, "data")
        self.assertEqual(
            run_job.user_message.parts[0]["type"], "data-routine-trigger"
        )
        self.assertEqual(
            run_job.user_message.parts[0]["data"]["title"], "Morning briefing"
        )
        prompt_text = run_job.messages[0]["parts"][0]["text"]
        self.assertEqual(prompt_text, routine_trigger_prompt(due))
        self.assertIn("[Scheduled routine triggered: Morning briefing]", prompt_text)
        self.assertIn("Execute this routine now", prompt_text)
        self.assertIn("Summarize updates.", prompt_text)
        notify_mock.assert_awaited_once()
        chat_pub.assert_called_once_with("user-1", "chat-1")
        bot_pub.assert_called_once_with("user-1", "bot-1")
