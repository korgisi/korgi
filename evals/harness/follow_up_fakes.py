"""In-memory fake ScheduledJobRepository for deterministic agent scenarios."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from src.domain.scheduled_job.repository import DEFAULT_TITLE, PendingScheduledJob


class ScenarioFollowUpStore:
    """In-memory stand-in for `ScheduledJobRepository` inside scenarios."""

    def __init__(
        self,
        initial: list[dict[str, Any]] | None = None,
        *,
        default_user_id: str = "scenario-user",
        default_chat_id: str = "scenario-thread",
    ) -> None:
        self.rows: list[PendingScheduledJob] = []
        now = datetime.now(UTC)
        for idx, item in enumerate(initial or []):
            raw_scheduled = item.get("scheduled_for")
            if isinstance(raw_scheduled, str):
                scheduled_for = datetime.fromisoformat(raw_scheduled)
                if scheduled_for.tzinfo is None:
                    scheduled_for = scheduled_for.replace(tzinfo=UTC)
            else:
                scheduled_for = now + timedelta(hours=idx + 1)
            self.rows.append(
                PendingScheduledJob(
                    job_id=str(item["job_id"]),
                    chat_id=str(item.get("chat_id", default_chat_id)),
                    user_id=str(item.get("user_id", default_user_id)),
                    title=str(item.get("title", DEFAULT_TITLE)),
                    instruction=str(item.get("instruction", "Run follow-up.")),
                    scheduled_for=scheduled_for,
                    timezone=item.get("timezone"),
                    created_at=now,
                )
            )

    async def create(
        self,
        *,
        chat_id: str,
        job_id: str,
        run_id: str | None = None,
        title: str | None = None,
        instruction: str | None = None,
        scheduled_for: datetime | None = None,
        timezone: str | None = None,
    ) -> bool:
        del run_id
        if any(row.job_id == job_id for row in self.rows):
            return False
        now = datetime.now(UTC)
        self.rows.append(
            PendingScheduledJob(
                job_id=job_id,
                chat_id=chat_id,
                user_id="scenario-user",
                title=title or DEFAULT_TITLE,
                instruction=instruction or "",
                scheduled_for=scheduled_for or (now + timedelta(hours=1)),
                timezone=timezone,
                created_at=now,
            )
        )
        return True

    async def delete_by_job_id(self, job_id: str) -> None:
        self.rows = [row for row in self.rows if row.job_id != job_id]

    async def list_pending_for_chat(
        self, chat_id: str, user_id: str
    ) -> list[PendingScheduledJob]:
        matching = [
            row
            for row in self.rows
            if row.chat_id == chat_id and row.user_id == user_id
        ]
        matching.sort(key=lambda row: row.scheduled_for)
        return matching

    async def delete_owned(self, job_id: str, chat_id: str, user_id: str) -> bool:
        for idx, row in enumerate(self.rows):
            if (
                row.job_id == job_id
                and row.chat_id == chat_id
                and row.user_id == user_id
            ):
                self.rows.pop(idx)
                return True
        return False
