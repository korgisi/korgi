from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

DEFAULT_TITLE = "Scheduled follow-up"
MAX_PENDING_FOLLOW_UPS_PER_CHAT = 20
MAX_PENDING_FOLLOW_UPS = 50


class ScheduledJobLimitError(Exception):
    """Raised when the maximum number of pending scheduled follow-ups is reached."""


@dataclass(frozen=True)
class PendingScheduledJob:
    job_id: str
    chat_id: str
    user_id: str
    title: str
    instruction: str
    scheduled_for: datetime
    timezone: str | None
    created_at: datetime | None = None

    @classmethod
    def from_row(cls, job, user_id: str) -> PendingScheduledJob:
        return cls(
            job_id=job.job_id,
            chat_id=job.chat_id,
            user_id=user_id,
            title=job.title or DEFAULT_TITLE,
            instruction=job.instruction or "",
            scheduled_for=job.scheduled_for,
            timezone=job.timezone,
            created_at=getattr(job, "created_at", None),
        )
