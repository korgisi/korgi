"""Payload of a due scheduled follow-up (plain JSON, camelCase)."""

from typing import Optional

from pydantic import BaseModel, Field


class ChatTriggerJob(BaseModel):
    """A scheduled follow-up that is due: run `instruction` in the chat."""

    # Id of the `scheduled_job` row.
    jobId: str = Field(min_length=1)
    chatId: str = Field(min_length=1)
    userId: str = Field(min_length=1)
    title: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    scheduledFor: str = Field(min_length=1)
    timezone: Optional[str] = None
