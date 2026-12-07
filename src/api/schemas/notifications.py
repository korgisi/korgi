from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime

MAX_READ_IDS = 200


class Notification(ApiModel):
    id: str
    chat_id: str
    kind: Literal[
        "scheduled_follow_up_completed",
        "scheduled_follow_up_failed",
        "goal_completed",
        "goal_paused",
        "routine_completed",
        "routine_failed",
    ]
    title: str
    body: str | None
    read_at: UtcDateTime | None
    created_at: UtcDateTime


class MarkNotificationsReadRequest(ApiModel):
    ids: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        min_length=1, max_length=MAX_READ_IDS
    )
