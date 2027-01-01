from typing import Annotated

from pydantic import Field, StringConstraints

from src.api.schemas.base import ApiModel
from src.api.schemas.goals import GoalStatus
from src.api.serialization import UtcDateTime
from src.domain.bot.models import (
    MAX_BOT_AVATAR_CHARS,
    MAX_BOT_DESCRIPTION_CHARS,
    MAX_BOT_NAME_CHARS,
    MAX_BOT_PERSONA_CHARS,
)

BotName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_BOT_NAME_CHARS
    ),
]


class BotResponse(ApiModel):
    id: str
    chat_id: str = Field(
        description="Id of the bot's single canonical conversation.",
    )
    name: str
    description: str | None = None
    avatar: str | None = None
    persona: str | None = None
    default_model_id: str | None = Field(
        default=None,
        description="Preferred OpenRouter model id; null falls back to server default.",
    )
    approved_mcp_server_ids: list[str] = Field(
        default_factory=list,
        description="MCP server ids auto-approved for write calls by this bot.",
    )
    unread_notification_count: int = 0
    waiting_run_id: str | None = Field(
        default=None,
        description="Id of the bot conversation's `waiting_input` run, when one is waiting for the user.",
    )
    active_goal_status: GoalStatus | None = Field(
        default=None,
        description="Status of the bot conversation's active, waiting, or paused goal, if any.",
    )
    last_activity_at: UtcDateTime
    created_at: UtcDateTime
    updated_at: UtcDateTime


class CreateBotRequest(ApiModel):
    name: BotName
    description: str | None = Field(
        default=None, max_length=MAX_BOT_DESCRIPTION_CHARS
    )
    avatar: str | None = Field(default=None, max_length=MAX_BOT_AVATAR_CHARS)
    persona: str | None = Field(default=None, max_length=MAX_BOT_PERSONA_CHARS)
    default_model_id: str | None = Field(default=None)


class UpdateBotRequest(ApiModel):
    name: BotName | None = None
    description: str | None = Field(
        default=None, max_length=MAX_BOT_DESCRIPTION_CHARS
    )
    avatar: str | None = Field(default=None, max_length=MAX_BOT_AVATAR_CHARS)
    persona: str | None = Field(default=None, max_length=MAX_BOT_PERSONA_CHARS)
    default_model_id: str | None = Field(default=None)
    approved_mcp_server_ids: list[str] | None = Field(default=None)
