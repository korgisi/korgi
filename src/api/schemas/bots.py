from typing import Annotated

from pydantic import Field, StringConstraints

from src.api.schemas.base import ApiModel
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
    name: str
    description: str | None = None
    avatar: str | None = None
    persona: str | None = None
    default_model_id: str | None = Field(
        default=None,
        description="Preferred OpenRouter model id; null falls back to server default.",
    )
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
