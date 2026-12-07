from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime
from src.domain.routine.models import (
    MAX_ROUTINE_CRON_CHARS,
    MAX_ROUTINE_INSTRUCTION_CHARS,
    MAX_ROUTINE_TIMEZONE_CHARS,
    MAX_ROUTINE_TITLE_CHARS,
)

RoutineLastRunStatus = Literal["completed", "failed"]

RoutineTitle = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_ROUTINE_TITLE_CHARS
    ),
]
RoutineInstruction = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_ROUTINE_INSTRUCTION_CHARS
    ),
]
RoutineCron = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_ROUTINE_CRON_CHARS
    ),
]


class RoutineResponse(ApiModel):
    id: str
    bot_id: str
    chat_id: str
    title: str
    instruction: str
    cron: str
    timezone: str
    enabled: bool
    next_run_at: UtcDateTime | None = None
    last_run_at: UtcDateTime | None = None
    last_run_status: RoutineLastRunStatus | None = None
    last_error: str | None = None
    created_at: UtcDateTime
    updated_at: UtcDateTime


class CreateRoutineRequest(ApiModel):
    title: RoutineTitle
    instruction: RoutineInstruction
    cron: RoutineCron
    timezone: str | None = Field(default=None, max_length=MAX_ROUTINE_TIMEZONE_CHARS)
    enabled: bool = True


class UpdateRoutineRequest(ApiModel):
    title: RoutineTitle | None = None
    instruction: RoutineInstruction | None = None
    cron: RoutineCron | None = None
    timezone: str | None = Field(default=None, max_length=MAX_ROUTINE_TIMEZONE_CHARS)
    enabled: bool | None = None
