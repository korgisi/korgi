from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from src.api.schemas.base import ApiModel
from src.api.schemas.settings import (
    MAX_GOAL_COST_USD,
    MAX_GOAL_DURATION_SECONDS,
    MAX_GOAL_STEPS,
)
from src.api.serialization import UtcDateTime

GoalStatus = Literal[
    "active", "waiting_input", "paused", "completed", "cancelled", "failed"
]
GoalPauseReason = Literal["budget_reached", "stagnant", "user_paused", "error"]

MAX_OBJECTIVE_LENGTH = 8000


class GoalDetail(ApiModel):
    """A checkpointed autonomous goal with snapshot caps and cumulative counters."""

    id: str
    chat_id: str
    bot_id: str | None = None
    objective: str
    status: GoalStatus
    pause_reason: GoalPauseReason | None = None
    max_cost_usd: float
    max_steps: int
    max_duration_seconds: int
    cost_usd: float
    total_steps: int
    total_tokens: int
    runs_count: int
    stagnant_runs: int
    elapsed_seconds: int
    summary: str | None = None
    last_error: str | None = None
    started_at: UtcDateTime
    completed_at: UtcDateTime | None = None
    created_at: UtcDateTime
    updated_at: UtcDateTime


class CreateGoalRequest(ApiModel):
    """Start an autonomous goal in a chat using the user's configured Settings caps."""

    objective: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_OBJECTIVE_LENGTH
        ),
    ] = Field(description="Objective the agent should work toward until verified complete.")
    message_id: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None
    ) = Field(
        default=None,
        description="Optional client-generated id for the goal's initial user message / run.",
    )
    model_id: str | None = Field(
        default=None,
        description="Optional OpenRouter model id override for this chat.",
    )
    bot_id: str | None = Field(
        default=None,
        description="Optional Korgi bot id when starting a goal in a new bot chat.",
    )


class ResumeGoalRequest(ApiModel):
    """Resume a paused goal, optionally extending its budget caps."""

    extend_budget: bool = Field(
        default=False,
        description=(
            "When true, extends cost, step, and duration caps by another full "
            "window of the user's configured Settings caps."
        ),
    )
    add_cost_usd: Decimal | None = Field(
        default=None,
        gt=0,
        le=MAX_GOAL_COST_USD,
        description="Optional explicit USD cost cap increment.",
    )
    add_steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GOAL_STEPS,
        description="Optional explicit step cap increment.",
    )
    add_duration_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GOAL_DURATION_SECONDS,
        description="Optional explicit duration cap increment in seconds.",
    )
