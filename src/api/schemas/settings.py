from decimal import Decimal

from pydantic import Field

from src.api.schemas.base import ApiModel

MAX_GOAL_COST_USD = Decimal(1000)
MAX_GOAL_STEPS = 10_000
MAX_GOAL_DURATION_SECONDS = 7 * 24 * 3600


class UserSettingsResponse(ApiModel):
    """Effective default goal caps and server per-turn run limits."""

    goal_max_cost_usd: float = Field(
        description="Default maximum cumulative OpenRouter USD cost per goal."
    )
    goal_max_steps: int = Field(
        description="Default maximum cumulative model steps per goal."
    )
    goal_max_duration_seconds: int = Field(
        description="Default maximum cumulative active duration in seconds per goal."
    )
    run_max_steps: int = Field(
        description="Server per-turn/per-segment step limit."
    )
    run_max_tokens: int = Field(
        description="Server per-turn/per-segment token limit."
    )
    run_max_cost_usd: float = Field(
        description="Server per-turn/per-segment OpenRouter USD cost limit."
    )
    run_timeout_seconds: float = Field(
        description="Server per-turn/per-segment wall-clock timeout in seconds."
    )
    run_max_tool_failures: int = Field(
        description="Server consecutive failed tool-step limit."
    )


class UpdateUserSettingsRequest(ApiModel):
    """Partial update of user-editable default goal caps. Omit a field to keep
    it unchanged; pass `null` to reset a field to the server default."""

    goal_max_cost_usd: Decimal | None = Field(
        default=None,
        gt=0,
        le=MAX_GOAL_COST_USD,
        description="Default max USD cost per goal (`null` resets to server default).",
    )
    goal_max_steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GOAL_STEPS,
        description="Default max model steps per goal (`null` resets to server default).",
    )
    goal_max_duration_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GOAL_DURATION_SECONDS,
        description=(
            "Default max active duration in seconds per goal "
            "(`null` resets to server default)."
        ),
    )
