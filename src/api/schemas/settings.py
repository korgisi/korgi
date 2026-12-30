from decimal import Decimal

from pydantic import Field, field_validator

from src.api.schemas.base import ApiModel
from src.core.openrouter import bare_openrouter_model_id

MAX_GOAL_COST_USD = Decimal(1000)
MAX_GOAL_STEPS = 10_000
MAX_GOAL_DURATION_SECONDS = 7 * 24 * 3600

MAX_RUN_STEPS = 1_000
MAX_RUN_COST_USD = Decimal(1000)
MAX_MODEL_ID_LEN = 200


class UserSettingsResponse(ApiModel):
    """Effective default goal caps and per-turn run limits (user overrides falling
    back to server env defaults)."""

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
        description="Effective per-turn step limit."
    )
    run_max_cost_usd: float = Field(
        description="Effective per-turn OpenRouter USD cost limit."
    )
    retrieval_model: str = Field(
        description="Effective OpenRouter model ID used for multimodal attachment retrieval."
    )
    default_retrieval_model: str = Field(
        description="Server-configured default OpenRouter model ID for multimodal attachment retrieval."
    )


class UpdateUserSettingsRequest(ApiModel):
    """Partial update of user-editable default goal caps and per-turn run limits.
    Omit a field to keep it unchanged; pass `null` to reset a field to the server default."""

    goal_max_cost_usd: Decimal | None = Field(
        default=None,
        gt=0,
        le=MAX_GOAL_COST_USD,
        decimal_places=8,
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
    run_max_steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RUN_STEPS,
        description="Per-turn max model steps (`null` resets to server default).",
    )
    run_max_cost_usd: Decimal | None = Field(
        default=None,
        gt=0,
        le=MAX_RUN_COST_USD,
        decimal_places=8,
        description="Per-turn max USD cost (`null` resets to server default).",
    )
    retrieval_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MODEL_ID_LEN,
        description=(
            "OpenRouter model ID for multimodal attachment retrieval "
            "(`null` resets to server default)."
        ),
    )

    @field_validator("retrieval_model", mode="before")
    @classmethod
    def _clean_retrieval_model(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or not bare_openrouter_model_id(cleaned):
                raise ValueError("retrievalModel must not be empty")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
                raise ValueError("retrievalModel must not contain control characters")
            return cleaned
        return value
