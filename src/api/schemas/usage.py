from datetime import date

from pydantic import Field

from src.api.schemas.base import ApiModel


class UsageEntry(ApiModel):
    date: date
    model: str
    bot_id: str | None = None
    bot_name: str | None = None
    runs: int
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


class UsageTotals(ApiModel):
    runs: int
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


class Usage(ApiModel):
    from_date: date = Field(alias="from")
    to_date: date = Field(alias="to")
    totals: UsageTotals
    entries: list[UsageEntry]
    """One entry per UTC day and model, newest day first."""
