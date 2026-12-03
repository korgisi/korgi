from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.usage import Usage, UsageEntry, UsageTotals
from src.domain.chat_run.repository import ChatRunRepository

DEFAULT_RANGE_DAYS = 30
MAX_RANGE_DAYS = 366


class UsageService:
    async def get(
        self, user_id: str, from_date: date | None, to_date: date | None
    ) -> Usage:
        to_date = to_date or datetime.now(UTC).date()
        from_date = from_date or to_date - timedelta(days=DEFAULT_RANGE_DAYS - 1)
        if from_date > to_date:
            raise ApiError(ApiErrorCode.BAD_REQUEST, "`from` is after `to`")
        if (to_date - from_date).days >= MAX_RANGE_DAYS:
            raise ApiError(
                ApiErrorCode.BAD_REQUEST,
                f"The range is at most {MAX_RANGE_DAYS} days",
            )
        rows, runs = await ChatRunRepository.usage_by_day_and_model(
            user_id, from_date, to_date
        )
        entries = [
            UsageEntry(
                date=row.day,
                model=row.model,
                bot_id=row.bot_id,
                bot_name=row.bot_name,
                runs=row.runs,
                requests=row.requests,
                input_tokens=row.input_tokens,
                output_tokens=row.output_tokens,
                total_tokens=row.input_tokens + row.output_tokens,
                cost_usd=float(row.cost_usd),
            )
            for row in rows
        ]
        input_tokens = sum(entry.input_tokens for entry in entries)
        output_tokens = sum(entry.output_tokens for entry in entries)
        cost_usd = sum((row.cost_usd for row in rows), Decimal(0))
        return Usage(
            from_date=from_date,
            to_date=to_date,
            totals=UsageTotals(
                runs=runs,
                requests=sum(entry.requests for entry in entries),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                cost_usd=float(cost_usd),
            ),
            entries=entries,
        )
