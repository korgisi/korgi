from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def parse_scheduled_for(value: str, timezone_name: str | None) -> datetime:
    scheduled_for = datetime.fromisoformat(value)
    if scheduled_for.tzinfo is not None:
        return scheduled_for

    if not timezone_name:
        raise ValueError(
            "scheduled_for must include a timezone offset or the request must provide a timezone"
        )

    try:
        return scheduled_for.replace(tzinfo=ZoneInfo(timezone_name))
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone_name}") from exc
