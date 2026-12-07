"""Cron and timezone validation and next-occurrence calculation for bot routines."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import CroniterBadCronError, CroniterBadDateError, croniter

from src.domain.routine.models import (
    InvalidCronError,
    InvalidTimezoneError,
    MIN_ROUTINE_INTERVAL_SECONDS,
)


def normalize_timezone(timezone: str | None) -> str:
    """Validate and normalize an IANA timezone string, defaulting to UTC."""
    cleaned = (timezone or "").strip()
    if not cleaned:
        return "UTC"
    try:
        ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise InvalidTimezoneError(f"Invalid timezone: {cleaned!r}") from exc
    return cleaned


def normalize_cron(cron: str) -> str:
    """Validate a standard 5-field cron expression and return it normalized."""
    cleaned = " ".join((cron or "").strip().split())
    parts = cleaned.split(" ") if cleaned else []
    if len(parts) != 5:
        raise InvalidCronError(
            "Cron expression must have exactly 5 fields (minute hour day-of-month month day-of-week)."
        )
    if not croniter.is_valid(cleaned):
        raise InvalidCronError(f"Invalid cron expression: {cleaned!r}")
    return cleaned


def compute_next_run_at(
    cron: str,
    timezone: str,
    *,
    after: datetime | None = None,
    enforce_min_interval: bool = True,
) -> datetime:
    """Compute the next UTC occurrence for `cron` evaluated in `timezone`.

    When `enforce_min_interval` is true, rejects schedules whose consecutive
    occurrences are closer than `MIN_ROUTINE_INTERVAL_SECONDS` to prevent
    runaway minute-by-minute loops.
    """
    normalized_cron = normalize_cron(cron)
    tz_name = normalize_timezone(timezone)
    tz = ZoneInfo(tz_name)
    base_utc = (after or datetime.now(UTC)).astimezone(UTC)
    base_local = base_utc.astimezone(tz)

    try:
        iterator = croniter(normalized_cron, base_local)
        first_local: datetime = iterator.get_next(datetime)
        if enforce_min_interval:
            second_local: datetime = iterator.get_next(datetime)
            gap_seconds = (
                second_local.astimezone(UTC) - first_local.astimezone(UTC)
            ).total_seconds()
            if gap_seconds < MIN_ROUTINE_INTERVAL_SECONDS:
                min_minutes = MIN_ROUTINE_INTERVAL_SECONDS // 60
                raise InvalidCronError(
                    f"Routine cadence must be at least every {min_minutes} minutes."
                )
    except (CroniterBadCronError, CroniterBadDateError, ValueError) as exc:
        raise InvalidCronError(f"Invalid cron expression: {normalized_cron!r}") from exc

    return first_local.astimezone(UTC)
