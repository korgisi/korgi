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

# 65 consecutive ticks spans more than a full 60-minute hour plus wraparound
# boundaries so sub-5-minute gaps (e.g. `0,1,10 * * * *`) are always caught.
_GAP_CHECK_SAMPLES = 65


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

    When `enforce_min_interval` is true, inspects consecutive gaps across the
    schedule (including hour/day wraparound boundaries) and rejects schedules
    with any gap shorter than `MIN_ROUTINE_INTERVAL_SECONDS`.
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
            prev_utc = first_local.astimezone(UTC)
            for _ in range(_GAP_CHECK_SAMPLES):
                nxt_utc = iterator.get_next(datetime).astimezone(UTC)
                gap_seconds = (nxt_utc - prev_utc).total_seconds()
                if gap_seconds < MIN_ROUTINE_INTERVAL_SECONDS:
                    min_minutes = MIN_ROUTINE_INTERVAL_SECONDS // 60
                    raise InvalidCronError(
                        f"Routine cadence must be at least every {min_minutes} minutes."
                    )
                prev_utc = nxt_utc
    except (CroniterBadCronError, CroniterBadDateError, ValueError) as exc:
        raise InvalidCronError(f"Invalid cron expression: {normalized_cron!r}") from exc

    return first_local.astimezone(UTC)
