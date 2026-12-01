"""Settings of the daily maintenance jobs (incognito purge, file cleanup):
TTL cutoffs and the UTC hour each job runs at. The periodic jobs are in
`src/background/maintenance.py`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.core.config import (
    FILE_CLEANUP_HOUR_UTC,
    FILE_ORPHAN_TTL_HOURS,
    INCOGNITO_CHAT_TTL_HOURS,
    INCOGNITO_PURGE_HOUR_UTC,
)

DEFAULT_TTL_HOURS = 24
INCOGNITO_PURGE_JOB = "incognito-purge"
FILE_CLEANUP_JOB = "file-cleanup"


def ttl_hours(raw: str | None) -> float:
    """Hours from an env value; missing, invalid or non-positive -> 24."""
    try:
        hours = float(raw) if raw is not None else DEFAULT_TTL_HOURS
    except ValueError:
        return DEFAULT_TTL_HOURS
    return hours if hours > 0 else DEFAULT_TTL_HOURS


def cutoff(raw_ttl: str | None, now: datetime | None = None) -> datetime:
    """Naive UTC instant `ttl_hours(raw_ttl)` before `now` (the shared
    tables store `timestamp without time zone` in UTC)."""
    now = now or datetime.now(UTC)
    return (now - timedelta(hours=ttl_hours(raw_ttl))).astimezone(UTC).replace(
        tzinfo=None
    )


def incognito_cutoff(now: datetime | None = None) -> datetime:
    return cutoff(INCOGNITO_CHAT_TTL_HOURS, now)


def file_orphan_cutoff(now: datetime | None = None) -> datetime:
    return cutoff(FILE_ORPHAN_TTL_HOURS, now)


def run_hour(raw: str | None, default: int) -> int:
    """UTC hour from an env value; missing or out of range -> `default`."""
    try:
        hour = int(raw) if raw is not None else default
    except ValueError:
        return default
    return hour if 0 <= hour <= 23 else default


def maintenance_schedule() -> dict[str, int]:
    """Job name -> UTC hour it runs at (purge 03:00, cleanup an hour later so
    the purged chats' files are already orphaned)."""
    return {
        INCOGNITO_PURGE_JOB: run_hour(INCOGNITO_PURGE_HOUR_UTC, 3),
        FILE_CLEANUP_JOB: run_hour(FILE_CLEANUP_HOUR_UTC, 4),
    }
