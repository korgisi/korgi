"""Recency groups of the chat list."""

from __future__ import annotations

from datetime import datetime, timedelta

PINNED = "pinned"
TODAY = "today"
THIS_WEEK = "this_week"
THIS_MONTH = "this_month"
OLDER = "older"


def chat_group(pinned_at: datetime | None, updated_at: datetime, now: datetime) -> str:
    """The group of a chat; `now` and the chat's dates are naive UTC, and
    "today" starts at UTC midnight."""
    if pinned_at is not None:
        return PINNED
    if updated_at >= now.replace(hour=0, minute=0, second=0, microsecond=0):
        return TODAY
    if updated_at >= now - timedelta(days=7):
        return THIS_WEEK
    if updated_at >= now - timedelta(days=30):
        return THIS_MONTH
    return OLDER
