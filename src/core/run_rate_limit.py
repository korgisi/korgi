"""In-memory sliding-window rate limiter for starting agent runs.

The server is a single instance, so keeping a bounded per-key timestamp window
in memory matches `LoginThrottle`: a restart forgiving the window is
acceptable, and no external store is needed.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from datetime import date
from decimal import Decimal

DEFAULT_RUN_RATE_LIMIT_PER_MINUTE = 30
DEFAULT_MAX_CONCURRENT_RUNS = 12
DEFAULT_DAILY_SPEND_LIMIT_USD = Decimal("25.00")
WINDOW_SECONDS = 60.0
MAX_TRACKED_KEYS = 10_000

# In-memory UTC-day ledger of provider spend belonging to chats deleted today,
# so deleting completed chats cannot reset the daily spend cap.
_deleted_daily_spend: dict[tuple[str, date], Decimal] = {}


def record_deleted_daily_spend(user_id: str, day: date, amount: Decimal) -> None:
    """Remember provider cost from deleted runs for `(user_id, day)`."""
    if amount <= 0:
        return
    for key in [k for k in _deleted_daily_spend if k[1] < day]:
        _deleted_daily_spend.pop(key, None)
    key = (user_id, day)
    _deleted_daily_spend[key] = _deleted_daily_spend.get(key, Decimal("0")) + amount


def deleted_daily_spend(user_id: str, day: date) -> Decimal:
    """Recorded provider cost from chats deleted on `day` for `user_id`."""
    return _deleted_daily_spend.get((user_id, day), Decimal("0"))


def clear_deleted_daily_spend() -> None:
    """Reset the in-memory deleted-spend ledger (used by tests)."""
    _deleted_daily_spend.clear()


class RunRateLimiter:
    def __init__(
        self,
        max_per_minute: int = DEFAULT_RUN_RATE_LIMIT_PER_MINUTE,
        *,
        window_seconds: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_per_minute = max(0, max_per_minute)
        self._window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    @property
    def max_per_minute(self) -> int:
        return self._max_per_minute

    def check_and_record(self, key: str) -> int:
        """Record one attempt for `key` and return `0` if allowed, or whole
        seconds to wait (`Retry-After`) when the per-minute limit is reached."""
        if self._max_per_minute <= 0:
            return 0
        now = self._clock()
        self._forget_stale(now)
        bucket = self._hits.get(key)
        if bucket is None:
            bucket = deque()
            self._hits[key] = bucket
        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._max_per_minute:
            wait = bucket[0] + self._window_seconds - now
            return max(1, math.ceil(wait))
        bucket.append(now)
        return 0

    def _forget_stale(self, now: float) -> None:
        if len(self._hits) < MAX_TRACKED_KEYS:
            return
        cutoff = now - self._window_seconds
        self._hits = {
            key: bucket
            for key, bucket in self._hits.items()
            if bucket and bucket[-1] > cutoff
        }
