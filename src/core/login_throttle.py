"""Login rate limit with lockout backoff.

Failed logins are counted per key (the client address and the username), in
memory: the server is a single instance, and a restart forgiving the count is
acceptable. The first `FREE_ATTEMPTS` failures in a row cost nothing; every
further one locks the key for twice as long as the one before
(`BASE_LOCKOUT` up to `MAX_LOCKOUT`). A success clears the key, and so does a
quiet period of `FORGET_AFTER`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

FREE_ATTEMPTS = 5
BASE_LOCKOUT_SECONDS = 30.0
MAX_LOCKOUT_SECONDS = 15 * 60.0
FORGET_AFTER_SECONDS = 60 * 60.0
MAX_TRACKED_KEYS = 10_000


@dataclass
class _Entry:
    failures: int = 0
    locked_until: float = 0.0
    last_failure: float = 0.0


class LoginThrottle:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: dict[str, _Entry] = {}

    def retry_after(self, keys: Iterable[str]) -> int:
        """Whole seconds until every key may try again; 0 when none is locked."""
        now = self._clock()
        wait = 0.0
        for key in keys:
            entry = self._entries.get(key)
            if entry is not None:
                wait = max(wait, entry.locked_until - now)
        return int(wait) + 1 if wait > 0 else 0

    def record_failure(self, keys: Iterable[str]) -> None:
        now = self._clock()
        self._forget_stale(now)
        for key in keys:
            entry = self._entries.setdefault(key, _Entry())
            if now - entry.last_failure >= FORGET_AFTER_SECONDS:
                entry.failures = 0
            entry.failures += 1
            entry.last_failure = now
            over = entry.failures - FREE_ATTEMPTS
            if over > 0:
                lockout = min(
                    BASE_LOCKOUT_SECONDS * 2 ** (over - 1), MAX_LOCKOUT_SECONDS
                )
                entry.locked_until = now + lockout

    def record_success(self, keys: Iterable[str]) -> None:
        for key in keys:
            self._entries.pop(key, None)

    def _forget_stale(self, now: float) -> None:
        if len(self._entries) < MAX_TRACKED_KEYS:
            return
        self._entries = {
            key: entry
            for key, entry in self._entries.items()
            if now - entry.last_failure < FORGET_AFTER_SECONDS
        }
