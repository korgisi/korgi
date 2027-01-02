"""Process-wide byte-bounded LRU cache for immutable spilled tool-output objects.

Spilled objects under `generated/tool-outputs/{id}` are write-once and
immutable. Caching their UTF-8 payloads in memory prevents repeated S3
downloads when the agent paginates or re-reads a spilled output across follow-up
turns. Callers must still enforce chat-scoped `file`-row access checks before
reading from this cache, and incognito runs must never read or write it.
"""

from __future__ import annotations

from collections import OrderedDict

SPILL_OBJECT_CACHE_MAX_BYTES = 32 * 1024 * 1024


class SpillObjectCache:
    """Byte-bounded LRU cache mapping immutable `s3_key` -> scrubbed UTF-8 text."""

    def __init__(self, *, max_bytes: int = SPILL_OBJECT_CACHE_MAX_BYTES) -> None:
        self._max_bytes = max(1, max_bytes)
        self._entries: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def get(self, s3_key: str) -> str | None:
        item = self._entries.get(s3_key)
        if item is None:
            return None
        self._entries.move_to_end(s3_key)
        return item[0]

    def put(self, s3_key: str, text: str) -> None:
        if not s3_key:
            return
        size = len(text.encode("utf-8"))
        if size > self._max_bytes:
            return
        existing = self._entries.pop(s3_key, None)
        if existing is not None:
            self._total_bytes -= existing[1]
        self._entries[s3_key] = (text, size)
        self._total_bytes += size
        while self._total_bytes > self._max_bytes and self._entries:
            _, (_, evicted_size) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_size

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0


_spill_object_cache = SpillObjectCache()


def get_spill_object_cache() -> SpillObjectCache:
    return _spill_object_cache


def clear_spill_object_cache() -> None:
    _spill_object_cache.clear()
