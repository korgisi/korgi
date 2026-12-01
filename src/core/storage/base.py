"""The storage interface. Adapters keep it free of provider-specific ideas
(buckets, ACLs, regions): keys are opaque strings and a signed URL is just a
temporary way to read one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

DEFAULT_SIGN_EXPIRY_SECONDS = 3600


class Storage(Protocol):
    async def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        """Store `body` under `key`, replacing any object already there."""
        ...

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        """Read the whole object. Raises `ValueError` when it is larger than
        `max_bytes`, without reading more than `max_bytes + 1` bytes."""
        ...

    async def sign(
        self,
        key: str,
        *,
        content_disposition: str | None = None,
        expires_in: int = DEFAULT_SIGN_EXPIRY_SECONDS,
    ) -> str:
        """A URL that serves the object to anyone holding it until it expires.
        `content_disposition` makes it serve the object under that header."""
        ...

    async def delete(self, keys: Sequence[str]) -> None:
        """Delete objects; keys that don't exist are not an error. Raises when
        a deletion fails."""
        ...
