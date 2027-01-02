"""Stand-in `file` rows for unit tests that don't run Postgres.

`prefix_file_rows()` makes every key count as named by a `file` row except
those containing `/unregistered/` (a test-only convention so fixtures can keep
readable keys) and turns `FileRepository.create` into a no-op mock. The real
rule is covered against Postgres in `test_file_access.py`.
"""

from unittest.mock import AsyncMock, patch

from src.domain.file.repository import FileRepository


async def _has_key(s3_key: str, *, chat_id: str | None = None) -> bool:
    if not s3_key or "/unregistered/" in s3_key:
        return False
    if chat_id is not None:
        return f"/{chat_id}/" in s3_key
    return True


async def _get_metadata(
    s3_key: str, *, chat_id: str | None = None
) -> tuple[str | None, str | None] | None:
    if not await _has_key(s3_key, chat_id=chat_id):
        return None
    return (s3_key.rsplit("/", 1)[-1], None)


def prefix_file_rows():
    """Start the patches; returns the `FileRepository.create` mock and a `stop()`."""
    patches = [
        patch.object(FileRepository, "has_key", side_effect=_has_key),
        patch.object(FileRepository, "get_metadata", side_effect=_get_metadata),
        patch.object(FileRepository, "create", new_callable=AsyncMock),
    ]
    started = [p.start() for p in patches]

    def stop() -> None:
        for p in patches:
            p.stop()

    return started[2], stop
