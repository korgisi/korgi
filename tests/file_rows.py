"""Stand-in `file` rows for unit tests that don't run Postgres.

`prefix_file_rows()` makes every key count as named by a `file` row except
those containing `/unregistered/` (a test-only convention so fixtures can keep
readable keys) and turns `FileRepository.create` into a no-op mock. The real
rule is covered against Postgres in `test_file_access.py`.
"""

from unittest.mock import AsyncMock, patch

from src.domain.file.repository import FileRepository


async def _has_key(s3_key: str) -> bool:
    return bool(s3_key) and "/unregistered/" not in s3_key


def prefix_file_rows():
    """Start the patches; returns the `FileRepository.create` mock and a `stop()`."""
    patches = [
        patch.object(FileRepository, "has_key", side_effect=_has_key),
        patch.object(FileRepository, "create", new_callable=AsyncMock),
    ]
    started = [p.start() for p in patches]

    def stop() -> None:
        for p in patches:
            p.stop()

    return started[1], stop
