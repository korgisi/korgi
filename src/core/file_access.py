"""Whether the agent or the app may read a stored object.

The server has one user, who owns every file, so normal access is not per
chat: a key is readable when a `file` row names it. Rows are what keep the
agent (and the signing endpoint) from reaching other objects in the bucket,
whatever key a model or a client makes up. Where the key lives in the bucket
doesn't matter, so forks can share objects.

Incognito runs pass `chat_id` so they can only read `file` rows attached to
the current incognito chat and cannot reach attachments from other chats.
"""

from src.core.storage.keys import GENERATED_PREFIX, UPLOADS_PREFIX
from src.domain.file.repository import FileRepository

# Bucket prefixes whose access is decided by `file` rows: `uploads/{uuid}`
# (user files) and `generated/{uuid}` (agent output).
FILE_ROW_PREFIXES = (UPLOADS_PREFIX, GENERATED_PREFIX)


def is_safe_key(s3_key: str) -> bool:
    """Reject traversal-looking keys outright.

    S3 treats keys literally, but some S3-compatible gateways normalise
    paths, so `..` or `\\` could resolve to an object the row doesn't name.
    """
    if not s3_key or "\\" in s3_key:
        return False
    return ".." not in s3_key.split("/")


def is_file_row_key(key: str | None) -> bool:
    """A well-formed key under a prefix governed by `file` rows."""
    if not key or "://" in key or not is_safe_key(key):
        return False
    return any(
        key.startswith(f"{prefix}/") and len(key) > len(prefix) + 1
        for prefix in FILE_ROW_PREFIXES
    )


async def key_is_readable(s3_key: str, *, chat_id: str | None = None) -> bool:
    return is_safe_key(s3_key) and await FileRepository.has_key(
        s3_key, chat_id=chat_id
    )


async def readable_file_metadata(
    s3_key: str, *, chat_id: str | None = None
) -> tuple[str | None, str | None] | None:
    if not is_safe_key(s3_key):
        return None
    return await FileRepository.get_metadata(s3_key, chat_id=chat_id)
