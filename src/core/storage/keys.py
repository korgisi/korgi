"""Object keys. They are opaque and say what kind of file it is, not who owns
it: access is decided by `file` rows (`src/core/file_access.py`)."""

import uuid

UPLOADS_PREFIX = "uploads"
GENERATED_PREFIX = "generated"


def upload_key() -> str:
    """Key for a user-supplied file: `uploads/{uuid}`."""
    return f"{UPLOADS_PREFIX}/{uuid.uuid4()}"


def generated_key() -> str:
    """Key for a file the agent produces: `generated/{uuid}`."""
    return f"{GENERATED_PREFIX}/{uuid.uuid4()}"
