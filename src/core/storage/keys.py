"""Object keys. They are opaque and say what kind of file it is, not who owns
it: access is decided by `file` rows (`src/core/file_access.py`)."""

import uuid

UPLOADS_PREFIX = "uploads"
GENERATED_PREFIX = "generated"
TOOL_OUTPUTS_PREFIX = f"{GENERATED_PREFIX}/tool-outputs"


def upload_key() -> str:
    """Key for a user-supplied file: `uploads/{uuid}`."""
    return f"{UPLOADS_PREFIX}/{uuid.uuid4()}"


def generated_key() -> str:
    """Key for a file the agent produces: `generated/{uuid}`."""
    return f"{GENERATED_PREFIX}/{uuid.uuid4()}"


def tool_output_key(tool_output_id: str | None = None) -> str:
    """Key for a spilled tool output: `generated/tool-outputs/{id}`."""
    return f"{TOOL_OUTPUTS_PREFIX}/{tool_output_id or uuid.uuid4()}"


def tool_output_filename(tool_call_id: str) -> str:
    """Canonical `file.filename` tagging a spilled output for `tool_call_id`."""
    return f"tool-output:{tool_call_id}"
