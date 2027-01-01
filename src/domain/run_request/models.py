from dataclasses import dataclass
from typing import Any

REQUEST_KIND_QUESTION = "question"
REQUEST_KIND_PERMISSION = "permission"

REQUEST_STATUS_PENDING = "pending"
REQUEST_STATUS_ANSWERED = "answered"
REQUEST_STATUS_CANCELLED = "cancelled"


@dataclass(frozen=True)
class RunRequestRecord:
    """A pending question or permission ask created by a run."""

    id: str
    run_id: str
    kind: str
    tool_call_id: str | None
    tool_name: str | None
    payload: dict[str, Any]
    checkpoint: dict[str, Any] | None = None
