from typing import Any, Literal

from pydantic import Field

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime


class UiMessage(ApiModel):
    """The user's message in the AI SDK UI message shape."""

    id: str = Field(
        min_length=1,
        description=(
            "Client-generated id of the message. It becomes the id of the "
            "run: use it to stop the run and for `x-stream-id`. A message id "
            "that already ran returns an empty stream."
        ),
    )
    role: Literal["user"] = "user"
    parts: list[dict[str, Any]] = Field(
        min_length=1, description="`text` and `file` parts."
    )


class SendMessageRequest(ApiModel):
    message: UiMessage
    model_id: str | None = Field(
        default=None,
        description="OpenRouter model id for this chat; omitted keeps the chat's model.",
    )
    bot_id: str | None = Field(
        default=None,
        description="Optional Korgi bot id; only honoured when the message creates a new chat.",
    )
    is_incognito: bool = Field(
        default=False,
        description="Only honoured when the message creates the chat.",
    )
    mode: Literal["steer", "queue"] = Field(
        default="steer",
        description=(
            "What to do when a run is already active in the chat: `steer` "
            "injects the message at the next step boundary; `queue` starts it "
            "as the next run once the current one finishes."
        ),
    )
    goal: bool = Field(
        default=False,
        description=(
            "When true, starts a checkpointed autonomous goal using the user's "
            "configured Settings caps and streams its first segment."
        ),
    )
    reply_to_message_id: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional id of a delivered user or assistant message in this chat "
            "that this turn is replying to (quoting)."
        ),
    )


class PendingRunRequest(ApiModel):
    """A question, interactive UI prompt, or permission ask on a run."""

    id: str
    run_id: str
    kind: Literal["question", "permission"]
    status: Literal["pending", "answered", "cancelled"]
    tool_call_id: str | None
    tool_name: str | None
    payload: dict[str, Any]
    answer: dict[str, Any] | None = None
    created_at: UtcDateTime
    answered_at: UtcDateTime | None = None


class RunAnswerRequest(ApiModel):
    """Answer to a pending `question` request on a waiting run."""

    request_id: str = Field(
        min_length=1,
        description="Id of the pending `question` `run_request` being answered.",
    )
    answer: dict[str, Any] | list[Any] | str = Field(
        description=(
            "Answer payload for a `question` request: a list of answers per "
            "question (each a list of selected option labels or custom text), "
            "a single string or list for a single question (or one string per "
            "question for multi-question requests), an object with `answers` / "
            "`text` and optional `note`, or an interactive UI form response "
            "`{ button?, value?, values?, note? }`."
        ),
    )


class StopRunResponse(ApiModel):
    run_id: str
    stopped: bool = Field(
        description="False when the run is not active (already finished or unknown)."
    )


class ChildRunSummary(ApiModel):
    """A child sub-agent or bot-consultation run spawned by a parent run, shown in the run inspector."""

    id: str
    parent_run_id: str
    trigger: Literal["user", "scheduled", "subagent", "bot_consult", "goal"] | None = None
    bot_id: str | None = None
    bot_name: str | None = None
    bot_avatar: str | None = None
    agent_type: str | None = None
    description: str | None = None
    status: Literal[
        "running", "waiting_input", "completed", "aborted", "failed", "interrupted"
    ]
    stop_reason: str | None
    error: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    total_tokens: int
    requests: int
    tool_calls: int
    cost_usd: float | None = Field(
        description="Cost OpenRouter reported, for display; nothing is charged."
    )
    started_at: UtcDateTime
    completed_at: UtcDateTime | None
    active: bool = Field(
        description="Whether this server process is executing the child run right now."
    )


class RunDetail(ApiModel):
    id: str
    chat_id: str | None
    parent_run_id: str | None = None
    bot_id: str | None = None
    bot_name: str | None = None
    bot_avatar: str | None = None
    goal_id: str | None = None
    status: Literal[
        "running", "waiting_input", "completed", "aborted", "failed", "interrupted"
    ]
    stop_reason: str | None
    trigger: Literal["user", "scheduled", "subagent", "bot_consult", "goal"]
    agent_type: str | None = None
    description: str | None = None
    error: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    total_tokens: int
    requests: int
    tool_calls: int
    cost_usd: float | None = Field(
        description="Cost OpenRouter reported, for display; nothing is charged."
    )
    started_at: UtcDateTime
    completed_at: UtcDateTime | None
    active: bool = Field(
        description="Whether this server process is executing the run right now."
    )
    pending_requests: list[PendingRunRequest] = Field(default_factory=list)
    child_runs: list[ChildRunSummary] = Field(default_factory=list)
