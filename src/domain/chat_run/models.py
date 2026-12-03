from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.domain.run_request.models import RunRequestRecord

RUN_RUNNING = "running"
RUN_WAITING_INPUT = "waiting_input"
RUN_COMPLETED = "completed"
RUN_ABORTED = "aborted"
RUN_FAILED = "failed"
RUN_INTERRUPTED = "interrupted"

STOP_END_TURN = "end_turn"
STOP_MAX_STEPS = "max_steps"
STOP_BUDGET = "budget"
STOP_TIMEOUT = "timeout"
STOP_DOOM_LOOP = "doom_loop"
STOP_USER_ABORT = "user_abort"
STOP_ERROR = "error"

TRIGGER_USER = "user"
TRIGGER_SCHEDULED = "scheduled"
TRIGGER_SUBAGENT = "subagent"
TRIGGER_BOT_CONSULT = "bot_consult"
TRIGGER_GOAL = "goal"


@dataclass(frozen=True)
class MessageRecord:
    """One `message` row: a single dumped pydantic-ai `ModelMessage`."""

    id: str
    role: str
    seq: int
    content: dict[str, Any]
    file_keys: tuple[str, ...] = ()
    """S3 keys of the chat's `file` rows this (user) message attaches; the
    rows get `message_id` set in the run's transaction."""
    compacted: bool = False
    """True when this step was already covered by an in-run compaction summary,
    so a delayed insert never re-exposes it as uncompacted history."""

    @property
    def kind(self) -> str:
        return self.content["kind"]


@dataclass(frozen=True)
class RunStart:
    """The `chat_run` row inserted with `status = running` when a run starts."""

    id: str
    chat_id: str | None
    user_id: str | None
    bot_id: str | None = None
    goal_id: str | None = None
    model: str | None = None
    started_at: datetime | None = None
    trigger: str = TRIGGER_USER
    parent_run_id: str | None = None
    agent_type: str | None = None
    description: str | None = None
    user_message: MessageRecord | None = None
    """The request that starts the run; stored with the row so a run that
    never finishes (a crash) still keeps the user's turn."""


@dataclass(frozen=True)
class RunRecord:
    """Everything one finished agent run writes to the shared DB."""

    id: str
    chat_id: str
    user_id: str
    status: str
    stop_reason: str | None = None
    error: str | None = None
    model: str | None = None
    usage: list[dict[str, Any]] = field(default_factory=list)
    provider_cost_usd: Decimal = Decimal(0)
    """Provider (OpenRouter) cost in USD; shown to the user, never charged."""
    user_message: MessageRecord | None = None
    """The request that started the run (seq 0); stored whatever the status."""
    assistant_messages: tuple[MessageRecord, ...] = ()
    """The agent turn, one row per `ModelMessage`; the first row's id is the
    assistant message id the UI, files and scheduled jobs refer to."""
    scheduled_job_ids: tuple[str, ...] = ()
    pending_requests: tuple[RunRequestRecord, ...] = ()
    """Pending `run_request` rows persisted atomically with `waiting_input`."""
    trigger: str = TRIGGER_USER
    started_at: datetime | None = None
    """Naive UTC. The user message is stamped with it and the assistant rows
    with the finish time (ordered by `seq`), so they sort in order within
    the chat."""

    @property
    def assistant_message_id(self) -> str | None:
        return next(
            (message.id for message in self.assistant_messages if message.role == "assistant"),
            None,
        )


class RunNotRunningError(RuntimeError):
    """The `chat_run` row to finalise is missing or no longer `running`."""


class ChatBusyError(RuntimeError):
    """Another active run owns the chat in the database."""


class DuplicateMessageIdError(RuntimeError):
    """A submitted message id is already owned by another chat, user or turn."""


@dataclass(frozen=True)
class UsageRow:
    """What the model calls of one model (and optional bot) used on one UTC day add up to."""

    day: date
    model: str
    runs: int
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    bot_id: str | None = None
    bot_name: str | None = None
