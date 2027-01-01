from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.core.run_limits import RunLimits
from src.domain.message.models import QuotableTurn
from src.runs.broadcaster import RunBroadcaster

RunKind = Literal["chat", "scheduled_job", "goal"]
QueueMode = Literal["steer", "queue"]
StartKind = Literal[
    "started",
    "attached",
    "duplicate",
    "busy",
    "queued",
    "resumed",
    "answered",
    "concurrency_limit",
]
ResumeKind = Literal["resumed", "attached", "not_found", "not_resumable", "busy"]
AnswerKind = Literal[
    "resumed",
    "answered",
    "run_not_found",
    "request_not_found",
    "run_not_waiting",
    "request_not_pending",
    "invalid_answer",
    "busy",
]


class QuoteContext(BaseModel):
    """Server-validated quoted turn carried on a `RunJob` for prompt injection."""

    chat_id: str
    message_id: str
    role: Literal["user", "assistant"]
    full_text: str
    compacted: bool
    created_at: datetime
    bot_id: str | None = None
    bot_name: str | None = None
    chat_is_incognito: bool = False

    def to_turn(self) -> QuotableTurn:
        return QuotableTurn(
            chat_id=self.chat_id,
            message_id=self.message_id,
            role=self.role,
            full_text=self.full_text,
            compacted=self.compacted,
            created_at=self.created_at,
            bot_id=self.bot_id,
            bot_name=self.bot_name,
            chat_is_incognito=self.chat_is_incognito,
        )


class UserMessage(BaseModel):
    # UI (AI SDK) shape of the user message. Its `file` parts are kept in the
    # `metadata.files` of the stored user request so the UI can show them.
    parts: list[dict[str, Any]]
    # `data` for a UI-only request row (the scheduled trigger card): its parts
    # are kept in `metadata.dataParts` and it is never replayed to a model.
    role: Literal["user", "data"] = "user"


class RunJob(BaseModel):
    """Everything a run needs; the caller has authenticated the user."""

    # Per-turn handle: the client-generated user message id. It is the run's
    # id, its `chat_run` id and the key of its stream.
    id: str = Field(min_length=1)
    # The `chat.id`. A `chat` turn creates the chat (owned by the user) when
    # it doesn't exist yet; a `scheduled_job` run requires it.
    chat_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    messages: list[dict[str, Any]]
    # Stored (id = `id`) as the request row of this run; the engine is the
    # only writer of `message` rows. Omitted -> stored without UI parts.
    user_message: UserMessage | None = None
    # Fixed id for the assistant message (scheduled runs dedupe on it).
    assistant_message_id: str | None = None
    kind: RunKind = "chat"
    # OpenRouter model id picked for a `chat` turn, stored on the chat.
    # Omitted -> keeps chat.model_id (null falls back to bot/server default).
    model_id: str | None = None
    # Optional Korgi bot id when starting a new bot chat.
    bot_id: str | None = None
    # Active goal id when this run is a Goal Mode segment.
    goal_id: str | None = None
    # Target bot override for a queued bot-to-bot handoff turn (`hand_off_to_bot`).
    target_bot_id: str | None = None
    timezone: str | None = None
    # The client's view of the chat; either it or the chat row marking the
    # chat incognito is enough.
    is_incognito: bool = False
    limits: RunLimits | None = None
    # How to handle this turn if a run is already active in the chat.
    mode: QueueMode = "steer"
    # True when this job was launched from a persisted queued `message` row
    # (attachments were already claimed and processed when it was queued).
    from_queue: bool = False
    prompt: str | None = None
    quote: QuoteContext | None = None
    client_capabilities: tuple[str, ...] = ()
    # Optional cap on total active runs across the engine; enforced atomically
    # right before registering a new run.
    max_concurrent_runs: int | None = None


class ThreadBusy(Exception):
    """Another run owns the chat; retry the background turn later."""

    def __init__(self, active_run_id: str | None) -> None:
        super().__init__(f"Thread busy (active run {active_run_id})")
        self.active_run_id = active_run_id


@dataclass(frozen=True)
class BotHandoffEnqueueResult:
    """Outcome of queueing a visible `hand_off_to_bot` turn on `RunEngine`."""

    success: bool
    queued_message_id: str | None = None
    created: bool = False
    error_code: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunOutcome:
    """How a run's admission and execution ended."""

    status: Literal["completed", "rejected", "failed"]
    reason: str | None = None
    incognito: bool = False


@dataclass
class ActiveRun:
    """A run in progress, owned by the engine until it ends."""

    id: str
    chat_id: str
    user_id: str
    kind: RunKind = "chat"
    goal_id: str | None = None
    abort_event: asyncio.Event = field(default_factory=asyncio.Event)
    steer_event: asyncio.Event = field(default_factory=asyncio.Event)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    broadcaster: RunBroadcaster = field(default_factory=RunBroadcaster)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    outcome: RunOutcome | None = None


@dataclass(frozen=True)
class StartResult:
    """Outcome of submitting a turn:

    - `started`   — this call claimed the chat and started the run.
    - `attached`  — the same run id is already running; stream it.
    - `duplicate` — that run id already ran; nothing was started.
    - `busy`      — another run owns the chat (used by scheduled jobs).
    - `queued`    — the message was queued onto the chat's active/waiting run.
    - `resumed`   — the message answered a pending question and resumed the run.
    - `answered`  — the message answered a pending question, but other pending
                    requests keep the run in `waiting_input`.
    """

    kind: StartKind
    run: ActiveRun | None = None
    queued_message_id: str | None = None
    queue_mode: QueueMode | None = None
    waiting_run_id: str | None = None


@dataclass(frozen=True)
class ResumeResult:
    """Outcome of asking to resume an interrupted run."""

    kind: ResumeKind
    run: ActiveRun | None = None
    status: str | None = None


@dataclass(frozen=True)
class AnswerResult:
    """Outcome of answering a pending `run_request` on a `waiting_input` run."""

    kind: AnswerKind
    run: ActiveRun | None = None
    status: str | None = None
    error: str | None = None
