from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from src.db.models import ChatRun, Message

QUEUE_MODE_STEER = "steer"
QUEUE_MODE_QUEUE = "queue"

QUEUE_STATUS_QUEUED = "queued"
QUEUE_STATUS_STARTING = "starting"
QUEUE_STATUS_DELIVERED = "delivered"

QueueMode = Literal["steer", "queue"]
CancelQueuedOutcome = Literal["cancelled", "already_delivered", "not_found"]


@dataclass(frozen=True)
class QueuedMessageRecord:
    """A message row queued while a run is active in its chat."""

    id: str
    chat_id: str
    user_id: str
    run_id: str
    mode: QueueMode
    content: dict[str, Any]
    file_keys: tuple[str, ...] = ()
    target_bot_id: str | None = None

    @property
    def kind(self) -> str:
        return self.content["kind"]


@dataclass(frozen=True)
class EnqueueHandoffResult:
    """Outcome of atomically queueing a bot-to-bot visible handoff turn."""

    row: Message | None
    created: bool = False
    limit_reached: bool = False


@dataclass(frozen=True)
class AssistantTurn:
    """The agent turn a message belongs to: every assistant row of its run,
    in chat order, and the run itself."""

    chat_id: str
    run: ChatRun
    rows: list[Message]


@dataclass(frozen=True)
class ChatSearchSnippet:
    """A single matching message excerpt within a chat."""

    message_id: str
    role: str
    snippet: str
    created_at: datetime


@dataclass(frozen=True)
class ChatSearchResult:
    """A chat matching a full-text search query with its top snippets."""

    chat_id: str
    title: str
    updated_at: datetime
    matches: tuple[ChatSearchSnippet, ...]


@dataclass(frozen=True)
class QuotableTurn:
    """Resolved user or assistant turn for quote-reply or full-message lookup."""

    chat_id: str
    message_id: str
    role: Literal["user", "assistant"]
    full_text: str
    compacted: bool
    created_at: datetime
    bot_id: str | None = None
    bot_name: str | None = None
    chat_is_incognito: bool = False
