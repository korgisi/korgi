from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from src.api.schemas.artifacts import ArtifactSummary
from src.api.schemas.base import ApiModel
from src.api.schemas.goals import GoalDetail, GoalStatus
from src.api.schemas.runs import PendingRunRequest
from src.api.serialization import UtcDateTime

CHAT_TITLE_MAX_LENGTH = 200


class ChatSummary(ApiModel):
    """A chat without its messages."""

    id: str
    bot_id: str | None = Field(
        default=None,
        description="Korgi bot id; null for regular chats.",
    )
    title: str
    model_id: str | None = Field(description="OpenRouter model id; null = the default.")
    is_incognito: bool
    pinned_at: UtcDateTime | None
    created_at: UtcDateTime
    updated_at: UtcDateTime


class ChatListItem(ChatSummary):
    unread_notification_count: int
    waiting_run_id: str | None = Field(
        default=None,
        description="Id of the chat's `waiting_input` run, when one is waiting for the user.",
    )
    active_goal_status: GoalStatus | None = Field(
        default=None,
        description="Status of the chat's active, waiting, or paused goal, if any.",
    )


class ChatList(ApiModel):
    """The user's chats by recency; incognito chats are never listed."""

    pinned: list[ChatListItem]
    today: list[ChatListItem]
    this_week: list[ChatListItem]
    this_month: list[ChatListItem]
    older: list[ChatListItem]


class ChatMessage(ApiModel):
    """One UI message: a user turn, or a whole agent turn folded from its
    stored rows. `parts` are AI SDK UI message parts (`reasoning`, `text`,
    `file`, `data-*`); an assistant message's `metadata` carries its run's
    usage and cost and its tool calls with their results."""

    id: str
    role: Literal["system", "user", "assistant", "data"]
    parts: list[dict[str, Any]]
    metadata: dict[str, Any] | None
    run_id: str | None
    is_forked: bool
    created_at: UtcDateTime | None
    bookmarked_at: UtcDateTime | None


class QueuedMessage(ApiModel):
    """A user message queued while a run is active, visible until delivered or
    cancelled."""

    id: str
    chat_id: str
    run_id: str | None
    mode: Literal["steer", "queue"]
    parts: list[dict[str, Any]]
    created_at: UtcDateTime


class TodoItem(ApiModel):
    """One item of a chat's todo list, ordered by `position`."""

    id: str
    content: str
    status: Literal["pending", "in_progress", "completed", "cancelled"]
    priority: Literal["high", "medium", "low"]
    position: int
    created_at: UtcDateTime
    updated_at: UtcDateTime


class ChatDetail(ChatSummary):
    messages: list[ChatMessage]
    queued_messages: list[QueuedMessage] = Field(default_factory=list)
    pending_requests: list[PendingRunRequest] = Field(default_factory=list)
    answered_requests: list[PendingRunRequest] = Field(default_factory=list)
    todos: list[TodoItem] = Field(default_factory=list)
    artifacts: list[ArtifactSummary] = Field(default_factory=list)
    active_goal: GoalDetail | None = Field(
        default=None,
        description="The chat's active, waiting, or paused goal, if any.",
    )


class RenameChatRequest(ApiModel):
    title: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=CHAT_TITLE_MAX_LENGTH
        ),
    ]


class RenameChatResponse(ApiModel):
    id: str
    title: str


class PinChatResponse(ApiModel):
    pinned_at: UtcDateTime | None


class SetChatModelRequest(ApiModel):
    model_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SetChatModelResponse(ApiModel):
    model_id: str


class BranchChatRequest(ApiModel):
    message_id: str = Field(
        min_length=1,
        description="An assistant message of the chat; the branch includes its whole turn.",
    )
