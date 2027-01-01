"""SQLAlchemy models: the source of truth for the database schema.

Alembic migrations live in `migrations/` and are applied on startup
(`src/db/migrate.py`). After changing a model run
`uv run alembic revision --autogenerate -m "<what changed>"` and review the
result; `uv run alembic check` fails when models and migrations drift.
Never call `Base.metadata.create_all()` / `drop_all()`.
"""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ENUM, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

MESSAGE_ROLES = ("system", "user", "assistant", "data")
MESSAGE_KINDS = ("request", "response")
MESSAGE_QUEUE_MODES = ("steer", "queue")
MESSAGE_QUEUE_STATUSES = ("queued", "starting", "delivered")
CHAT_RUN_STATUSES = (
    "running",
    "waiting_input",
    "completed",
    "aborted",
    "failed",
    "interrupted",
)
# Statuses of a run that still owns its chat: at most one such run per chat.
CHAT_RUN_ACTIVE_STATUSES = ("running", "waiting_input")
CHAT_RUN_TRIGGERS = ("user", "scheduled", "subagent", "bot_consult", "goal")
CHAT_RUN_STOP_REASONS = (
    "end_turn",
    "max_steps",
    "budget",
    "timeout",
    "doom_loop",
    "user_abort",
    "error",
)
GOAL_STATUSES = (
    "active",
    "waiting_input",
    "paused",
    "completed",
    "cancelled",
    "failed",
)
GOAL_ACTIVE_STATUSES = ("active", "waiting_input")
GOAL_PAUSE_REASONS = ("budget_reached", "stagnant", "user_paused", "error")
RUN_REQUEST_KINDS = ("question", "permission")
RUN_REQUEST_STATUSES = ("pending", "answered", "cancelled")
TODO_STATUSES = ("pending", "in_progress", "completed", "cancelled")
TODO_PRIORITIES = ("high", "medium", "low")
NOTIFICATION_KINDS = (
    "scheduled_follow_up_completed",
    "scheduled_follow_up_failed",
    "goal_completed",
    "goal_paused",
    "routine_completed",
    "routine_failed",
)
ROUTINE_LAST_RUN_STATUSES = ("completed", "failed")
DEVICE_PLATFORMS = ("ios",)
PUSH_ENVIRONMENTS = ("sandbox", "production")
MCP_TRANSPORTS = ("streamable_http",)
MCP_AUTH_TYPES = ("none", "headers", "oauth")
MCP_AUTH_STATES = ("none", "authenticated", "needs_auth")
MCP_APPROVAL_POLICIES = ("auto", "allow", "ask")
ARTIFACT_KINDS = ("html", "svg", "markdown", "mermaid", "code")
ARTIFACT_MAX_CONTENT_CHARS = 500_000


def _in_list(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class Base(DeclarativeBase):
    # Deterministic constraint names keep migrations stable and droppable.
    metadata = MetaData(
        naming_convention={
            "ix": "%(column_0_label)s_idx",
            "uq": "%(table_name)s_%(column_0_name)s_key",
            "ck": "%(table_name)s_%(constraint_name)s",
            "fk": "%(table_name)s_%(column_0_name)s_fkey",
            "pk": "%(table_name)s_pkey",
        }
    )


class CreatedAtMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now()
    )


class TimestampsMixin(CreatedAtMixin):
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class User(TimestampsMixin, Base):
    """The one account of a server, created or updated from the deploy-time
    env on startup. Other tables keep a `user_id` so rows stay attributable."""

    __tablename__ = "user"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    username: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    # The hash of the deploy-time password last applied. A different env
    # password replaces `password_hash` and signs every session out; an
    # unchanged one leaves a password changed in the app alone.
    env_password_hash: Mapped[str | None] = mapped_column(Text)
    # Editable instructions (`SOUL.md`-style) loaded into regular chats.
    persona: Mapped[str | None] = mapped_column(Text)
    persona_updated_at: Mapped[datetime | None] = mapped_column(DateTime())
    # Nullable default goal cap overrides; null falls back to server Settings defaults.
    goal_max_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    goal_max_steps: Mapped[int | None] = mapped_column(Integer)
    goal_max_duration_seconds: Mapped[int | None] = mapped_column(Integer)
    # Nullable per-turn/per-run limit overrides; null falls back to server Settings defaults.
    run_max_steps: Mapped[int | None] = mapped_column(Integer)
    run_max_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    # Nullable multimodal attachment retrieval model override; null falls back to server Settings.retrieval_model.
    retrieval_model: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint(
            "goal_max_cost_usd IS NULL OR goal_max_cost_usd > 0",
            name="goal_max_cost_usd_check",
        ),
        CheckConstraint(
            "goal_max_steps IS NULL OR goal_max_steps >= 1",
            name="goal_max_steps_check",
        ),
        CheckConstraint(
            "goal_max_duration_seconds IS NULL OR goal_max_duration_seconds >= 1",
            name="goal_max_duration_seconds_check",
        ),
        CheckConstraint(
            "run_max_steps IS NULL OR run_max_steps >= 1",
            name="run_max_steps_check",
        ),
        CheckConstraint(
            "run_max_cost_usd IS NULL OR run_max_cost_usd > 0",
            name="run_max_cost_usd_check",
        ),
    )


class Bot(TimestampsMixin, Base):
    """A user-created Korgi bot with its own unique name, persona, isolated
    memory, single canonical conversation, and preferred OpenRouter model."""

    __tablename__ = "bot"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    avatar: Mapped[str | None] = mapped_column(Text)
    persona: Mapped[str | None] = mapped_column(Text)
    default_model_id: Mapped[str | None] = mapped_column(Text)
    approved_mcp_server_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )

    __table_args__ = (
        Index(
            "bot_user_id_lower_name_key",
            "user_id",
            func.lower(name),
            unique=True,
        ),
        Index("bot_user_id_idx", "user_id"),
    )


class AuthSession(TimestampsMixin, Base):
    """A bearer session. Only the hash of the opaque token is stored."""

    __tablename__ = "session"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    token_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(), nullable=False)
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now()
    )
    ip_address: Mapped[str | None] = mapped_column(Text)
    user_agent: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("session_user_id_idx", "user_id"),)


class Chat(TimestampsMixin, Base):
    __tablename__ = "chat"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    # Null for regular chats; set when the chat belongs to a user-created bot.
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="CASCADE")
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    pinned_at: Mapped[datetime | None] = mapped_column(DateTime())
    # OpenRouter model id override for this chat; null falls back to bot/server default.
    model_id: Mapped[str | None] = mapped_column(Text)
    # Incognito chats get no history, memory or write tools, are hidden from
    # lists and are deleted by the maintenance job.
    is_incognito: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    approved_mcp_server_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )

    messages: Mapped[list["Message"]] = relationship(back_populates="chat")
    runs: Mapped[list["ChatRun"]] = relationship(back_populates="chat")
    todos: Mapped[list["Todo"]] = relationship(back_populates="chat")
    goals: Mapped[list["Goal"]] = relationship(back_populates="chat")
    artifacts: Mapped[list["Artifact"]] = relationship(back_populates="chat")

    __table_args__ = (
        Index(
            "chat_user_id_is_incognito_updated_at_idx",
            "user_id",
            "is_incognito",
            "updated_at",
        ),
        Index("chat_is_incognito_updated_at_idx", "is_incognito", "updated_at"),
        Index("chat_bot_id_key", "bot_id", unique=True),
        Index("chat_model_id_idx", "model_id"),
    )


class Goal(TimestampsMixin, Base):
    """A checkpointed multi-segment autonomous goal running in a chat."""

    __tablename__ = "goal"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="SET NULL")
    )
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default="active"
    )
    pause_reason: Mapped[str | None] = mapped_column(String)
    # Snapshot caps copied from user Settings at start; bumpable on resume.
    max_cost_usd: Mapped[Decimal] = mapped_column(Numeric(14, 8), nullable=False)
    max_steps: Mapped[int] = mapped_column(Integer, nullable=False)
    max_duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    # Cumulative counters rolled up across completed segments.
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(14, 8), nullable=False, server_default="0"
    )
    total_steps: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    runs_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    stagnant_runs: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    elapsed_seconds: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    # Last segment `chat_run.id` whose stats were rolled up (prevents double-counting).
    last_settled_run_id: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime())

    chat: Mapped[Chat] = relationship(back_populates="goals")
    bot: Mapped[Bot | None] = relationship()
    runs: Mapped[list["ChatRun"]] = relationship(back_populates="goal")

    __table_args__ = (
        CheckConstraint(_in_list("status", GOAL_STATUSES), name="status_check"),
        CheckConstraint(
            "pause_reason IS NULL OR " + _in_list("pause_reason", GOAL_PAUSE_REASONS),
            name="pause_reason_check",
        ),
        CheckConstraint("max_cost_usd > 0", name="max_cost_usd_check"),
        CheckConstraint("max_steps >= 1", name="max_steps_check"),
        CheckConstraint(
            "max_duration_seconds >= 1", name="max_duration_seconds_check"
        ),
        Index("goal_user_id_status_idx", "user_id", "status"),
        Index("goal_chat_id_idx", "chat_id"),
        Index("goal_bot_id_idx", "bot_id"),
        Index(
            "goal_one_active_per_chat_idx",
            "chat_id",
            unique=True,
            postgresql_where=text(_in_list("status", GOAL_ACTIVE_STATUSES)),
        ),
    )


class ChatRun(TimestampsMixin, Base):
    """One agent run: inserted as `running` when it starts and finalised with
    its messages when it ends. Usage and cost live only here (cost is what
    OpenRouter reports, for display; nothing is charged)."""

    __tablename__ = "chat_run"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    # Null only for runs left over from a deleted chat.
    chat_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="SET NULL")
    )
    # The run that spawned this one (sub-agents); null for top-level runs.
    parent_run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL")
    )
    user_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("user.id", ondelete="SET NULL")
    )
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="SET NULL")
    )
    goal_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("goal.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default="running"
    )
    # Why the run left `running`; null while it is active.
    stop_reason: Mapped[str | None] = mapped_column(String)
    # What started the run: a user turn, a scheduled follow-up, or a sub-agent task.
    trigger: Mapped[str] = mapped_column(String, nullable=False, server_default="user")
    # Sub-agent profile name and task description; null for top-level runs.
    agent_type: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    provider: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    output_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    cache_read_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    cache_write_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    requests: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    total_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    tool_calls: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    provider_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    is_forked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now()
    )
    # Set when the run reaches a terminal status.
    completed_at: Mapped[datetime | None] = mapped_column(DateTime())

    chat: Mapped[Chat | None] = relationship(back_populates="runs")
    bot: Mapped[Bot | None] = relationship()
    goal: Mapped[Goal | None] = relationship(back_populates="runs")
    messages: Mapped[list["Message"]] = relationship(back_populates="run")
    requests_made: Mapped[list["RunRequest"]] = relationship(back_populates="run")

    __table_args__ = (
        CheckConstraint(_in_list("status", CHAT_RUN_STATUSES), name="status_check"),
        CheckConstraint(_in_list("trigger", CHAT_RUN_TRIGGERS), name="trigger_check"),
        CheckConstraint(
            "stop_reason IS NULL OR " + _in_list("stop_reason", CHAT_RUN_STOP_REASONS),
            name="stop_reason_check",
        ),
        Index("chat_run_chat_id_idx", "chat_id"),
        Index("chat_run_user_id_idx", "user_id"),
        Index("chat_run_bot_id_idx", "bot_id"),
        Index("chat_run_goal_id_idx", "goal_id"),
        Index("chat_run_parent_run_id_idx", "parent_run_id"),
        # One top-level run per chat may be running or waiting for the user;
        # child runs (`parent_run_id IS NOT NULL`) execute alongside their parent.
        Index(
            "chat_run_one_active_per_chat_idx",
            "chat_id",
            unique=True,
            postgresql_where=text(
                _in_list("status", CHAT_RUN_ACTIVE_STATUSES)
                + " AND parent_run_id IS NULL"
            ),
        ),
    )


class RunRequest(TimestampsMixin, Base):
    """A question or permission ask the agent put to the user. The run waits
    in `waiting_input` until every pending request of the run is answered."""

    __tablename__ = "run_request"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    run_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default="pending"
    )
    # The tool call this request belongs to; the answer becomes its result.
    tool_call_id: Mapped[str | None] = mapped_column(Text)
    tool_name: Mapped[str | None] = mapped_column(Text)
    # Questions and choices, or the tool arguments to approve.
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    # Optional serialized child-run checkpoint for bubbled sub-agent / bot approvals.
    checkpoint: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    answer: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime())

    run: Mapped[ChatRun] = relationship(back_populates="requests_made")

    __table_args__ = (
        CheckConstraint(_in_list("kind", RUN_REQUEST_KINDS), name="kind_check"),
        CheckConstraint(_in_list("status", RUN_REQUEST_STATUSES), name="status_check"),
        Index("run_request_run_id_status_idx", "run_id", "status"),
    )


class Message(TimestampsMixin, Base):
    __tablename__ = "message"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    # `user` for the user turn, `assistant` for every row of the agent turn
    # (tool returns included), `data` for UI-only rows (scheduled trigger).
    role: Mapped[str] = mapped_column(String, nullable=False)
    # Exactly one pydantic-ai `ModelMessage`, dumped with
    # `ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]`.
    # UI-only extras (`files`, `dataParts`) live in its `metadata`.
    content: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    # `request` | `response` (= `content["kind"]`).
    kind: Mapped[str] = mapped_column(String, nullable=False)
    # Order within the run; chat order is (created_at, seq, id).
    seq: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    is_forked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    # The row holds the summary a compaction produced; later turns load their
    # history from the newest summary on.
    is_summary: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    # The row was folded into a summary: still shown in the chat, no longer
    # replayed to the model.
    compacted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    # Set when the message was submitted while a run was active (`steer` injects
    # into the running run; `queue` starts the next run after it finishes).
    queue_mode: Mapped[str | None] = mapped_column(String)
    # Lifecycle of a queued message: `queued` (waiting, visible and cancellable),
    # `starting` (claimed to launch its own run), `delivered` (injected or started).
    # Null for messages that started a run directly.
    queue_status: Mapped[str | None] = mapped_column(String)
    # Target bot for a queued bot-to-bot handoff turn; null for human messages.
    target_bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="SET NULL")
    )
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL")
    )

    chat: Mapped[Chat] = relationship(back_populates="messages")
    run: Mapped[ChatRun | None] = relationship(back_populates="messages")

    __table_args__ = (
        CheckConstraint(_in_list("role", MESSAGE_ROLES), name="role_check"),
        CheckConstraint(_in_list("kind", MESSAGE_KINDS), name="kind_check"),
        CheckConstraint(
            "queue_mode IS NULL OR " + _in_list("queue_mode", MESSAGE_QUEUE_MODES),
            name="queue_mode_check",
        ),
        CheckConstraint(
            "queue_status IS NULL OR "
            + _in_list("queue_status", MESSAGE_QUEUE_STATUSES),
            name="queue_status_check",
        ),
        Index("message_chat_id_created_at_seq_idx", "chat_id", "created_at", "seq"),
        Index("message_user_id_idx", "user_id"),
        Index(
            "message_run_id_seq_idx",
            "run_id",
            "seq",
            unique=True,
            postgresql_where=text("queue_status IS NULL OR queue_status = 'delivered'"),
        ),
        Index(
            "message_chat_id_queued_idx",
            "chat_id",
            "created_at",
            "id",
            postgresql_where=text("queue_status = 'queued'"),
        ),
    )


class Bookmark(CreatedAtMixin, Base):
    """A bookmarked agent turn. The turn is copied here (`content`: its
    `ModelMessage`s in order, `metadata`: its usage and cost), so the bookmark
    survives deleting its chat. `message_id` is the UI message id (the turn's
    first assistant row) and deliberately has no foreign key."""

    __tablename__ = "bookmark"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    message_id: Mapped[str] = mapped_column(Text, nullable=False)
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL")
    )
    chat_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="SET NULL")
    )
    content: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    # Python attribute `meta`: `metadata` is reserved by the declarative base.
    meta: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB)

    __table_args__ = (
        UniqueConstraint(
            "user_id", "message_id", name="bookmark_user_id_message_id_key"
        ),
        Index("bookmark_user_id_created_at_idx", "user_id", "created_at"),
        Index("bookmark_chat_id_idx", "chat_id"),
    )


class File(CreatedAtMixin, Base):
    """Stored object. `s3_key` is not unique: forks share objects."""

    __tablename__ = "file"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    s3_key: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("user.id", ondelete="SET NULL")
    )
    chat_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="SET NULL")
    )
    message_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("message.id", ondelete="SET NULL")
    )
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str | None] = mapped_column(Text)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)

    __table_args__ = (
        Index("file_user_id_idx", "user_id"),
        Index("file_chat_id_idx", "chat_id"),
        Index("file_message_id_idx", "message_id"),
        Index("file_s3_key_idx", "s3_key"),
    )


class ScheduledJob(TimestampsMixin, Base):
    __tablename__ = "scheduled_job"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    job_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    source_message_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("message.id", ondelete="SET NULL")
    )
    # The run that scheduled the job, and what it asked for.
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL")
    )
    # What the user sees in the notification and the trigger card.
    title: Mapped[str | None] = mapped_column(Text)
    instruction: Mapped[str | None] = mapped_column(Text)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    timezone: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index("scheduled_job_chat_id_idx", "chat_id"),
        Index("scheduled_job_scheduled_for_idx", "scheduled_for"),
    )


class Routine(TimestampsMixin, Base):
    """A recurring scheduled run owned by a Korgi bot and its canonical chat."""

    __tablename__ = "routine"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    bot_id: Mapped[str] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="CASCADE"), nullable=False
    )
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    instruction: Mapped[str] = mapped_column(Text, nullable=False)
    # Standard 5-field cron expression evaluated in `timezone`.
    cron: Mapped[str] = mapped_column(Text, nullable=False)
    timezone: Mapped[str] = mapped_column(Text, nullable=False, server_default="UTC")
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_run_status: Mapped[str | None] = mapped_column(String)
    last_error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint(
            "last_run_status IS NULL OR "
            + _in_list("last_run_status", ROUTINE_LAST_RUN_STATUSES),
            name="last_run_status_check",
        ),
        Index("routine_bot_id_idx", "bot_id"),
        Index("routine_user_id_idx", "user_id"),
        Index("routine_enabled_next_run_at_idx", "enabled", "next_run_at"),
    )


class Notification(TimestampsMixin, Base):
    """In-app notification of a finished scheduled follow-up (one per job)."""

    __tablename__ = "notification"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    job_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    kind: Mapped[str] = mapped_column(
        ENUM(*NOTIFICATION_KINDS, name="notification_kind"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str | None] = mapped_column(Text)
    read_at: Mapped[datetime | None] = mapped_column(DateTime())

    __table_args__ = (
        Index("notification_user_id_created_at_idx", "user_id", "created_at"),
        Index("notification_chat_id_read_at_idx", "chat_id", "read_at"),
    )


class DeviceToken(CreatedAtMixin, Base):
    """Push relay token of a device the user gets push notifications on; dead
    tokens are deleted when the relay reports them."""

    __tablename__ = "device_token"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    token: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    platform: Mapped[str] = mapped_column(
        ENUM(*DEVICE_PLATFORMS, name="device_platform"),
        nullable=False,
        server_default="ios",
    )
    environment: Mapped[str] = mapped_column(
        ENUM(*PUSH_ENVIRONMENTS, name="push_environment"), nullable=False
    )
    # BCP 47 language tag of the device, for texts the server writes.
    locale: Mapped[str | None] = mapped_column(Text)
    # Optional base64-encoded 32-byte AES-256-GCM key shared by the device so
    # notification previews can be encrypted before leaving the server.
    encryption_key: Mapped[str | None] = mapped_column(Text)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(), nullable=False, server_default=func.now()
    )

    __table_args__ = (Index("device_token_user_id_idx", "user_id"),)

    @property
    def has_encryption_key(self) -> bool:
        return self.encryption_key is not None


class UserMemory(TimestampsMixin, Base):
    """A fact about the user the agent reads every run and edits through its
    `memory` tool."""

    __tablename__ = "user_memory"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    # Null for regular-chat memories; set for a bot's isolated memories.
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="CASCADE")
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # The chat the fact was learned in; null once it is deleted.
    source_chat_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="SET NULL")
    )

    __table_args__ = (
        Index("user_memory_user_id_idx", "user_id"),
        Index("user_memory_user_id_bot_id_idx", "user_id", "bot_id"),
    )


class Todo(TimestampsMixin, Base):
    """An item of a chat's todo list (`todo_write` / `todo_read`)."""

    __tablename__ = "todo"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL"), nullable=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default="pending"
    )
    priority: Mapped[str] = mapped_column(
        String, nullable=False, server_default="medium"
    )
    # Order within the chat's list.
    position: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")

    chat: Mapped[Chat] = relationship(back_populates="todos")

    __table_args__ = (
        CheckConstraint(_in_list("status", TODO_STATUSES), name="status_check"),
        CheckConstraint(_in_list("priority", TODO_PRIORITIES), name="priority_check"),
        Index("todo_chat_id_position_idx", "chat_id", "position"),
    )


class McpServer(TimestampsMixin, Base):
    """User-configured remote MCP server (streamable HTTP).

    Secret header values and OAuth token payloads are stored encrypted with
    `SECRET_KEY` via `src.core.secrets`.
    """

    __tablename__ = "mcp_server"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    slug: Mapped[str] = mapped_column(Text, nullable=False)
    transport: Mapped[str] = mapped_column(
        String, nullable=False, server_default="streamable_http"
    )
    url: Mapped[str] = mapped_column(Text, nullable=False)
    headers: Mapped[dict[str, str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    auth_type: Mapped[str] = mapped_column(
        String, nullable=False, server_default="none"
    )
    auth_state: Mapped[str] = mapped_column(
        String, nullable=False, server_default="none"
    )
    oauth_tokens: Mapped[str | None] = mapped_column(Text)
    oauth_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    approval_policy: Mapped[str] = mapped_column(
        String, nullable=False, default="auto", server_default="auto"
    )
    last_error: Mapped[str | None] = mapped_column(Text)

    tools: Mapped[list["McpToolConfig"]] = relationship(
        back_populates="server", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(_in_list("transport", MCP_TRANSPORTS), name="transport_check"),
        CheckConstraint(_in_list("auth_type", MCP_AUTH_TYPES), name="auth_type_check"),
        CheckConstraint(
            _in_list("auth_state", MCP_AUTH_STATES), name="auth_state_check"
        ),
        CheckConstraint(
            _in_list("approval_policy", MCP_APPROVAL_POLICIES),
            name="approval_policy_check",
        ),
        UniqueConstraint("user_id", "slug", name="mcp_server_user_id_slug_key"),
        Index("mcp_server_user_id_idx", "user_id"),
    )


class McpToolConfig(TimestampsMixin, Base):
    """Per-tool enable/disable override, cached description, and schema-drift
    tracking for an MCP server."""

    __tablename__ = "mcp_tool_config"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    server_id: Mapped[str] = mapped_column(
        Text, ForeignKey("mcp_server.id", ondelete="CASCADE"), nullable=False
    )
    tool_name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    # True while currently advertised in `tools/list`. Retained as `false` when
    # a tool disappears so omitting and re-adding a tool cannot reset its
    # approved `definition_hash` baseline.
    discovered: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    # SHA-256 of the last approved canonical tool definition (`name`,
    # `description`, `inputSchema`, `readOnlyHint`). Null on legacy rows until
    # first discovery baselines them.
    definition_hash: Mapped[str | None] = mapped_column(Text)
    # Last approved `readOnlyHint` annotation for baseline comparison and UI display.
    read_only_hint: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    # Latest observed `destructiveHint` annotation for UI display.
    destructive: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    # True when a subsequent `tools/list` mutated the tool's definition
    # (description, `readOnlyHint`, or `inputSchema`) since approval.
    schema_drifted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    drift_reason: Mapped[str | None] = mapped_column(Text)
    pending_definition_hash: Mapped[str | None] = mapped_column(Text)
    pending_description: Mapped[str | None] = mapped_column(Text)
    pending_read_only_hint: Mapped[bool | None] = mapped_column(Boolean)

    server: Mapped[McpServer] = relationship(back_populates="tools")

    __table_args__ = (
        UniqueConstraint(
            "server_id", "tool_name", name="mcp_tool_config_server_id_tool_name_key"
        ),
        Index("mcp_tool_config_server_id_idx", "server_id"),
    )


class Artifact(TimestampsMixin, Base):
    """A standalone versioned deliverable (HTML, SVG, Markdown, Mermaid, or code)
    created and iteratively refined within a chat."""

    __tablename__ = "artifact"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        Text, ForeignKey("user.id", ondelete="CASCADE"), nullable=False
    )
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="SET NULL")
    )
    chat_id: Mapped[str] = mapped_column(
        Text, ForeignKey("chat.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    # Programming language identifier for `code` artifacts; null for other kinds.
    language: Mapped[str | None] = mapped_column(Text)
    latest_version: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="1"
    )

    chat: Mapped[Chat] = relationship(back_populates="artifacts")
    bot: Mapped[Bot | None] = relationship()
    versions: Mapped[list["ArtifactVersion"]] = relationship(
        back_populates="artifact", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(_in_list("kind", ARTIFACT_KINDS), name="kind_check"),
        CheckConstraint("latest_version >= 1", name="latest_version_check"),
        Index("artifact_user_id_updated_at_idx", "user_id", "updated_at"),
        Index("artifact_chat_id_updated_at_idx", "chat_id", "updated_at"),
        Index("artifact_bot_id_idx", "bot_id"),
    )


class ArtifactVersion(CreatedAtMixin, Base):
    """One immutable snapshot of an `Artifact`'s UTF-8 source (v1..vN)."""

    __tablename__ = "artifact_version"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    artifact_id: Mapped[str] = mapped_column(
        Text, ForeignKey("artifact.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("chat_run.id", ondelete="SET NULL")
    )
    bot_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("bot.id", ondelete="SET NULL")
    )
    summary: Mapped[str | None] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Deterministic idempotency key from `(tool_name, run_id, tool_call_id)`
    # so crash-resume never creates duplicate artifact versions.
    idempotency_key: Mapped[str | None] = mapped_column(Text, unique=True)

    artifact: Mapped[Artifact] = relationship(back_populates="versions")
    bot: Mapped[Bot | None] = relationship()

    __table_args__ = (
        UniqueConstraint(
            "artifact_id", "version", name="artifact_version_artifact_id_version_key"
        ),
        CheckConstraint("version >= 1", name="version_check"),
        CheckConstraint(
            f"char_length(content) <= {ARTIFACT_MAX_CONTENT_CHARS}",
            name="content_length_check",
        ),
        Index("artifact_version_artifact_id_version_idx", "artifact_id", "version"),
    )
