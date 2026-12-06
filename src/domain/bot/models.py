from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from src.domain.user.models import MAX_PERSONA_CHARS

if TYPE_CHECKING:
    from src.db.models import Bot

MAX_BOT_NAME_CHARS = 80
MAX_BOT_DESCRIPTION_CHARS = 500
MAX_BOT_AVATAR_CHARS = 64
MAX_BOT_PERSONA_CHARS = MAX_PERSONA_CHARS

MAX_BOT_CALL_DEPTH = 3
MAX_BOT_HANDOFFS = 4


@dataclass(frozen=True)
class BotWithChatState:
    """A bot paired with its canonical conversation id and live status counters."""

    bot: Bot
    chat_id: str
    unread_notification_count: int
    waiting_run_id: str | None
    active_goal_status: str | None
    last_activity_at: datetime


class DuplicateBotNameError(RuntimeError):
    """A bot with the same case-insensitive name already exists for this user."""
