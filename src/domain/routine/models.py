from dataclasses import dataclass
from datetime import datetime

MAX_ROUTINE_TITLE_CHARS = 120
MAX_ROUTINE_INSTRUCTION_CHARS = 4000
MAX_ROUTINE_CRON_CHARS = 120
MAX_ROUTINE_TIMEZONE_CHARS = 64
MAX_ROUTINES_PER_BOT = 20
MIN_ROUTINE_INTERVAL_SECONDS = 300


class RoutineError(Exception):
    """Base error for routine domain validation and persistence."""


class InvalidCronError(RoutineError):
    """Raised when a cron expression is invalid or runs too frequently."""


class InvalidTimezoneError(RoutineError):
    """Raised when an IANA timezone name is unknown or malformed."""


class RoutineLimitError(RoutineError):
    """Raised when a bot already has the maximum number of routines."""


@dataclass(frozen=True)
class DueRoutine:
    id: str
    user_id: str
    bot_id: str
    chat_id: str
    title: str
    instruction: str
    cron: str
    timezone: str
    next_run_at: datetime | None
