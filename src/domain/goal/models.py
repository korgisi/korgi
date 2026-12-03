from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

GOAL_ACTIVE = "active"
GOAL_WAITING_INPUT = "waiting_input"
GOAL_PAUSED = "paused"
GOAL_COMPLETED = "completed"
GOAL_CANCELLED = "cancelled"
GOAL_FAILED = "failed"

GOAL_ACTIVE_STATUSES = (GOAL_ACTIVE, GOAL_WAITING_INPUT)
GOAL_NON_TERMINAL_STATUSES = (GOAL_ACTIVE, GOAL_WAITING_INPUT, GOAL_PAUSED)
GOAL_TERMINAL_STATUSES = (GOAL_COMPLETED, GOAL_CANCELLED, GOAL_FAILED)

GOAL_PAUSE_BUDGET = "budget_reached"
GOAL_PAUSE_STAGNANT = "stagnant"
GOAL_PAUSE_USER = "user_paused"
GOAL_PAUSE_ERROR = "error"


@dataclass(frozen=True)
class GoalCaps:
    """Hard caps for a goal (copied from user Settings at start)."""

    max_cost_usd: Decimal
    max_steps: int
    max_duration_seconds: int


@dataclass(frozen=True)
class GoalSegmentStats:
    """Measured resource usage and progress produced by one goal segment."""

    cost_usd: Decimal = Decimal(0)
    steps: int = 0
    tokens: int = 0
    elapsed_seconds: int = 0
    made_progress: bool = False


class GoalChatBusyError(RuntimeError):
    """Another active or waiting goal already owns this chat."""
