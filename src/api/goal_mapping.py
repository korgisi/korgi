"""API response mapping helpers for goals and user settings."""

from __future__ import annotations

from src.api.schemas.goals import GoalDetail
from src.api.schemas.settings import UserSettingsResponse
from src.core.settings import Settings
from src.db.models import Goal
from src.domain.goal.models import GoalCaps
from src.workflow.goal_progress import serialize_goal


def goal_to_detail(goal: Goal) -> GoalDetail:
    """Map a `Goal` ORM row into its `/api/v1` `GoalDetail` schema."""
    return GoalDetail.model_validate(serialize_goal(goal))


def settings_to_response(caps: GoalCaps, settings: Settings) -> UserSettingsResponse:
    """Build `/api/v1/settings` response from effective goal caps and server settings."""
    return UserSettingsResponse(
        goal_max_cost_usd=float(caps.max_cost_usd),
        goal_max_steps=caps.max_steps,
        goal_max_duration_seconds=caps.max_duration_seconds,
        run_max_steps=settings.run_max_steps,
        run_max_tokens=settings.run_max_tokens,
        run_max_cost_usd=float(settings.run_max_cost_usd),
        run_timeout_seconds=settings.run_timeout_seconds,
        run_max_tool_failures=settings.run_max_tool_failures,
    )
