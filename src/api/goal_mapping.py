"""API response mapping helpers for goals and user settings."""

from __future__ import annotations

from src.api.schemas.goals import GoalDetail
from src.api.schemas.settings import UserSettingsResponse
from src.core.run_limits import (
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    RunLimits,
)
from src.db.models import Goal
from src.domain.goal.models import GoalCaps
from src.workflow.goal_progress import serialize_goal


def goal_to_detail(goal: Goal) -> GoalDetail:
    """Map a `Goal` ORM row into its `/api/v1` `GoalDetail` schema."""
    return GoalDetail.model_validate(serialize_goal(goal))


def settings_to_response(
    caps: GoalCaps, run_limits: RunLimits
) -> UserSettingsResponse:
    """Build `/api/v1/settings` response from effective goal caps and run limits."""
    return UserSettingsResponse(
        goal_max_cost_usd=float(caps.max_cost_usd),
        goal_max_steps=caps.max_steps,
        goal_max_duration_seconds=caps.max_duration_seconds,
        run_max_steps=run_limits.max_steps,
        run_max_tokens=(
            run_limits.max_tokens
            if run_limits.max_tokens is not None
            else DEFAULT_MAX_TOKENS
        ),
        run_max_cost_usd=float(
            run_limits.max_cost_usd
            if run_limits.max_cost_usd is not None
            else DEFAULT_MAX_COST_USD
        ),
        run_timeout_seconds=(
            run_limits.timeout_seconds
            if run_limits.timeout_seconds is not None
            else DEFAULT_TIMEOUT_SECONDS
        ),
        run_max_tool_failures=run_limits.max_tool_failures,
    )
