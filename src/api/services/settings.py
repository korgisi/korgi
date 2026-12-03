from __future__ import annotations

from decimal import Decimal

from src.api.errors import ApiError, ApiErrorCode
from src.api.goal_mapping import settings_to_response
from src.api.schemas.settings import UpdateUserSettingsRequest, UserSettingsResponse
from src.core.settings import Settings
from src.domain.goal.models import GoalCaps
from src.domain.user.repository import UserRepository


class UserSettingsService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def get(self, user_id: str) -> UserSettingsResponse:
        caps = await self.resolve_goal_caps(user_id)
        return settings_to_response(caps, self._settings)

    async def update(
        self, user_id: str, body: UpdateUserSettingsRequest
    ) -> UserSettingsResponse:
        updates: dict[str, object] = {}
        if "goal_max_cost_usd" in body.model_fields_set:
            updates["goal_max_cost_usd"] = body.goal_max_cost_usd
        if "goal_max_steps" in body.model_fields_set:
            updates["goal_max_steps"] = body.goal_max_steps
        if "goal_max_duration_seconds" in body.model_fields_set:
            updates["goal_max_duration_seconds"] = body.goal_max_duration_seconds

        if updates:
            updated = await UserRepository.update_goal_settings(user_id, **updates)
            if updated is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "User not found")
            caps = self._merge_caps(updated)
        else:
            caps = await self.resolve_goal_caps(user_id)
        return settings_to_response(caps, self._settings)

    async def resolve_goal_caps(self, user_id: str) -> GoalCaps:
        overrides = await UserRepository.get_goal_settings(user_id)
        return self._merge_caps(overrides)

    def _merge_caps(
        self, overrides: tuple[Decimal | None, int | None, int | None]
    ) -> GoalCaps:
        cost, steps, duration = overrides
        return GoalCaps(
            max_cost_usd=cost
            if cost is not None
            else self._settings.goal_max_cost_usd,
            max_steps=steps if steps is not None else self._settings.goal_max_steps,
            max_duration_seconds=duration
            if duration is not None
            else self._settings.goal_max_duration_seconds,
        )
