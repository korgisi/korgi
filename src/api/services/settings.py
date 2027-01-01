from __future__ import annotations

from decimal import Decimal

from src.api.errors import ApiError, ApiErrorCode
from src.api.goal_mapping import settings_to_response
from src.api.schemas.settings import UpdateUserSettingsRequest, UserSettingsResponse
from src.core.run_limits import RunLimitOverrides, RunLimits, merge_run_limits
from src.core.settings import Settings
from src.domain.goal.models import GoalCaps
from src.domain.user.repository import UserRepository


class UserSettingsService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def get(self, user_id: str) -> UserSettingsResponse:
        goal_overrides, run_overrides, retrieval_override = (
            await UserRepository.get_settings(user_id)
        )
        return settings_to_response(
            self._merge_caps(goal_overrides),
            self._merge_run_limits(run_overrides),
            retrieval_model=self._merge_retrieval_model(retrieval_override),
            default_retrieval_model=self._settings.retrieval_model,
        )

    async def update(
        self, user_id: str, body: UpdateUserSettingsRequest
    ) -> UserSettingsResponse:
        updates: dict[str, object] = {}
        for field_name in (
            "goal_max_cost_usd",
            "goal_max_steps",
            "goal_max_duration_seconds",
            "run_max_steps",
            "run_max_cost_usd",
            "retrieval_model",
        ):
            if field_name in body.model_fields_set:
                updates[field_name] = getattr(body, field_name)

        if updates:
            updated = await UserRepository.update_settings(user_id, **updates)
            if updated is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "User not found")
            goal_overrides, run_overrides, retrieval_override = updated
        else:
            goal_overrides, run_overrides, retrieval_override = (
                await UserRepository.get_settings(user_id)
            )
        return settings_to_response(
            self._merge_caps(goal_overrides),
            self._merge_run_limits(run_overrides),
            retrieval_model=self._merge_retrieval_model(retrieval_override),
            default_retrieval_model=self._settings.retrieval_model,
        )

    async def resolve_goal_caps(self, user_id: str) -> GoalCaps:
        overrides = await UserRepository.get_goal_settings(user_id)
        return self._merge_caps(overrides)

    async def resolve_run_limits(self, user_id: str) -> RunLimits:
        overrides = await UserRepository.get_run_settings(user_id)
        return self._merge_run_limits(overrides)

    async def resolve_retrieval_model(self, user_id: str) -> str:
        override = await UserRepository.get_retrieval_model(user_id)
        return self._merge_retrieval_model(override)

    def _merge_retrieval_model(self, override: str | None) -> str:
        cleaned = (override or "").strip()
        return cleaned or self._settings.retrieval_model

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

    def _merge_run_limits(self, overrides: RunLimitOverrides) -> RunLimits:
        return merge_run_limits(self._settings.run_limits, overrides)
