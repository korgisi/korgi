from __future__ import annotations

from typing import Any

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.routines import (
    CreateRoutineRequest,
    RoutineResponse,
    UpdateRoutineRequest,
)
from src.background.queueing import try_defer_routine
from src.core.realtime import publish_bot_updated
from src.db.models import Routine
from src.domain.bot.repository import BotRepository
from src.domain.routine.models import (
    InvalidCronError,
    InvalidTimezoneError,
    RoutineLimitError,
)
from src.domain.routine.repository import RoutineRepository
from src.domain.routine.schedule import (
    compute_next_run_at,
    normalize_cron,
    normalize_timezone,
)

BOT_NOT_FOUND = "Bot not found"
ROUTINE_NOT_FOUND = "Routine not found"


class RoutinesService:
    """CRUD and pause/resume lifecycle for recurring bot routines."""

    @staticmethod
    def _to_schema(row: Routine) -> RoutineResponse:
        return RoutineResponse(
            id=row.id,
            bot_id=row.bot_id,
            chat_id=row.chat_id,
            title=row.title,
            instruction=row.instruction,
            cron=row.cron,
            timezone=row.timezone,
            enabled=bool(row.enabled),
            next_run_at=row.next_run_at,
            last_run_at=row.last_run_at,
            last_run_status=row.last_run_status,  # type: ignore[arg-type]
            last_error=row.last_error,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def _require_bot_chat_id(self, bot_id: str, user_id: str) -> str:
        bot_state = await BotRepository.get_with_chat_state(bot_id, user_id)
        if bot_state is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        return bot_state.chat_id

    async def list(self, user_id: str, bot_id: str) -> list[RoutineResponse]:
        await self._require_bot_chat_id(bot_id, user_id)
        rows = await RoutineRepository.list_for_bot(user_id, bot_id)
        return [self._to_schema(row) for row in rows]

    async def create(
        self, user_id: str, bot_id: str, body: CreateRoutineRequest
    ) -> RoutineResponse:
        chat_id = await self._require_bot_chat_id(bot_id, user_id)
        try:
            normalized_cron = normalize_cron(body.cron)
            tz_name = normalize_timezone(body.timezone)
            next_run_at = (
                compute_next_run_at(normalized_cron, tz_name) if body.enabled else None
            )
            if not body.enabled:
                # Validate cadence even when created paused.
                compute_next_run_at(normalized_cron, tz_name)
        except (InvalidCronError, InvalidTimezoneError) as exc:
            raise ApiError(ApiErrorCode.VALIDATION_ERROR, str(exc)) from exc

        try:
            row = await RoutineRepository.create(
                user_id=user_id,
                bot_id=bot_id,
                chat_id=chat_id,
                title=body.title,
                instruction=body.instruction,
                cron=normalized_cron,
                timezone=tz_name,
                enabled=body.enabled,
                next_run_at=next_run_at,
            )
        except RoutineLimitError as exc:
            raise ApiError(ApiErrorCode.CONFLICT, str(exc)) from exc

        if row.enabled and row.next_run_at is not None:
            await try_defer_routine(
                row.id,
                expected_run_at=row.next_run_at,
                schedule_at=row.next_run_at,
            )
        publish_bot_updated(user_id, bot_id)
        return self._to_schema(row)

    async def update(
        self,
        routine_id: str,
        user_id: str,
        bot_id: str,
        body: UpdateRoutineRequest,
    ) -> RoutineResponse:
        await self._require_bot_chat_id(bot_id, user_id)
        existing = await RoutineRepository.get_owned(
            routine_id, user_id, bot_id=bot_id
        )
        if existing is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)

        fields: dict[str, Any] = {}
        if "title" in body.model_fields_set:
            if body.title is None:
                raise ApiError(
                    ApiErrorCode.VALIDATION_ERROR, "Routine title cannot be null"
                )
            fields["title"] = body.title
        if "instruction" in body.model_fields_set:
            if body.instruction is None:
                raise ApiError(
                    ApiErrorCode.VALIDATION_ERROR, "Routine instruction cannot be null"
                )
            fields["instruction"] = body.instruction

        new_cron = existing.cron
        new_tz = existing.timezone
        new_enabled = bool(existing.enabled)
        recompute_schedule = False

        try:
            if "cron" in body.model_fields_set:
                if body.cron is None:
                    raise ApiError(
                        ApiErrorCode.VALIDATION_ERROR, "Routine cron cannot be null"
                    )
                new_cron = normalize_cron(body.cron)
                fields["cron"] = new_cron
                recompute_schedule = True
            if "timezone" in body.model_fields_set:
                new_tz = normalize_timezone(body.timezone)
                fields["timezone"] = new_tz
                recompute_schedule = True
            if "enabled" in body.model_fields_set:
                if body.enabled is None:
                    raise ApiError(
                        ApiErrorCode.VALIDATION_ERROR,
                        "Routine enabled flag cannot be null",
                    )
                new_enabled = body.enabled
                fields["enabled"] = new_enabled
                recompute_schedule = True

            if recompute_schedule:
                computed = compute_next_run_at(new_cron, new_tz)
                fields["next_run_at"] = computed if new_enabled else None
        except (InvalidCronError, InvalidTimezoneError) as exc:
            raise ApiError(ApiErrorCode.VALIDATION_ERROR, str(exc)) from exc

        updated = await RoutineRepository.update_owned(
            routine_id, user_id, bot_id=bot_id, fields=fields
        )
        if updated is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)

        if recompute_schedule and updated.enabled and updated.next_run_at is not None:
            await try_defer_routine(
                updated.id,
                expected_run_at=updated.next_run_at,
                schedule_at=updated.next_run_at,
            )
        publish_bot_updated(user_id, bot_id)
        return self._to_schema(updated)

    async def pause(
        self, routine_id: str, user_id: str, bot_id: str
    ) -> RoutineResponse:
        await self._require_bot_chat_id(bot_id, user_id)
        updated = await RoutineRepository.update_owned(
            routine_id,
            user_id,
            bot_id=bot_id,
            fields={"enabled": False, "next_run_at": None},
        )
        if updated is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)
        publish_bot_updated(user_id, bot_id)
        return self._to_schema(updated)

    async def resume(
        self, routine_id: str, user_id: str, bot_id: str
    ) -> RoutineResponse:
        await self._require_bot_chat_id(bot_id, user_id)
        existing = await RoutineRepository.get_owned(
            routine_id, user_id, bot_id=bot_id
        )
        if existing is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)
        try:
            next_run_at = compute_next_run_at(existing.cron, existing.timezone)
        except (InvalidCronError, InvalidTimezoneError) as exc:
            raise ApiError(ApiErrorCode.VALIDATION_ERROR, str(exc)) from exc
        updated = await RoutineRepository.update_owned(
            routine_id,
            user_id,
            bot_id=bot_id,
            fields={"enabled": True, "next_run_at": next_run_at},
        )
        if updated is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)
        if updated.next_run_at is not None:
            await try_defer_routine(
                updated.id,
                expected_run_at=updated.next_run_at,
                schedule_at=updated.next_run_at,
            )
        publish_bot_updated(user_id, bot_id)
        return self._to_schema(updated)

    async def delete(self, routine_id: str, user_id: str, bot_id: str) -> None:
        await self._require_bot_chat_id(bot_id, user_id)
        deleted = await RoutineRepository.delete_owned(
            routine_id, user_id, bot_id=bot_id
        )
        if not deleted:
            raise ApiError(ApiErrorCode.NOT_FOUND, ROUTINE_NOT_FOUND)
        publish_bot_updated(user_id, bot_id)
