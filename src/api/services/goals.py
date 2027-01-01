from __future__ import annotations

import logging
from decimal import Decimal
from uuid import uuid4

from procrastinate.exceptions import AlreadyEnqueued

from src.api.errors import ApiError, ApiErrorCode
from src.api.goal_mapping import goal_to_detail
from src.api.schemas.goals import (
    CreateGoalRequest,
    GoalDetail,
    GoalStatus,
    ResumeGoalRequest,
)
from src.api.services.settings import UserSettingsService
from src.background.queueing import defer_goal_segment, try_defer_goal_segment
from src.core.realtime import publish_chat_updated, publish_goal_updated
from src.core.run_rate_limit import RunRateLimiter
from src.core.settings import Settings
from src.db.models import Goal
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.chat_run.models import RUN_ABORTED, STOP_USER_ABORT
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.goal.models import (
    GOAL_ACTIVE_STATUSES,
    GOAL_CANCELLED,
    GOAL_PAUSE_BUDGET,
    GOAL_PAUSE_USER,
    GOAL_PAUSED,
    GoalChatBusyError,
)
from src.domain.goal.repository import GoalRepository
from src.domain.message.repository import MessageRepository
from src.runs.admission import BOT_SINGLE_CHAT_TEXT
from src.runs.engine import RunEngine
from src.runs.models import RunJob, UserMessage
from src.workflow.chat_title import NEW_CHAT_TITLE
from src.workflow.goal_progress import compute_segment_limits, serialize_goal
from src.workflow.goal_run import settle_goal_segment
from src.workflow.history import rows_to_model_messages

logger = logging.getLogger(__name__)

GOAL_NOT_FOUND = "Goal not found"
INCOGNITO_NOT_SUPPORTED = "Goal mode is not supported in incognito chats"


class GoalsService:
    def __init__(
        self,
        engine: RunEngine,
        settings: Settings,
        rate_limiter: RunRateLimiter | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._settings_service = UserSettingsService(settings)
        self._rate_limiter = rate_limiter

    async def create(
        self,
        chat_id: str,
        user_id: str,
        body: CreateGoalRequest,
        timezone: str | None = None,
    ) -> GoalDetail:
        if body.message_id is not None and await MessageRepository.message_exists(
            body.message_id
        ):
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "Message id has already been used",
            )
        existing_chat = await self._validate_chat_target(
            chat_id=chat_id,
            user_id=user_id,
            bot_id=body.bot_id,
        )
        max_concurrent = (
            self._settings.max_concurrent_runs
            if self._settings.max_concurrent_runs > 0
            else None
        )
        with self._engine.enter_chat_mutation(chat_id) as allowed:
            if not allowed:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "This conversation is currently resetting or being deleted; please try again",
                )
            if self._rate_limiter is not None:
                retry_after = self._rate_limiter.check_and_record(user_id)
                if retry_after > 0:
                    raise ApiError(
                        ApiErrorCode.RATE_LIMITED,
                        "Too many messages sent; please wait before trying again",
                        details={
                            "reason": "rate_limit",
                            "retryAfterSeconds": retry_after,
                        },
                        headers={"Retry-After": str(retry_after)},
                    )
            if (
                max_concurrent is not None
                and self._engine.active_for_chat(chat_id) is None
                and len(list(self._engine.active_runs())) >= max_concurrent
            ):
                raise ApiError(
                    ApiErrorCode.RATE_LIMITED,
                    "Too many concurrent runs in progress; wait for an active run to finish",
                    details={"reason": "concurrency_limit"},
                )
            if existing_chat is not None:
                chat = existing_chat
                chat_created = False
            else:
                chat, chat_created = await self._create_missing_chat(
                    chat_id=chat_id,
                    user_id=user_id,
                    model_id=body.model_id,
                    is_incognito=False,
                )
            caps = await self._settings_service.resolve_goal_caps(user_id)
            goal_id = str(uuid4())
            try:
                goal = await GoalRepository.create(
                    goal_id=goal_id,
                    user_id=user_id,
                    chat_id=chat.id,
                    bot_id=chat.bot_id,
                    objective=body.objective,
                    caps=caps,
                )
            except GoalChatBusyError as exc:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "This chat already has an active goal",
                ) from exc

            run_id = body.message_id or f"goal:{goal.id}:seg:1:{uuid4().hex[:8]}"
            user_parts = [{"type": "text", "text": goal.objective}]
            started = await self._engine.start(
                RunJob(
                    id=run_id,
                    chat_id=chat.id,
                    user_id=user_id,
                    messages=[{"id": run_id, "role": "user", "parts": user_parts}],
                    user_message=UserMessage(role="user", parts=user_parts),
                    kind="goal",
                    goal_id=goal.id,
                    model_id=body.model_id,
                    bot_id=chat.bot_id,
                    timezone=timezone,
                    is_incognito=False,
                    limits=compute_segment_limits(goal),
                    max_concurrent_runs=max_concurrent,
                )
            )
            if started.kind == "concurrency_limit":
                await GoalRepository.delete_unstarted(goal.id, user_id)
                if chat_created:
                    await ChatRepository.delete_if_empty(chat.id, user_id)
                raise ApiError(
                    ApiErrorCode.RATE_LIMITED,
                    "Too many concurrent runs in progress; wait for an active run to finish",
                    details={"reason": "concurrency_limit"},
                )
            publish_goal_updated(user_id, serialize_goal(goal))
            publish_chat_updated(user_id, chat.id)
            if started.kind in ("busy", "duplicate"):
                await try_defer_goal_segment(goal.id)
        return goal_to_detail(goal)

    async def create_for_message(
        self,
        *,
        chat_id: str,
        user_id: str,
        objective: str,
        model_id: str | None,
        bot_id: str | None,
        is_incognito: bool,
    ) -> Goal:
        """Create a goal record before `POST /chats/{id}/messages` starts
        segment 1 directly on `RunEngine`."""
        if is_incognito:
            raise ApiError(ApiErrorCode.BAD_REQUEST, INCOGNITO_NOT_SUPPORTED)
        cleaned = objective.strip()
        if not cleaned:
            raise ApiError(
                ApiErrorCode.VALIDATION_ERROR,
                "Goal message must include text describing the objective",
            )
        chat = await self._ensure_chat(
            chat_id=chat_id,
            user_id=user_id,
            model_id=model_id,
            bot_id=bot_id,
            is_incognito=False,
        )
        with self._engine.enter_chat_mutation(chat.id) as allowed:
            if not allowed:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "This conversation is currently resetting or being deleted; please try again",
                )
            caps = await self._settings_service.resolve_goal_caps(user_id)
            try:
                goal = await GoalRepository.create(
                    goal_id=str(uuid4()),
                    user_id=user_id,
                    chat_id=chat.id,
                    bot_id=chat.bot_id,
                    objective=cleaned,
                    caps=caps,
                )
            except GoalChatBusyError as exc:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "This chat already has an active goal",
                ) from exc
            publish_goal_updated(user_id, serialize_goal(goal))
            publish_chat_updated(user_id, chat.id)
        return goal

    async def list(
        self,
        user_id: str,
        *,
        status: GoalStatus | None = None,
        bot_id: str | None = None,
        chat_id: str | None = None,
    ) -> list[GoalDetail]:
        rows = await GoalRepository.list_for_user(
            user_id, status=status, bot_id=bot_id, chat_id=chat_id
        )
        return [goal_to_detail(row) for row in rows]

    async def get(self, goal_id: str, user_id: str) -> GoalDetail:
        goal = await GoalRepository.get_for_user(goal_id, user_id)
        if goal is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, GOAL_NOT_FOUND)
        return goal_to_detail(goal)

    async def pause(self, goal_id: str, user_id: str) -> GoalDetail:
        goal = await GoalRepository.get_for_user(goal_id, user_id)
        if goal is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, GOAL_NOT_FOUND)
        if goal.status == GOAL_PAUSED:
            await self._stop_goal_runs(goal)
            refreshed = await GoalRepository.get_for_user(goal_id, user_id) or goal
            return goal_to_detail(refreshed)
        if goal.status not in GOAL_ACTIVE_STATUSES:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Cannot pause a goal in status '{goal.status}'",
            )
        updated = await GoalRepository.mark_paused(
            goal_id, reason=GOAL_PAUSE_USER, user_id=user_id
        )
        if updated is None:
            refreshed = await GoalRepository.get_for_user(goal_id, user_id)
            if refreshed is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, GOAL_NOT_FOUND)
            await self._stop_goal_runs(refreshed)
            return goal_to_detail(refreshed)
        await self._stop_goal_runs(updated)
        refreshed = await GoalRepository.get_for_user(goal_id, user_id) or updated
        publish_goal_updated(user_id, serialize_goal(refreshed))
        publish_chat_updated(user_id, refreshed.chat_id)
        return goal_to_detail(refreshed)

    async def resume(
        self,
        goal_id: str,
        user_id: str,
        body: ResumeGoalRequest | None = None,
    ) -> GoalDetail:
        goal = await GoalRepository.get_for_user(goal_id, user_id)
        if goal is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, GOAL_NOT_FOUND)
        if goal.status != GOAL_PAUSED:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Cannot resume a goal in status '{goal.status}'",
            )

        req = body or ResumeGoalRequest()
        caps = await self._settings_service.resolve_goal_caps(user_id)
        has_explicit_bump = any(
            v is not None
            for v in (req.add_cost_usd, req.add_steps, req.add_duration_seconds)
        )
        extend_window = req.extend_budget or (
            goal.pause_reason == GOAL_PAUSE_BUDGET and not has_explicit_bump
        )
        add_cost = (
            (caps.max_cost_usd if extend_window else Decimal(0))
            + (req.add_cost_usd or Decimal(0))
        )
        add_steps = (caps.max_steps if extend_window else 0) + (req.add_steps or 0)
        add_duration = (
            (caps.max_duration_seconds if extend_window else 0)
            + (req.add_duration_seconds or 0)
        )
        try:
            resumed = await GoalRepository.resume_paused(
                goal_id,
                user_id,
                add_cost_usd=add_cost,
                add_steps=add_steps,
                add_duration_seconds=add_duration,
            )
        except GoalChatBusyError as exc:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "Another active goal already owns this chat",
            ) from exc
        if resumed is None:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                "Goal is no longer paused",
            )
        updated, rollback_snapshot = resumed
        try:
            await defer_goal_segment(updated.id)
        except AlreadyEnqueued:
            pass
        except Exception as exc:
            logger.exception(
                "Failed to queue resumed segment for goal_id=%s; restoring paused state",
                updated.id,
            )
            await GoalRepository.restore_paused(
                updated.id,
                user_id,
                **rollback_snapshot,  # type: ignore[arg-type]
            )
            raise ApiError(
                ApiErrorCode.INTERNAL_ERROR,
                "Could not schedule resumed goal segment; please try again",
            ) from exc
        publish_goal_updated(user_id, serialize_goal(updated))
        publish_chat_updated(user_id, updated.chat_id)
        return goal_to_detail(updated)

    async def cancel(self, goal_id: str, user_id: str) -> GoalDetail:
        goal = await GoalRepository.get_for_user(goal_id, user_id)
        if goal is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, GOAL_NOT_FOUND)
        if goal.status == GOAL_CANCELLED:
            await self._stop_goal_runs(goal)
            refreshed = await GoalRepository.get_for_user(goal_id, user_id) or goal
            return goal_to_detail(refreshed)
        updated = await GoalRepository.mark_cancelled(goal_id, user_id=user_id)
        if updated is None:
            raise ApiError(
                ApiErrorCode.CONFLICT,
                f"Cannot cancel a goal in status '{goal.status}'",
            )
        await self._stop_goal_runs(updated)
        refreshed = await GoalRepository.get_for_user(goal_id, user_id) or updated
        publish_goal_updated(user_id, serialize_goal(refreshed))
        publish_chat_updated(user_id, refreshed.chat_id)
        return goal_to_detail(refreshed)

    async def _stop_goal_runs(self, goal: Goal) -> None:
        active = self._engine.active_for_chat(goal.chat_id)
        if active is not None and active.goal_id == goal.id:
            self._engine.stop(active.id, goal.user_id)
        aborted_run_id = await ChatRunRepository.abort_waiting_for_goal(goal.id)
        if aborted_run_id is not None:
            run_rows = await MessageRepository.list_run_rows(aborted_run_id)
            await settle_goal_segment(
                goal.id,
                aborted_run_id,
                run_status=RUN_ABORTED,
                stop_reason=STOP_USER_ABORT,
                messages=rows_to_model_messages(run_rows),
                incognito=False,
            )

    async def _validate_chat_target(
        self,
        *,
        chat_id: str,
        user_id: str,
        bot_id: str | None,
    ):
        existing = await ChatRepository.get_chat(chat_id)
        if existing is not None:
            if existing.user_id != user_id:
                raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
            if existing.is_incognito:
                raise ApiError(ApiErrorCode.BAD_REQUEST, INCOGNITO_NOT_SUPPORTED)
            if bot_id is not None and existing.bot_id != bot_id:
                bot = await BotRepository.get_owned(bot_id, user_id)
                if bot is None:
                    raise ApiError(ApiErrorCode.NOT_FOUND, "Bot not found")
                raise ApiError(ApiErrorCode.BAD_REQUEST, BOT_SINGLE_CHAT_TEXT)
            return existing
        if bot_id is not None:
            bot = await BotRepository.get_owned(bot_id, user_id)
            if bot is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, "Bot not found")
            raise ApiError(ApiErrorCode.BAD_REQUEST, BOT_SINGLE_CHAT_TEXT)
        return None

    async def _create_missing_chat(
        self,
        *,
        chat_id: str,
        user_id: str,
        model_id: str | None,
        is_incognito: bool,
    ):
        chat, created = await ChatRepository.create_if_missing(
            chat_id=chat_id,
            user_id=user_id,
            title=NEW_CHAT_TITLE,
            model_id=model_id,
            is_incognito=is_incognito,
            bot_id=None,
        )
        if chat.user_id != user_id:
            raise ApiError(ApiErrorCode.NOT_FOUND, "Chat not found")
        if chat.is_incognito:
            raise ApiError(ApiErrorCode.BAD_REQUEST, INCOGNITO_NOT_SUPPORTED)
        return chat, created

    async def _ensure_chat(
        self,
        *,
        chat_id: str,
        user_id: str,
        model_id: str | None,
        bot_id: str | None,
        is_incognito: bool,
    ):
        existing = await self._validate_chat_target(
            chat_id=chat_id,
            user_id=user_id,
            bot_id=bot_id,
        )
        if existing is not None:
            return existing
        chat, _ = await self._create_missing_chat(
            chat_id=chat_id,
            user_id=user_id,
            model_id=model_id,
            is_incognito=is_incognito,
        )
        return chat
