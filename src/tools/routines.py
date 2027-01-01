from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunContext

from src.background.queueing import try_defer_routine
from src.core.realtime import publish_bot_updated
from src.deps import RunDeps
from src.domain.bot.repository import BotRepository
from src.domain.chat_run.models import TRIGGER_SCHEDULED
from src.domain.routine.models import (
    InvalidCronError,
    InvalidTimezoneError,
    MAX_ROUTINE_CRON_CHARS,
    MAX_ROUTINE_INSTRUCTION_CHARS,
    MAX_ROUTINE_TIMEZONE_CHARS,
    MAX_ROUTINE_TITLE_CHARS,
    RoutineLimitError,
)
from src.domain.routine.repository import RoutineRepository
from src.domain.routine.schedule import (
    compute_next_run_at,
    normalize_cron,
    normalize_timezone,
)
from src.tools.idempotency import tool_idempotency_key
from src.workflow.events import emit_routine_event

logger = logging.getLogger(__name__)


class RoutineItemView(BaseModel):
    id: str
    title: str
    instruction: str
    cron: str
    timezone: str
    enabled: bool
    next_run_at: str | None = None
    last_run_at: str | None = None
    last_run_status: str | None = None


class RoutineSuccess(BaseModel):
    success: Literal[True] = True
    action: Literal["list", "create", "update", "pause", "resume", "delete"]
    routine: RoutineItemView | None = None
    routines: list[RoutineItemView] | None = None
    deleted_id: str | None = None


class RoutineError(BaseModel):
    success: Literal[False] = False
    error: str
    message: str


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def _to_view(row: Any) -> RoutineItemView:
    return RoutineItemView(
        id=row.id,
        title=row.title,
        instruction=row.instruction,
        cron=row.cron,
        timezone=row.timezone,
        enabled=bool(row.enabled),
        next_run_at=_iso(row.next_run_at),
        last_run_at=_iso(row.last_run_at),
        last_run_status=row.last_run_status,
    )


def _to_event_payload(row: Any) -> dict[str, object]:
    return {
        "id": row.id,
        "botId": row.bot_id,
        "chatId": row.chat_id,
        "title": row.title,
        "instruction": row.instruction,
        "cron": row.cron,
        "timezone": row.timezone,
        "enabled": bool(row.enabled),
        "nextRunAt": _iso(row.next_run_at),
        "lastRunAt": _iso(row.last_run_at),
        "lastRunStatus": row.last_run_status,
    }


async def _emit_and_publish(
    ctx: RunContext[RunDeps],
    *,
    action: str,
    user_id: str,
    bot_id: str,
    payload: dict[str, object],
) -> None:
    publish_bot_updated(user_id, bot_id)
    if ctx.deps.event_queue is not None:
        await emit_routine_event(
            ctx.deps.event_queue,
            action=action,
            routine=payload,
            run_id=ctx.deps.run_id,
        )


async def routine(
    ctx: RunContext[RunDeps],
    action: Annotated[
        Literal["list", "create", "update", "pause", "resume", "delete"],
        Field(
            description=(
                "Operation on this bot's recurring routines: 'list' to inspect all "
                "routines, 'create' to add a recurring schedule, 'update' to change "
                "title/instruction/cron/timezone, 'pause' to suspend future runs, "
                "'resume' to re-enable a paused routine, or 'delete' to remove it."
            )
        ),
    ],
    routine_id: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Identifier of an existing routine (required for 'update', 'pause', "
                "'resume', and 'delete'). Call 'list' first if you do not know the id."
            ),
        ),
    ] = None,
    title: Annotated[
        str | None,
        Field(
            default=None,
            max_length=MAX_ROUTINE_TITLE_CHARS,
            description=(
                "Short user-facing name for the routine, e.g. 'Morning briefing' "
                "(required for 'create', optional for 'update')."
            ),
        ),
    ] = None,
    instruction: Annotated[
        str | None,
        Field(
            default=None,
            max_length=MAX_ROUTINE_INSTRUCTION_CHARS,
            description=(
                "Exact task instruction this bot will execute on every scheduled "
                "occurrence (required for 'create', optional for 'update')."
            ),
        ),
    ] = None,
    cron: Annotated[
        str | None,
        Field(
            default=None,
            max_length=MAX_ROUTINE_CRON_CHARS,
            description=(
                "Standard 5-field cron expression (minute hour day-of-month month "
                "day-of-week), e.g. '0 8 * * 1-5' for weekdays at 8:00 AM. Minimum "
                "cadence is every 5 minutes (required for 'create', optional for 'update')."
            ),
        ),
    ] = None,
    timezone: Annotated[
        str | None,
        Field(
            default=None,
            max_length=MAX_ROUTINE_TIMEZONE_CHARS,
            description=(
                "Optional IANA timezone name like 'Europe/London' or 'America/New_York'. "
                "Defaults to the user's timezone from your instructions (or UTC)."
            ),
        ),
    ] = None,
) -> RoutineSuccess | RoutineError:
    """Manage this bot's persistent recurring routines.

    Use this instead of `schedule_follow_up` whenever the user asks for a
    recurring schedule (daily, weekdays, weekly, every N hours, etc.).
    Use `schedule_follow_up` only for one-shot reminders or delayed checks.

    For `action='create'`, provide `title`, `instruction` (the full task prompt
    the bot will execute on every occurrence), and `cron` (5-field cron).

    After creating, updating, pausing, resuming, or deleting a routine, confirm
    the change concisely without also executing the routine's task right now
    (unless the user explicitly asked for an immediate run too).
    """
    if ctx.deps.incognito:
        return RoutineError(
            error="routine_disabled_in_incognito",
            message="Routines are disabled in incognito chats.",
        )
    if not ctx.deps.bot_id:
        return RoutineError(
            error="routine_requires_bot",
            message="Routines can only be managed inside a bot conversation.",
        )
    user_id = ctx.deps.resource_id
    if not user_id:
        return RoutineError(
            error="missing_user_id",
            message="Missing user id.",
        )
    bot_id = ctx.deps.bot_id

    if action == "list":
        rows = await RoutineRepository.list_for_bot(user_id, bot_id)
        return RoutineSuccess(
            action="list",
            routines=[_to_view(row) for row in rows],
        )

    if action in ("create", "update", "resume") and (
        ctx.deps.trigger == TRIGGER_SCHEDULED
    ):
        return RoutineError(
            error="routine_restricted_in_scheduled_run",
            message=(
                "Creating, updating, or resuming routines is restricted during "
                "scheduled runs."
            ),
        )

    if action == "create":
        cleaned_title = (title or "").strip()
        cleaned_instruction = (instruction or "").strip() or cleaned_title
        if not cleaned_title:
            return RoutineError(
                error="title_required",
                message="Provide a non-empty title when creating a routine.",
            )
        if not cron or not cron.strip():
            return RoutineError(
                error="cron_required",
                message="Provide a 5-field cron expression when creating a routine.",
            )
        try:
            normalized_cron = normalize_cron(cron)
            tz_name = normalize_timezone(timezone or ctx.deps.timezone)
            next_run_at = compute_next_run_at(normalized_cron, tz_name)
        except InvalidCronError as exc:
            return RoutineError(error="invalid_cron", message=str(exc))
        except InvalidTimezoneError as exc:
            return RoutineError(error="invalid_timezone", message=str(exc))

        bot_state = await BotRepository.get_with_chat_state(bot_id, user_id)
        if bot_state is None:
            return RoutineError(
                error="bot_not_found",
                message="Bot not found.",
            )

        row_id = tool_idempotency_key(
            "routine_create", ctx.deps.run_id, getattr(ctx, "tool_call_id", None)
        )
        try:
            created = await RoutineRepository.create(
                user_id=user_id,
                bot_id=bot_id,
                chat_id=bot_state.chat_id,
                title=cleaned_title,
                instruction=cleaned_instruction,
                cron=normalized_cron,
                timezone=tz_name,
                enabled=True,
                next_run_at=next_run_at,
                routine_id=row_id,
            )
        except RoutineLimitError as exc:
            return RoutineError(error="routine_limit_reached", message=str(exc))

        if created.enabled and created.next_run_at is not None:
            await try_defer_routine(
                created.id,
                expected_run_at=created.next_run_at,
                schedule_at=created.next_run_at,
            )
        await _emit_and_publish(
            ctx,
            action="create",
            user_id=user_id,
            bot_id=bot_id,
            payload=_to_event_payload(created),
        )
        return RoutineSuccess(action="create", routine=_to_view(created))

    cleaned_id = (routine_id or "").strip()
    if not cleaned_id:
        return RoutineError(
            error="routine_id_required",
            message=f"Provide routine_id when action is '{action}'.",
        )

    existing = await RoutineRepository.get_owned(cleaned_id, user_id, bot_id=bot_id)
    if existing is None:
        return RoutineError(
            error="routine_not_found",
            message=f"No routine found with id '{cleaned_id}'.",
        )

    if action == "delete":
        payload = _to_event_payload(existing)
        await RoutineRepository.delete_owned(cleaned_id, user_id, bot_id=bot_id)
        await _emit_and_publish(
            ctx,
            action="delete",
            user_id=user_id,
            bot_id=bot_id,
            payload=payload,
        )
        return RoutineSuccess(action="delete", deleted_id=cleaned_id)

    if action == "pause":
        updated = await RoutineRepository.update_owned(
            cleaned_id,
            user_id,
            bot_id=bot_id,
            fields={"enabled": False, "next_run_at": None},
        )
        if updated is None:
            return RoutineError(
                error="routine_not_found",
                message=f"No routine found with id '{cleaned_id}'.",
            )
        await _emit_and_publish(
            ctx,
            action="pause",
            user_id=user_id,
            bot_id=bot_id,
            payload=_to_event_payload(updated),
        )
        return RoutineSuccess(action="pause", routine=_to_view(updated))

    if action == "resume":
        try:
            updated = await RoutineRepository.resume_owned(
                cleaned_id, user_id, bot_id=bot_id
            )
        except InvalidCronError as exc:
            return RoutineError(error="invalid_cron", message=str(exc))
        except InvalidTimezoneError as exc:
            return RoutineError(error="invalid_timezone", message=str(exc))
        if updated is None:
            return RoutineError(
                error="routine_not_found",
                message=f"No routine found with id '{cleaned_id}'.",
            )
        if updated.next_run_at is not None:
            await try_defer_routine(
                updated.id,
                expected_run_at=updated.next_run_at,
                schedule_at=updated.next_run_at,
            )
        await _emit_and_publish(
            ctx,
            action="resume",
            user_id=user_id,
            bot_id=bot_id,
            payload=_to_event_payload(updated),
        )
        return RoutineSuccess(action="resume", routine=_to_view(updated))

    # action == "update"
    fields: dict[str, Any] = {}
    if title is not None:
        cleaned_title = title.strip()
        if not cleaned_title:
            return RoutineError(
                error="title_required",
                message="Routine title cannot be empty.",
            )
        fields["title"] = cleaned_title
    if instruction is not None:
        cleaned_instruction = instruction.strip()
        if not cleaned_instruction:
            return RoutineError(
                error="instruction_required",
                message="Routine instruction cannot be empty.",
            )
        fields["instruction"] = cleaned_instruction

    schedule_changed = False
    try:
        if cron is not None:
            fields["cron"] = normalize_cron(cron)
            schedule_changed = True
        if timezone is not None:
            fields["timezone"] = normalize_timezone(timezone)
            schedule_changed = True
    except InvalidCronError as exc:
        return RoutineError(error="invalid_cron", message=str(exc))
    except InvalidTimezoneError as exc:
        return RoutineError(error="invalid_timezone", message=str(exc))

    if not fields:
        return RoutineError(
            error="no_fields_to_update",
            message="Provide at least one field to update (title, instruction, cron, or timezone).",
        )

    try:
        updated = await RoutineRepository.update_owned(
            cleaned_id,
            user_id,
            bot_id=bot_id,
            fields=fields,
            recompute_schedule=schedule_changed,
        )
    except InvalidCronError as exc:
        return RoutineError(error="invalid_cron", message=str(exc))
    except InvalidTimezoneError as exc:
        return RoutineError(error="invalid_timezone", message=str(exc))
    if updated is None:
        return RoutineError(
            error="routine_not_found",
            message=f"No routine found with id '{cleaned_id}'.",
        )
    if schedule_changed and updated.enabled and updated.next_run_at is not None:
        await try_defer_routine(
            updated.id,
            expected_run_at=updated.next_run_at,
            schedule_at=updated.next_run_at,
        )
    await _emit_and_publish(
        ctx,
        action="update",
        user_id=user_id,
        bot_id=bot_id,
        payload=_to_event_payload(updated),
    )
    return RoutineSuccess(action="update", routine=_to_view(updated))
