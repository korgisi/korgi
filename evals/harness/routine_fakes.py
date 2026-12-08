"""In-memory fake RoutineRepository for deterministic agent scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from src.domain.routine.models import MAX_ROUTINES_PER_BOT, RoutineLimitError
from src.domain.routine.schedule import compute_next_run_at


@dataclass
class FakeRoutineRow:
    id: str
    user_id: str
    bot_id: str
    chat_id: str
    title: str
    instruction: str
    cron: str
    timezone: str
    enabled: bool = True
    next_run_at: datetime | None = None
    last_run_at: datetime | None = None
    last_run_status: str | None = None
    last_error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class ScenarioRoutineStore:
    """In-memory stand-in for `RoutineRepository` inside scenarios."""

    def __init__(
        self,
        initial: list[dict[str, Any]] | None = None,
        *,
        default_user_id: str = "scenario-user",
        default_bot_id: str = "scenario-bot",
        default_chat_id: str = "scenario-thread",
        max_routines: int | None = None,
    ) -> None:
        self.rows: list[FakeRoutineRow] = []
        self._max_routines = max_routines
        for item in initial or []:
            cron = str(item.get("cron", "0 8 * * 1-5"))
            tz = str(item.get("timezone", "UTC"))
            enabled = bool(item.get("enabled", True))
            next_run = compute_next_run_at(cron, tz) if enabled else None
            self.rows.append(
                FakeRoutineRow(
                    id=str(item["id"]),
                    user_id=str(item.get("user_id", default_user_id)),
                    bot_id=str(item.get("bot_id", default_bot_id)),
                    chat_id=str(item.get("chat_id", default_chat_id)),
                    title=str(item["title"]),
                    instruction=str(item.get("instruction", "Run routine.")),
                    cron=cron,
                    timezone=tz,
                    enabled=enabled,
                    next_run_at=next_run,
                )
            )

    async def list_for_bot(self, user_id: str, bot_id: str) -> list[FakeRoutineRow]:
        return [
            row for row in self.rows if row.user_id == user_id and row.bot_id == bot_id
        ]

    async def get_owned(
        self, routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> FakeRoutineRow | None:
        for row in self.rows:
            if row.id == routine_id and row.user_id == user_id:
                if bot_id is None or row.bot_id == bot_id:
                    return row
        return None

    async def create(
        self,
        *,
        user_id: str,
        bot_id: str,
        chat_id: str,
        title: str,
        instruction: str,
        cron: str,
        timezone: str,
        enabled: bool,
        next_run_at: datetime | None,
        routine_id: str | None = None,
        max_routines: int = MAX_ROUTINES_PER_BOT,
    ) -> FakeRoutineRow:
        if routine_id is not None:
            for row in self.rows:
                if (
                    row.id == routine_id
                    and row.user_id == user_id
                    and row.bot_id == bot_id
                ):
                    return row
        effective_limit = (
            self._max_routines if self._max_routines is not None else max_routines
        )
        bot_count = sum(
            1 for row in self.rows if row.user_id == user_id and row.bot_id == bot_id
        )
        if bot_count >= effective_limit:
            raise RoutineLimitError(
                f"Maximum of {effective_limit} routines per bot reached."
            )
        row = FakeRoutineRow(
            id=routine_id or str(uuid4()),
            user_id=user_id,
            bot_id=bot_id,
            chat_id=chat_id,
            title=title,
            instruction=instruction,
            cron=cron,
            timezone=timezone,
            enabled=enabled,
            next_run_at=next_run_at if enabled else None,
        )
        self.rows.append(row)
        return row

    async def update_owned(
        self,
        routine_id: str,
        user_id: str,
        *,
        bot_id: str | None = None,
        fields: dict[str, Any],
        recompute_schedule: bool = False,
    ) -> FakeRoutineRow | None:
        row = await self.get_owned(routine_id, user_id, bot_id=bot_id)
        if row is None:
            return None
        computed_next: datetime | None = None
        if recompute_schedule:
            candidate_cron = str(fields.get("cron", row.cron))
            candidate_tz = str(fields.get("timezone", row.timezone))
            candidate_enabled = bool(fields.get("enabled", row.enabled))
            computed = compute_next_run_at(candidate_cron, candidate_tz)
            computed_next = computed if candidate_enabled else None
        for key, value in fields.items():
            setattr(row, key, value)
        if recompute_schedule:
            row.next_run_at = computed_next
        row.updated_at = datetime.now(UTC)
        return row

    async def resume_owned(
        self, routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> FakeRoutineRow | None:
        return await self.update_owned(
            routine_id,
            user_id,
            bot_id=bot_id,
            fields={"enabled": True},
            recompute_schedule=True,
        )

    async def delete_owned(
        self, routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        for idx, row in enumerate(self.rows):
            if row.id == routine_id and row.user_id == user_id:
                if bot_id is None or row.bot_id == bot_id:
                    self.rows.pop(idx)
                    return True
        return False
