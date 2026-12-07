"""In-memory fake RoutineRepository for deterministic agent scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from src.domain.routine.models import MAX_ROUTINES_PER_BOT, RoutineLimitError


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

    def __init__(self) -> None:
        self.rows: list[FakeRoutineRow] = []

    async def list_for_bot(self, user_id: str, bot_id: str) -> list[FakeRoutineRow]:
        return [
            row
            for row in self.rows
            if row.user_id == user_id and row.bot_id == bot_id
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
        bot_count = sum(
            1 for row in self.rows if row.user_id == user_id and row.bot_id == bot_id
        )
        if bot_count >= max_routines:
            raise RoutineLimitError(
                f"Maximum of {max_routines} routines per bot reached."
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
    ) -> FakeRoutineRow | None:
        row = await self.get_owned(routine_id, user_id, bot_id=bot_id)
        if row is None:
            return None
        for key, value in fields.items():
            setattr(row, key, value)
        row.updated_at = datetime.now(UTC)
        return row

    async def delete_owned(
        self, routine_id: str, user_id: str, *, bot_id: str | None = None
    ) -> bool:
        for idx, row in enumerate(self.rows):
            if row.id == routine_id and row.user_id == user_id:
                if bot_id is None or row.bot_id == bot_id:
                    self.rows.pop(idx)
                    return True
        return False
