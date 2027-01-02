"""In-memory bot discovery and handoff stores for deterministic agent scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.runs.models import BotHandoffEnqueueResult


@dataclass
class ScenarioBotRow:
    id: str
    user_id: str
    name: str
    description: str | None = None
    avatar: str | None = None
    persona: str | None = None
    default_model_id: str | None = None
    approved_mcp_server_ids: list[str] = field(default_factory=list)


class ScenarioBotStore:
    """In-memory stand-in for `BotRepository` during deterministic scenarios."""

    def __init__(
        self,
        bots: list[dict[str, Any]],
        *,
        user_id: str = "scenario-user",
    ) -> None:
        self._user_id = user_id
        self.rows: list[ScenarioBotRow] = []
        self.add_bots(bots)

    def add_bots(self, bots: list[dict[str, Any]]) -> None:
        for item in bots:
            idx = len(self.rows) + 1
            self.rows.append(
                ScenarioBotRow(
                    id=str(item.get("id") or f"bot-{idx}"),
                    user_id=self._user_id,
                    name=str(item["name"]),
                    description=(
                        str(item["description"])
                        if item.get("description") is not None
                        else None
                    ),
                    avatar=(
                        str(item["avatar"]) if item.get("avatar") is not None else None
                    ),
                    persona=(
                        str(item["persona"])
                        if item.get("persona") is not None
                        else None
                    ),
                    default_model_id=(
                        str(item["default_model_id"])
                        if item.get("default_model_id") is not None
                        else None
                    ),
                    approved_mcp_server_ids=[
                        str(sid)
                        for sid in (item.get("approved_mcp_server_ids") or ())
                        if sid
                    ],
                )
            )

    async def list_for_user(self, user_id: str) -> list[ScenarioBotRow]:
        return [row for row in self.rows if row.user_id == user_id]

    async def get_owned(self, bot_id: str, user_id: str) -> ScenarioBotRow | None:
        for row in self.rows:
            if row.id == bot_id and row.user_id == user_id:
                return row
        return None

    async def get_by_name(self, user_id: str, name: str) -> ScenarioBotRow | None:
        needle = name.strip().lower()
        if not needle:
            return None
        for row in self.rows:
            if row.user_id == user_id and row.name.strip().lower() == needle:
                return row
        return None


class ScenarioHandoffStore:
    """In-memory queue for `hand_off_to_bot` during deterministic scenarios."""

    def __init__(self, *, initial_consecutive: int = 0) -> None:
        self.consecutive = initial_consecutive
        self.queued: list[dict[str, Any]] = []
        self._seen_ids: set[str] = set()

    async def enqueue_bot_handoff(
        self,
        *,
        message_id: str,
        chat_id: str,
        user_id: str,
        run_id: str,
        target_bot_id: str,
        target_bot_name: str,
        message: str,
        timezone: str | None = None,
        is_incognito: bool = False,
        max_consecutive: int = 4,
    ) -> BotHandoffEnqueueResult:
        if message_id in self._seen_ids:
            return BotHandoffEnqueueResult(
                success=True,
                queued_message_id=message_id,
                created=False,
            )
        if self.consecutive >= max_consecutive:
            return BotHandoffEnqueueResult(
                success=False,
                error_code="max_bot_handoffs_exceeded",
                error=(
                    f"Maximum consecutive bot handoffs ({max_consecutive}) reached "
                    "without a user message. Wait for the user to respond before "
                    "handing off again."
                ),
            )
        self._seen_ids.add(message_id)
        self.consecutive += 1
        self.queued.append(
            {
                "id": message_id,
                "chat_id": chat_id,
                "user_id": user_id,
                "run_id": run_id,
                "target_bot_id": target_bot_id,
                "target_bot_name": target_bot_name,
                "message": message,
            }
        )
        return BotHandoffEnqueueResult(
            success=True,
            queued_message_id=message_id,
            created=True,
        )
