from __future__ import annotations

from typing import Any

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.bots import BotResponse, CreateBotRequest, UpdateBotRequest
from src.core.realtime import publish_bot_updated
from src.db.models import Bot
from src.domain.bot.models import DuplicateBotNameError
from src.domain.bot.repository import BotRepository
from src.runs.engine import RunEngine

BOT_NOT_FOUND = "Bot not found"
DUPLICATE_BOT_NAME = "A bot with this name already exists"


class BotsService:
    """CRUD and lifecycle for user-created Korgi bots."""

    def __init__(self, engine: RunEngine) -> None:
        self._engine = engine

    @staticmethod
    def _clean_optional(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @staticmethod
    def _to_schema(row: Bot) -> BotResponse:
        return BotResponse(
            id=row.id,
            name=row.name,
            description=row.description,
            avatar=row.avatar,
            persona=row.persona,
            default_model_id=row.default_model_id,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def list(self, user_id: str) -> list[BotResponse]:
        rows = await BotRepository.list_for_user(user_id)
        return [self._to_schema(row) for row in rows]

    async def get(self, bot_id: str, user_id: str) -> BotResponse:
        row = await BotRepository.get_owned(bot_id, user_id)
        if row is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        return self._to_schema(row)

    async def create(self, user_id: str, body: CreateBotRequest) -> BotResponse:
        try:
            row = await BotRepository.create(
                user_id=user_id,
                name=body.name,
                description=self._clean_optional(body.description),
                avatar=self._clean_optional(body.avatar),
                persona=body.persona if body.persona else None,
                default_model_id=self._clean_optional(body.default_model_id),
            )
        except DuplicateBotNameError as exc:
            raise ApiError(ApiErrorCode.CONFLICT, DUPLICATE_BOT_NAME) from exc
        publish_bot_updated(user_id, row.id)
        return self._to_schema(row)

    async def update(
        self, bot_id: str, user_id: str, body: UpdateBotRequest
    ) -> BotResponse:
        fields: dict[str, Any] = {}
        if "name" in body.model_fields_set:
            if body.name is None:
                raise ApiError(
                    ApiErrorCode.VALIDATION_ERROR, "Bot name cannot be null"
                )
            fields["name"] = body.name
        if "description" in body.model_fields_set:
            fields["description"] = self._clean_optional(body.description)
        if "avatar" in body.model_fields_set:
            fields["avatar"] = self._clean_optional(body.avatar)
        if "persona" in body.model_fields_set:
            fields["persona"] = body.persona if body.persona else None
        if "default_model_id" in body.model_fields_set:
            fields["default_model_id"] = self._clean_optional(body.default_model_id)

        try:
            row = await BotRepository.update_owned(
                bot_id=bot_id, user_id=user_id, fields=fields
            )
        except DuplicateBotNameError as exc:
            raise ApiError(ApiErrorCode.CONFLICT, DUPLICATE_BOT_NAME) from exc
        if row is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        publish_bot_updated(user_id, row.id)
        return self._to_schema(row)

    async def delete(self, bot_id: str, user_id: str) -> None:
        chat_ids = await BotRepository.list_chat_ids_for_bot(bot_id, user_id)
        for chat_id in chat_ids:
            active = self._engine.active_for_chat(chat_id)
            if active is not None and active.user_id == user_id:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "Stop active runs in this bot's chats before deleting the bot",
                )
        if await BotRepository.delete_owned(bot_id, user_id):
            publish_bot_updated(user_id, bot_id)
