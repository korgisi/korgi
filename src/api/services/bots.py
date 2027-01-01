from __future__ import annotations

from typing import Any

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.bots import BotResponse, CreateBotRequest, UpdateBotRequest
from src.core.realtime import publish_bot_updated, publish_chat_updated
from src.domain.bot.models import BotWithChatState, DuplicateBotNameError
from src.domain.bot.repository import BotRepository
from src.runs.engine import RunEngine

BOT_NOT_FOUND = "Bot not found"
DUPLICATE_BOT_NAME = "A bot with this name already exists"


class BotsService:
    """CRUD and single-conversation lifecycle for user-created Korgi bots."""

    def __init__(self, engine: RunEngine) -> None:
        self._engine = engine

    @staticmethod
    def _clean_optional(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @staticmethod
    def _to_schema(item: BotWithChatState) -> BotResponse:
        row = item.bot
        return BotResponse(
            id=row.id,
            chat_id=item.chat_id,
            name=row.name,
            description=row.description,
            avatar=row.avatar,
            persona=row.persona,
            default_model_id=row.default_model_id,
            approved_mcp_server_ids=list(
                getattr(row, "approved_mcp_server_ids", None) or ()
            ),
            unread_notification_count=item.unread_notification_count,
            waiting_run_id=item.waiting_run_id,
            active_goal_status=item.active_goal_status,  # type: ignore[arg-type]
            last_activity_at=item.last_activity_at,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def list(self, user_id: str) -> list[BotResponse]:
        items = await BotRepository.list_with_chat_state(user_id)
        return [self._to_schema(item) for item in items]

    async def get(self, bot_id: str, user_id: str) -> BotResponse:
        item = await BotRepository.get_with_chat_state(bot_id, user_id)
        if item is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        return self._to_schema(item)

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
        item = await BotRepository.get_with_chat_state(row.id, user_id)
        if item is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        publish_bot_updated(user_id, row.id)
        return self._to_schema(item)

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
        if "approved_mcp_server_ids" in body.model_fields_set:
            raw_ids = body.approved_mcp_server_ids or []
            seen: set[str] = set()
            cleaned_ids: list[str] = []
            for raw_id in raw_ids:
                cleaned = raw_id.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    cleaned_ids.append(cleaned)
            fields["approved_mcp_server_ids"] = cleaned_ids

        try:
            row = await BotRepository.update_owned(
                bot_id=bot_id, user_id=user_id, fields=fields
            )
        except DuplicateBotNameError as exc:
            raise ApiError(ApiErrorCode.CONFLICT, DUPLICATE_BOT_NAME) from exc
        if row is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        item = await BotRepository.get_with_chat_state(row.id, user_id)
        if item is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        publish_bot_updated(user_id, row.id)
        if "name" in fields or "default_model_id" in fields:
            publish_chat_updated(user_id, item.chat_id)
        return self._to_schema(item)

    async def reset_conversation(self, bot_id: str, user_id: str) -> BotResponse:
        chat_ids = await BotRepository.list_chat_ids_for_bot(bot_id, user_id)
        with self._engine.reserve_chats(chat_ids) as reserved:
            if not reserved:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "Stop the active run before resetting this bot's conversation",
                )
            reset_chat_id = await BotRepository.reset_conversation(bot_id, user_id)
            if reset_chat_id is None:
                raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
            self._engine.clear_queued_state(reset_chat_id)
        item = await BotRepository.get_with_chat_state(bot_id, user_id)
        if item is None:
            raise ApiError(ApiErrorCode.NOT_FOUND, BOT_NOT_FOUND)
        publish_chat_updated(user_id, reset_chat_id)
        publish_bot_updated(user_id, bot_id)
        return self._to_schema(item)

    async def delete(self, bot_id: str, user_id: str) -> None:
        chat_ids = await BotRepository.list_chat_ids_for_bot(bot_id, user_id)
        with self._engine.reserve_chats(chat_ids) as reserved:
            if not reserved:
                raise ApiError(
                    ApiErrorCode.CONFLICT,
                    "Stop active runs in this bot's conversation before deleting the bot",
                )
            deleted = await BotRepository.delete_owned(bot_id, user_id)
            if deleted:
                for chat_id in chat_ids:
                    self._engine.clear_queued_state(chat_id)
        if deleted:
            publish_bot_updated(user_id, bot_id)
