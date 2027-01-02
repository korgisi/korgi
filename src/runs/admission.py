"""Admission of a run: the chat exists and belongs to the user, the model is
resolved dynamically, uploads are claimed and attachments processed."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.background.queueing import defer_chat_title
from src.core.chat_model import chat_model_id, to_openrouter_model
from src.core.messages import (
    AttachmentNotAllowed,
    claim_uploads,
    extract_last_user_message,
    process_attachments,
)
from src.core.quotes import format_quoted_prompt
from src.db.models import Bot
from src.domain.bot.repository import BotRepository
from src.domain.chat.repository import ChatRepository
from src.domain.goal.models import GOAL_ACTIVE
from src.domain.goal.repository import GoalRepository
from src.runs.models import RunJob
from src.workflow.chat_title import NEW_CHAT_TITLE, message_text

logger = logging.getLogger(__name__)

CHAT_NOT_FOUND_TEXT = "Chat not found"
BOT_NOT_FOUND_TEXT = "Bot not found"
BOT_SINGLE_CHAT_TEXT = "Bots have a single conversation; use the bot's chatId"
BOT_INCOGNITO_NOT_SUPPORTED_TEXT = "Incognito mode is not supported in bot conversations"
GOAL_NOT_ACTIVE_TEXT = "Goal is no longer active"
ATTACHMENT_NOT_FOUND_TEXT = "Attachment not found"
ATTACHMENT_FAILED_TEXT = "Attachment processing failed for this request."


@dataclass(frozen=True)
class Admitted:
    prompt: str
    chat_model: str
    incognito: bool
    bot_id: str | None = None
    bot_name: str | None = None
    bot_persona: str | None = None


@dataclass(frozen=True)
class Rejected:
    reason: str
    text: str


class AttachmentProcessingFailed(Exception):
    """Attachment processing failed while preparing a queued or answer message."""


async def prepare_user_prompt(
    messages: list[dict], chat_id: str, user_id: str
) -> str:
    """Claim uploads, process attachments and return the prompt text for a user
    message. Raises `AttachmentNotAllowed` when an upload key is invalid, or
    `AttachmentProcessingFailed` when processing fails."""
    claimed = await claim_uploads(messages, chat_id, user_id)
    try:
        processed = await process_attachments(claimed, chat_id, user_id)
    except AttachmentNotAllowed:
        raise
    except Exception as exc:
        logger.exception("Failed to process attachments for chat_id=%s", chat_id)
        raise AttachmentProcessingFailed(ATTACHMENT_FAILED_TEXT) from exc
    return extract_last_user_message(processed)


async def _load_bot(bot_id: str | None, user_id: str) -> Bot | None:
    if not bot_id:
        return None
    return await BotRepository.get_owned(bot_id, user_id)


async def admit_run(job: RunJob) -> Admitted | Rejected:
    user_parts = job.user_message.parts if job.user_message else None

    requested_bot: Bot | None = None
    # A user's turn creates a regular chat on first use; bots already own their
    # single canonical chat, and scheduled/queued runs require an existing chat.
    created = False
    if job.kind == "chat" and not job.from_queue and job.bot_id is None:
        chat, created = await ChatRepository.create_if_missing(
            chat_id=job.chat_id,
            user_id=job.user_id,
            title=NEW_CHAT_TITLE,
            model_id=job.model_id,
            is_incognito=job.is_incognito,
            bot_id=None,
        )
    else:
        chat = await ChatRepository.get_chat(job.chat_id)
        if (
            job.kind == "chat"
            and not job.from_queue
            and job.bot_id is not None
            and (chat is None or chat.user_id != job.user_id or chat.bot_id != job.bot_id)
        ):
            requested_bot = await _load_bot(job.bot_id, job.user_id)
            if requested_bot is None:
                return Rejected("bot_not_found", BOT_NOT_FOUND_TEXT)
            return Rejected("bot_single_chat", BOT_SINGLE_CHAT_TEXT)
    if chat is None or chat.user_id != job.user_id:
        return Rejected("chat_not_found", CHAT_NOT_FOUND_TEXT)

    if job.bot_id is not None and chat.bot_id != job.bot_id:
        requested_bot = await _load_bot(job.bot_id, job.user_id)
        if requested_bot is None:
            return Rejected("bot_not_found", BOT_NOT_FOUND_TEXT)
        return Rejected("bot_single_chat", BOT_SINGLE_CHAT_TEXT)

    if job.goal_id is not None:
        goal = await GoalRepository.get(job.goal_id)
        if goal is None or goal.chat_id != chat.id or goal.status != GOAL_ACTIVE:
            return Rejected("goal_not_active", GOAL_NOT_ACTIVE_TEXT)

    bot: Bot | None
    effective_bot_id: str | None
    if job.target_bot_id is not None:
        bot = await _load_bot(job.target_bot_id, job.user_id)
        if bot is None:
            return Rejected("bot_not_found", BOT_NOT_FOUND_TEXT)
        effective_bot_id = bot.id
    elif chat.bot_id is None:
        bot = None
        effective_bot_id = None
    elif requested_bot is not None and requested_bot.id == chat.bot_id:
        bot = requested_bot
        effective_bot_id = chat.bot_id
    else:
        bot = await _load_bot(chat.bot_id, job.user_id)
        effective_bot_id = chat.bot_id

    if chat.bot_id is not None and job.is_incognito:
        return Rejected("incognito_not_supported", BOT_INCOGNITO_NOT_SUPPORTED_TEXT)

    incognito = chat.is_incognito or job.is_incognito
    explicit_model = job.model_id.strip() if isinstance(job.model_id, str) and job.model_id.strip() else None

    if job.from_queue:
        if explicit_model is not None and chat.model_id != explicit_model:
            await ChatRepository.set_model(chat.id, explicit_model)
        if job.target_bot_id is not None and bot is not None:
            resolved_model = chat_model_id(
                explicit_model or bot.default_model_id or chat.model_id
            )
        else:
            resolved_model = chat_model_id(
                explicit_model
                or chat.model_id
                or (bot.default_model_id if bot is not None else None)
            )
        prompt = (
            job.prompt
            if job.prompt is not None
            else extract_last_user_message(job.messages)
        )
        return Admitted(
            prompt=prompt,
            chat_model=to_openrouter_model(resolved_model),
            incognito=incognito,
            bot_id=effective_bot_id,
            bot_name=bot.name if bot is not None else None,
            bot_persona=bot.persona if bot is not None else None,
        )

    if job.kind in ("chat", "goal"):
        if not created and explicit_model is not None and chat.model_id != explicit_model:
            await ChatRepository.set_model(chat.id, explicit_model)
        if job.target_bot_id is not None and bot is not None:
            resolved_model = chat_model_id(
                explicit_model or bot.default_model_id or chat.model_id
            )
        else:
            resolved_model = chat_model_id(
                explicit_model
                or chat.model_id
                or (bot.default_model_id if bot is not None else None)
            )
        # Incognito chats never show up in a listing, and bot chats keep their bot's name.
        should_title = created or (
            job.kind == "goal"
            and chat.title == NEW_CHAT_TITLE
            and (user_parts or job.messages)
        )
        if should_title and not incognito and chat.bot_id is None:
            await defer_chat_title(
                chat_id=chat.id,
                user_id=job.user_id,
                text=message_text(user_parts)
                or extract_last_user_message(job.messages),
            )
    else:
        resolved_model = chat_model_id(
            chat.model_id or (bot.default_model_id if bot is not None else None)
        )

    try:
        messages = await claim_uploads(job.messages, chat.id, job.user_id)
    except AttachmentNotAllowed:
        return Rejected("attachment_not_found", ATTACHMENT_NOT_FOUND_TEXT)

    try:
        processed = await process_attachments(messages, job.chat_id, job.user_id)
    except Exception:
        logger.exception(
            "Failed to process attachments for chat_id=%s run_id=%s",
            job.chat_id,
            job.id,
        )
        return Rejected("attachment_failed", ATTACHMENT_FAILED_TEXT)

    prompt = extract_last_user_message(processed)
    if job.quote is not None:
        prompt = format_quoted_prompt(
            prompt, job.quote.to_turn(), incognito=incognito
        )

    return Admitted(
        prompt=prompt,
        chat_model=to_openrouter_model(resolved_model),
        incognito=incognito,
        bot_id=effective_bot_id,
        bot_name=bot.name if bot is not None else None,
        bot_persona=bot.persona if bot is not None else None,
    )
