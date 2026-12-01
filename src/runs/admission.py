"""Admission of a run: the chat exists and belongs to the user, the model is
set, uploads are claimed and attachments processed."""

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
from src.domain.chat.repository import ChatRepository
from src.runs.models import RunJob
from src.workflow.chat_title import NEW_CHAT_TITLE, message_text

logger = logging.getLogger(__name__)

CHAT_NOT_FOUND_TEXT = "Chat not found"
ATTACHMENT_NOT_FOUND_TEXT = "Attachment not found"
ATTACHMENT_FAILED_TEXT = "Attachment processing failed for this request."


@dataclass(frozen=True)
class Admitted:
    prompt: str
    chat_model: str
    incognito: bool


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


async def admit_run(job: RunJob) -> Admitted | Rejected:
    user_parts = job.user_message.parts if job.user_message else None

    # A user's turn creates the chat on first use; scheduled and queued runs need it.
    created = False
    if job.kind == "chat" and not job.from_queue:
        model_id = chat_model_id(job.model_id)
        chat, created = await ChatRepository.create_if_missing(
            chat_id=job.chat_id,
            user_id=job.user_id,
            title=NEW_CHAT_TITLE,
            model_id=model_id,
            is_incognito=job.is_incognito,
        )
    else:
        chat = await ChatRepository.get_chat(job.chat_id)
    if chat is None or chat.user_id != job.user_id:
        return Rejected("chat_not_found", CHAT_NOT_FOUND_TEXT)

    incognito = chat.is_incognito or job.is_incognito
    if job.from_queue:
        model_id = chat_model_id(job.model_id or chat.model_id)
        if job.model_id is not None and chat.model_id != model_id:
            await ChatRepository.set_model(chat.id, model_id)
        prompt = (
            job.prompt
            if job.prompt is not None
            else extract_last_user_message(job.messages)
        )
        return Admitted(
            prompt=prompt,
            chat_model=to_openrouter_model(model_id),
            incognito=incognito,
        )

    if job.kind == "chat":
        if not created and chat.model_id != model_id:
            await ChatRepository.set_model(chat.id, model_id)
        # Incognito chats never show up in a listing, so no title.
        if created and not incognito:
            await defer_chat_title(
                chat_id=chat.id,
                user_id=job.user_id,
                text=message_text(user_parts)
                or extract_last_user_message(job.messages),
            )
    else:
        model_id = chat_model_id(chat.model_id)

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

    return Admitted(
        prompt=extract_last_user_message(processed),
        chat_model=to_openrouter_model(model_id),
        incognito=incognito,
    )
