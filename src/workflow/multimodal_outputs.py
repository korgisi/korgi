"""Persist native multimodal model outputs through the unified generated-file pipeline.

When a model step returns binary/file parts (`FilePart` holding `BinaryImage`
or `BinaryContent`), each part is uploaded to S3 (`generated/{uuid}`), recorded
as a `file` row and on `deps.generated_files_collector`, and streamed via
`data-file` (`transferring` -> `done` / `error`). The returned `ModelResponse`
replaces each binary part with a compact `[ATTACHMENT: ...]` text marker on
success (or drops it on failure) so Postgres JSONB and subsequent model steps
never carry raw multi-MB payloads while follow-up turns can still locate the
generated file.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from pydantic_ai.messages import (
    BinaryImage,
    FilePart,
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from src.core.generated_files import (
    persist_generated_file as default_persist_generated_file,
)
from src.core.messages import make_attachment_marker
from src.workflow.state import WorkflowDeps

logger = logging.getLogger(__name__)


def response_has_file_parts(response: ModelResponse) -> bool:
    """True when `response` contains at least one native binary `FilePart`."""
    return any(isinstance(part, FilePart) for part in response.parts)


def response_is_non_image_file_only(response: ModelResponse) -> bool:
    """True when a response carries only non-image `FilePart`s (e.g. audio or
    video) with no tool calls, no text, and no `BinaryImage`."""
    has_non_image_file = False
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            return False
        if isinstance(part, TextPart) and part.content:
            return False
        if isinstance(part, FilePart):
            if isinstance(part.content, BinaryImage):
                return False
            has_non_image_file = True
    return has_non_image_file


def default_filename_for_media_type(media_type: str | None) -> str:
    """Base display filename stem for a generated media type."""
    cleaned = (media_type or "").split(";", 1)[0].strip().lower()
    if cleaned.startswith("image/"):
        return "image"
    if cleaned.startswith("video/"):
        return "video"
    if cleaned.startswith("audio/"):
        return "audio"
    return "file"


async def process_response_file_parts(
    response: ModelResponse,
    *,
    deps: WorkflowDeps,
) -> ModelResponse:
    """Persist every `FilePart` in `response` and return a binary-free copy."""
    if not response_has_file_parts(response):
        return response

    persist_fn = deps.persist_generated_file or default_persist_generated_file
    new_parts: list[Any] = []
    for part in response.parts:
        if not isinstance(part, FilePart):
            new_parts.append(part)
            continue

        content = part.content
        media_type = getattr(content, "media_type", None) or "application/octet-stream"
        data = getattr(content, "data", b"")
        filename = default_filename_for_media_type(media_type)
        try:
            ref = await persist_fn(
                data=data,
                filename=filename,
                media_type=media_type,
                user_id=deps.resource_id,
                chat_id=deps.thread_id,
                run_id=deps.run_id,
                event_queue=deps.event_queue,
                collector=deps.generated_files_collector,
            )
        except Exception:
            logger.warning(
                "Failed to persist generated model output (run_id=%s, media_type=%s)",
                deps.run_id,
                media_type,
                exc_info=True,
            )
            continue

        marker = make_attachment_marker(ref.s3_key, ref.media_type)["text"]
        new_parts.append(TextPart(content=marker))

    return replace(response, parts=new_parts)
