"""Built-in `create_file` tool for exporting downloadable text/data files."""

from __future__ import annotations

import logging
from typing import Annotated

from pydantic import Field
from pydantic_ai import RunContext

from src.core.generated_files import (
    GeneratedFileError,
    GeneratedFileToolResult,
    normalize_generated_media_type,
    persist_generated_file_for_run,
)
from src.deps import RunDeps

logger = logging.getLogger(__name__)


async def create_file(
    ctx: RunContext[RunDeps],
    filename: Annotated[
        str,
        Field(
            description=(
                "Filename including extension (e.g. 'report.csv', 'notes.md', "
                "'data.json', 'summary.html', 'diagram.svg')."
            )
        ),
    ],
    content: Annotated[
        str,
        Field(description="Full UTF-8 text content to write into the file."),
    ],
    media_type: Annotated[
        str | None,
        Field(
            description=(
                "Optional MIME type (e.g. 'text/csv', 'application/json'). "
                "When omitted, inferred from the filename extension."
            )
        ),
    ] = None,
) -> GeneratedFileToolResult:
    """Create a downloadable file attachment (CSV, Markdown, JSON, TXT, HTML,
    YAML, XML, SVG, etc.) persisted through the unified generated-file pipeline.

    Returns a compact reference (`s3_path`, `filename`, `media_type`, `size_bytes`)
    and automatically attaches the file to the assistant message. Never raises.
    """
    cleaned_name = (filename or "").strip()
    if not cleaned_name:
        return GeneratedFileToolResult.failure("filename must not be empty")
    if not isinstance(content, str):
        return GeneratedFileToolResult.failure(
            "content must be a string", filename=cleaned_name
        )

    raw_bytes = content.encode("utf-8")
    resolved_media_type = normalize_generated_media_type(
        media_type, filename=cleaned_name
    )

    try:
        ref = await persist_generated_file_for_run(
            ctx.deps,
            data=raw_bytes,
            filename=cleaned_name,
            media_type=resolved_media_type,
        )
    except GeneratedFileError as exc:
        logger.warning(
            "[create_file] rejected filename=%s media_type=%s size_bytes=%d: %s",
            cleaned_name,
            resolved_media_type,
            len(raw_bytes),
            exc,
        )
        return GeneratedFileToolResult.failure(
            str(exc) or type(exc).__name__,
            filename=cleaned_name,
            media_type=resolved_media_type,
            size_bytes=len(raw_bytes),
        )
    except Exception as exc:
        logger.exception(
            "[create_file] failed filename=%s media_type=%s size_bytes=%d",
            cleaned_name,
            resolved_media_type,
            len(raw_bytes),
        )
        return GeneratedFileToolResult.failure(
            str(exc) or type(exc).__name__,
            filename=cleaned_name,
            media_type=resolved_media_type,
            size_bytes=len(raw_bytes),
        )

    return GeneratedFileToolResult.from_ref(ref)
