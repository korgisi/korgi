"""Unified persistence and streaming helpers for agent-generated files.

Every file produced during an agent run — whether from a native multimodal
model output, a built-in tool, an MCP tool, or an execution sidecar — flows
through `persist_generated_file`:

1. Sanitize `filename`, normalize/resolve `media_type`, and enforce the
   configured byte cap (streaming iterables incrementally without unbounded
   buffering).
2. Emit `data-file` (`status: "transferring"`) when an SSE queue is attached.
3. Insert the `file` DB row first (`s3_key = generated/{uuid}`) so a failed
   object upload can be reaped by `file-cleanup` rather than leaking an
   untracked object in the bucket.
4. Upload the bytes to S3 via `get_storage().put(...)` with `content_type` and
   `storage_disposition(filename, media_type)`.
5. Record the `GeneratedFileRef` on the run collector (if provided) and emit
   `data-file` (`status: "done"`), or emit `status: "error"` before re-raising
   on failure.
"""

from __future__ import annotations

import mimetypes
import re
from collections.abc import AsyncIterable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.core.download_filename import storage_disposition
from src.core.mime import (
    DOCX_MIME,
    OCTET_STREAM,
    PPTX_MIME,
    XLSX_MIME,
    resolve_mime_type,
)
from src.core.storage import get_storage
from src.core.storage.keys import generated_key
from src.domain.file.repository import FileRepository

DEFAULT_MAX_GENERATED_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_GENERATED_FILENAME = "file"
MAX_GENERATED_FILENAME_LENGTH = 200

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE = re.compile(r"\s+")
_PATH_SPLIT = re.compile(r"[/\\]+")

_PREFERRED_EXTENSIONS: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
    "application/pdf": ".pdf",
    "application/zip": ".zip",
    "application/json": ".json",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "text/html": ".html",
    DOCX_MIME: ".docx",
    XLSX_MIME: ".xlsx",
    PPTX_MIME: ".pptx",
}

_max_generated_file_bytes: int = DEFAULT_MAX_GENERATED_FILE_BYTES


class GeneratedFileError(ValueError):
    """Base error for invalid or un-persistable agent-generated files."""


class GeneratedFileTooLargeError(GeneratedFileError):
    """Raised when a generated file exceeds the configured byte limit."""

    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"Generated file exceeds maximum size ({size_bytes} > {max_bytes} bytes)"
        )


@dataclass(frozen=True)
class GeneratedFileRef:
    """Reference to an agent-generated object stored under `generated/{uuid}`."""

    s3_key: str
    filename: str
    media_type: str
    size_bytes: int

    def to_ui_file_part(self) -> dict[str, Any]:
        """UI `file` part stored on assistant `metadata.files`."""
        return {
            "type": "file",
            "url": self.s3_key,
            "mediaType": self.media_type,
            "filename": self.filename,
            "sizeBytes": self.size_bytes,
        }

    def to_tool_output(self) -> dict[str, Any]:
        """Compact tool/MCP return reference stored in model context instead of raw bytes."""
        return {
            "success": True,
            "s3_path": self.s3_key,
            "filename": self.filename,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
        }


class GeneratedFileToolResult(BaseModel):
    """Standard return contract for file-producing built-in tools and sidecars."""

    success: bool = True
    s3_path: str | None = None
    filename: str | None = None
    media_type: str | None = None
    size_bytes: int | None = None
    error: str | None = None

    @classmethod
    def from_ref(cls, ref: GeneratedFileRef) -> GeneratedFileToolResult:
        return cls(
            success=True,
            s3_path=ref.s3_key,
            filename=ref.filename,
            media_type=ref.media_type,
            size_bytes=ref.size_bytes,
        )

    @classmethod
    def failure(
        cls,
        error: str,
        *,
        filename: str | None = None,
        media_type: str | None = None,
        size_bytes: int | None = None,
    ) -> GeneratedFileToolResult:
        return cls(
            success=False,
            error=error,
            filename=filename,
            media_type=media_type,
            size_bytes=size_bytes,
        )


@dataclass(frozen=True)
class GeneratedFileInput:
    """Input descriptor for persisting a generated file (e.g. from a batch or sidecar)."""

    data: bytes | bytearray | memoryview | AsyncIterable[bytes] | Iterable[bytes]
    filename: str | None
    media_type: str | None = None
    file_id: str | None = None


def configure_max_generated_file_bytes(limit: int) -> None:
    """Set the process-wide byte cap for agent-generated files."""
    global _max_generated_file_bytes
    if limit < 1:
        raise ValueError("max_generated_file_bytes must be positive")
    _max_generated_file_bytes = limit


def get_max_generated_file_bytes() -> int:
    """Current process-wide byte cap for agent-generated files."""
    return _max_generated_file_bytes


def _clean_media_type(media_type: str | None) -> str:
    if not media_type:
        return ""
    return media_type.split(";", 1)[0].strip().lower()


def _extension_for_media_type(media_type: str | None) -> str:
    cleaned = _clean_media_type(media_type)
    if not cleaned or cleaned == OCTET_STREAM:
        return ""
    if cleaned in _PREFERRED_EXTENSIONS:
        return _PREFERRED_EXTENSIONS[cleaned]
    guessed = mimetypes.guess_extension(cleaned) or ""
    return guessed if guessed and len(guessed) <= 10 else ""


def sanitize_generated_filename(
    filename: str | None, *, media_type: str | None = None
) -> str:
    """Return a safe, single-segment display filename without path traversal or
    control characters."""
    raw = (filename or "").strip()
    if raw:
        segments = [
            seg for seg in _PATH_SPLIT.split(raw) if seg and seg not in (".", "..")
        ]
        raw = segments[-1] if segments else ""
    cleaned = _CONTROL_CHARS.sub("", raw)
    cleaned = _WHITESPACE.sub(" ", cleaned).strip().lstrip(".")
    cleaned = cleaned.strip()

    if not cleaned:
        ext = _extension_for_media_type(media_type)
        return f"{DEFAULT_GENERATED_FILENAME}{ext}"

    if len(cleaned) > MAX_GENERATED_FILENAME_LENGTH:
        dot = cleaned.rfind(".")
        if 0 < dot and len(cleaned) - dot <= 16:
            ext = cleaned[dot:]
            stem_max = MAX_GENERATED_FILENAME_LENGTH - len(ext)
            cleaned = f"{cleaned[:stem_max].rstrip()}{ext}"
        else:
            cleaned = cleaned[:MAX_GENERATED_FILENAME_LENGTH].rstrip()

    return cleaned or DEFAULT_GENERATED_FILENAME


def normalize_generated_media_type(media_type: str | None, *, filename: str) -> str:
    """Strip parameters, lowercase, and resolve generic/missing MIME types from
    the filename extension."""
    cleaned = _clean_media_type(media_type)
    return resolve_mime_type(filename, cleaned)


def record_generated_file(
    collector: list[GeneratedFileRef] | None, ref: GeneratedFileRef
) -> None:
    """Append `ref` to `collector`, deduplicating in place by `s3_key`."""
    if collector is None:
        return
    for idx, existing in enumerate(collector):
        if existing.s3_key == ref.s3_key:
            collector[idx] = ref
            return
    collector.append(ref)


def _normalize_file_entry(
    item: GeneratedFileRef | Mapping[str, Any],
) -> dict[str, Any] | None:
    if isinstance(item, GeneratedFileRef):
        return item.to_ui_file_part()
    if not isinstance(item, Mapping):
        return None
    url = (
        item.get("url")
        or item.get("s3_key")
        or item.get("s3Key")
        or item.get("s3_path")
    )
    if not isinstance(url, str) or not url.strip():
        return None
    url = url.strip()
    filename = str(item.get("filename") or DEFAULT_GENERATED_FILENAME)
    media_type = str(
        item.get("mediaType")
        or item.get("media_type")
        or item.get("mime_type")
        or item.get("content_type")
        or OCTET_STREAM
    )
    entry: dict[str, Any] = {
        "type": "file",
        "url": url,
        "mediaType": media_type,
        "filename": filename,
    }
    raw_size = item.get("sizeBytes")
    if raw_size is None:
        raw_size = item.get("size_bytes")
    if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0:
        entry["sizeBytes"] = raw_size
    return entry


def merge_generated_files(
    *sources: Sequence[GeneratedFileRef | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Combine generated files from run collectors and tool outputs,
    deduplicating by `url` (`s3_key`) while preserving insertion order and
    retaining richer metadata (such as `sizeBytes` or a concrete `mediaType`)."""
    merged: list[dict[str, Any]] = []
    index_by_url: dict[str, int] = {}
    for source in sources:
        for item in source or ():
            entry = _normalize_file_entry(item)
            if entry is None:
                continue
            url = entry["url"]
            existing_idx = index_by_url.get(url)
            if existing_idx is None:
                index_by_url[url] = len(merged)
                merged.append(entry)
                continue
            existing = merged[existing_idx]
            if "sizeBytes" not in existing and "sizeBytes" in entry:
                existing["sizeBytes"] = entry["sizeBytes"]
            if (
                existing.get("mediaType") == OCTET_STREAM
                and entry["mediaType"] != OCTET_STREAM
            ):
                existing["mediaType"] = entry["mediaType"]
            if (
                existing.get("filename") == DEFAULT_GENERATED_FILENAME
                and entry["filename"] != DEFAULT_GENERATED_FILENAME
            ):
                existing["filename"] = entry["filename"]
    return merged


async def _read_bounded_bytes(
    data: bytes | bytearray | memoryview | AsyncIterable[bytes] | Iterable[bytes],
    *,
    max_bytes: int,
) -> bytes:
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        if len(raw) > max_bytes:
            raise GeneratedFileTooLargeError(len(raw), max_bytes)
        return raw

    buf = bytearray()
    if isinstance(data, AsyncIterable):
        async for chunk in data:
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise GeneratedFileTooLargeError(len(buf), max_bytes)
        return bytes(buf)

    for chunk in data:
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise GeneratedFileTooLargeError(len(buf), max_bytes)
    return bytes(buf)


async def persist_generated_file(
    *,
    data: bytes | bytearray | memoryview | AsyncIterable[bytes] | Iterable[bytes],
    filename: str | None,
    media_type: str | None,
    user_id: str | None,
    chat_id: str | None,
    message_id: str | None = None,
    run_id: str | None = None,
    max_bytes: int | None = None,
    event_queue: Any = None,
    file_id: str | None = None,
    collector: list[GeneratedFileRef] | None = None,
) -> GeneratedFileRef:
    """Persist an agent-generated file to `file` + S3 (`generated/{uuid}`),
    stream `data-file` status events when `event_queue` is given, and record
    the reference on `collector` when provided."""
    _ = run_id  # Reserved for future tracing/audit metadata on generated files.
    limit = get_max_generated_file_bytes() if max_bytes is None else max_bytes
    if limit < 1:
        raise ValueError("max_bytes must be positive")

    resolved_filename = sanitize_generated_filename(filename, media_type=media_type)
    resolved_media_type = normalize_generated_media_type(
        media_type, filename=resolved_filename
    )
    s3_key = generated_key()
    resolved_file_id = file_id or s3_key

    if event_queue is not None:
        from src.workflow.events import emit_file

        await emit_file(
            event_queue,
            file_id=resolved_file_id,
            status="transferring",
            filename=resolved_filename,
            media_type=resolved_media_type,
        )

    try:
        body = await _read_bounded_bytes(data, max_bytes=limit)
        size_bytes = len(body)

        # Insert an unattached row first (`chat_id=None`, `message_id=None`):
        # if the S3 upload or post-upload attach fails, `file-cleanup` reaps
        # the unattached row and any partially stored object, while never
        # leaving a dangling chat-attached row or an unreferenced bucket object.
        file_row_id = await FileRepository.create(
            s3_key=s3_key,
            user_id=user_id,
            chat_id=None,
            message_id=None,
            filename=resolved_filename,
            media_type=resolved_media_type,
            size_bytes=size_bytes,
        )
        await get_storage().put(
            s3_key,
            body,
            content_type=resolved_media_type,
            content_disposition=storage_disposition(
                resolved_filename, resolved_media_type
            ),
        )
        if chat_id is not None or message_id is not None:
            await FileRepository.attach(
                file_row_id,
                chat_id=chat_id,
                message_id=message_id,
            )
    except Exception as exc:
        if event_queue is not None:
            from src.workflow.events import emit_file

            await emit_file(
                event_queue,
                file_id=resolved_file_id,
                status="error",
                filename=resolved_filename,
                media_type=resolved_media_type,
                error=str(exc) or type(exc).__name__,
            )
        raise

    ref = GeneratedFileRef(
        s3_key=s3_key,
        filename=resolved_filename,
        media_type=resolved_media_type,
        size_bytes=size_bytes,
    )
    record_generated_file(collector, ref)

    if event_queue is not None:
        from src.workflow.events import emit_file

        await emit_file(
            event_queue,
            file_id=resolved_file_id,
            status="done",
            filename=resolved_filename,
            media_type=resolved_media_type,
            key=s3_key,
            size_bytes=size_bytes,
        )

    return ref


async def persist_generated_file_for_run(
    deps: Any,
    *,
    data: bytes | bytearray | memoryview | AsyncIterable[bytes] | Iterable[bytes],
    filename: str | None,
    media_type: str | None,
    max_bytes: int | None = None,
    file_id: str | None = None,
) -> GeneratedFileRef:
    """Persist a generated file using run-scoped context from `RunDeps` / `WorkflowDeps`."""
    event_queue = getattr(deps, "stream_event_queue", None) or getattr(
        deps, "event_queue", None
    )
    return await persist_generated_file(
        data=data,
        filename=filename,
        media_type=media_type,
        user_id=getattr(deps, "resource_id", None),
        chat_id=getattr(deps, "thread_id", None),
        run_id=getattr(deps, "run_id", None),
        max_bytes=max_bytes,
        event_queue=event_queue,
        file_id=file_id,
        collector=getattr(deps, "generated_files_collector", None),
    )


async def persist_generated_files_batch(
    deps: Any,
    files: Sequence[GeneratedFileInput],
    *,
    max_bytes: int | None = None,
) -> list[GeneratedFileRef]:
    """Persist multiple generated files sequentially through `persist_generated_file_for_run`."""
    refs: list[GeneratedFileRef] = []
    for item in files:
        ref = await persist_generated_file_for_run(
            deps,
            data=item.data,
            filename=item.filename,
            media_type=item.media_type,
            max_bytes=max_bytes,
            file_id=item.file_id,
        )
        refs.append(ref)
    return refs
