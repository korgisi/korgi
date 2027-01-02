"""Persist binary and embedded-resource MCP tool outputs as generated files.

MCP tools can return `pydantic_ai.messages.BinaryContent` (including
`BinaryImage`) or raw MCP SDK `ImageContent` / `AudioContent` /
`EmbeddedResource` objects. This module intercepts those items before they
enter tool-output truncation, model context, or Postgres `message.content`,
persists them through `persist_generated_file_for_run`, emits `data-file`
events, and replaces each item with a compact structured reference.
"""

from __future__ import annotations

import base64
import binascii
import logging
import posixpath
from collections.abc import Iterable
from typing import Any
from urllib.parse import unquote, urlparse

from pydantic_ai.messages import BinaryContent, ToolReturn

from src.core.generated_files import (
    GeneratedFileToolResult,
    persist_generated_file_for_run,
    sanitize_generated_filename,
)
from src.core.mime import OCTET_STREAM
from src.mcp.helpers import format_mcp_error, scrub_secrets

logger = logging.getLogger(__name__)


def _mcp_types() -> tuple[type[Any], type[Any], type[Any]] | None:
    try:
        from mcp import types as mcp_types
    except ImportError:
        return None
    return (
        mcp_types.ImageContent,
        mcp_types.AudioContent,
        mcp_types.EmbeddedResource,
    )


def _tool_stem(tool_name: str) -> str:
    raw = (tool_name or "").strip()
    if raw.startswith("mcp__"):
        parts = raw.split("__", 2)
        if len(parts) == 3 and parts[2]:
            raw = parts[2]
    stem = sanitize_generated_filename(raw, media_type=None)
    return stem or "file"


def _filename_from_uri(uri: Any) -> str | None:
    if uri is None:
        return None
    parsed = urlparse(str(uri))
    base = posixpath.basename(unquote(parsed.path or ""))
    return base if base and base not in (".", "..") else None


def _decode_base64_blob(raw: Any) -> bytes:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str):
        return base64.b64decode(raw, validate=True)
    raise ValueError(f"Unsupported binary payload type: {type(raw).__name__}")


def _extract_mcp_payload(
    item: Any,
    *,
    stem: str,
    mcp_types: tuple[type[Any], type[Any], type[Any]] | None,
) -> tuple[bool, bytes | None, str | None, str, int | None, str | None]:
    """Inspect one tool-result item.

    Returns `(matched, data, filename, media_type, size_bytes, error)`.
    When `matched` is False the item is left untouched.
    """
    if isinstance(item, BinaryContent):
        raw_bytes = bytes(item.data)
        media_type = item.media_type or OCTET_STREAM
        filename = sanitize_generated_filename(None, media_type=media_type)
        if stem and filename.startswith("file."):
            filename = sanitize_generated_filename(
                f"{stem}{filename[4:]}", media_type=media_type
            )
        elif stem and filename == "file":
            filename = stem
        return True, raw_bytes, filename, media_type, len(raw_bytes), None

    if mcp_types is None:
        return False, None, None, OCTET_STREAM, None, None

    image_cls, audio_cls, embedded_cls = mcp_types
    if isinstance(item, (image_cls, audio_cls)):
        media_type = getattr(item, "mimeType", None) or OCTET_STREAM
        filename = sanitize_generated_filename(None, media_type=media_type)
        if stem and filename.startswith("file."):
            filename = sanitize_generated_filename(
                f"{stem}{filename[4:]}", media_type=media_type
            )
        elif stem and filename == "file":
            filename = stem
        try:
            raw_bytes = _decode_base64_blob(getattr(item, "data", None))
        except (binascii.Error, ValueError) as exc:
            return True, None, filename, media_type, None, str(exc) or type(exc).__name__
        return True, raw_bytes, filename, media_type, len(raw_bytes), None

    if isinstance(item, embedded_cls):
        resource = getattr(item, "resource", None)
        uri_name = _filename_from_uri(getattr(resource, "uri", None))
        raw_mime = getattr(resource, "mimeType", None)
        if hasattr(resource, "blob"):
            media_type = raw_mime or OCTET_STREAM
            filename = sanitize_generated_filename(
                uri_name or stem, media_type=media_type
            )
            if not uri_name and filename == stem:
                guessed = sanitize_generated_filename(None, media_type=media_type)
                if guessed.startswith("file."):
                    filename = sanitize_generated_filename(
                        f"{stem}{guessed[4:]}", media_type=media_type
                    )
            try:
                raw_bytes = _decode_base64_blob(getattr(resource, "blob", None))
            except (binascii.Error, ValueError) as exc:
                return (
                    True,
                    None,
                    filename,
                    media_type,
                    None,
                    str(exc) or type(exc).__name__,
                )
            return True, raw_bytes, filename, media_type, len(raw_bytes), None
        # Leave TextResourceContents untouched so inline text stays readable.
        return False, None, None, OCTET_STREAM, None, None

    return False, None, None, OCTET_STREAM, None, None


async def _persist_item(
    item: Any,
    *,
    tool_name: str,
    stem: str,
    deps: Any,
    mcp_types: tuple[type[Any], type[Any], type[Any]] | None,
    secrets: tuple[str, ...],
) -> tuple[Any, bool]:
    if isinstance(item, ToolReturn):
        new_value, val_changed = await _persist_item(
            item.return_value,
            tool_name=tool_name,
            stem=stem,
            deps=deps,
            mcp_types=mcp_types,
            secrets=secrets,
        )
        if item.content is not None:
            new_content, content_changed = await _persist_item(
                item.content,
                tool_name=tool_name,
                stem=stem,
                deps=deps,
                mcp_types=mcp_types,
                secrets=secrets,
            )
        else:
            new_content, content_changed = None, False
        if not val_changed and not content_changed:
            return item, False
        return (
            ToolReturn(
                return_value=new_value,
                content=new_content,
                metadata=item.metadata,
            ),
            True,
        )

    if isinstance(item, dict):
        changed = False
        out_dict: dict[Any, Any] = {}
        for key, val in item.items():
            new_val, val_changed = await _persist_item(
                val,
                tool_name=tool_name,
                stem=stem,
                deps=deps,
                mcp_types=mcp_types,
                secrets=secrets,
            )
            out_dict[key] = new_val
            changed = changed or val_changed
        return (out_dict, True) if changed else (item, False)

    if isinstance(item, list):
        changed = False
        out: list[Any] = []
        for elem in item:
            new_elem, elem_changed = await _persist_item(
                elem,
                tool_name=tool_name,
                stem=stem,
                deps=deps,
                mcp_types=mcp_types,
                secrets=secrets,
            )
            out.append(new_elem)
            changed = changed or elem_changed
        return (out, True) if changed else (item, False)

    if isinstance(item, tuple):
        changed = False
        out_items: list[Any] = []
        for elem in item:
            new_elem, elem_changed = await _persist_item(
                elem,
                tool_name=tool_name,
                stem=stem,
                deps=deps,
                mcp_types=mcp_types,
                secrets=secrets,
            )
            out_items.append(new_elem)
            changed = changed or elem_changed
        return (tuple(out_items), True) if changed else (item, False)

    matched, raw_bytes, filename, media_type, size_bytes, decode_error = (
        _extract_mcp_payload(item, stem=stem, mcp_types=mcp_types)
    )
    if not matched:
        return item, False

    if decode_error is not None or raw_bytes is None:
        safe_error = scrub_secrets(
            decode_error or "Invalid binary payload", secrets
        )
        logger.warning(
            "Failed to decode binary MCP output tool=%s media_type=%s: %s",
            tool_name,
            media_type,
            safe_error,
        )
        return (
            GeneratedFileToolResult.failure(
                safe_error,
                filename=filename,
                media_type=media_type,
                size_bytes=size_bytes,
            ).model_dump(exclude_none=True),
            True,
        )

    try:
        ref = await persist_generated_file_for_run(
            deps,
            data=raw_bytes,
            filename=filename,
            media_type=media_type,
        )
    except Exception as exc:
        safe_error = format_mcp_error(exc, secrets=secrets)
        logger.warning(
            "Failed to persist binary MCP output tool=%s filename=%s media_type=%s size_bytes=%s: %s",
            tool_name,
            filename,
            media_type,
            size_bytes,
            safe_error,
        )
        return (
            GeneratedFileToolResult.failure(
                safe_error,
                filename=filename,
                media_type=media_type,
                size_bytes=size_bytes,
            ).model_dump(exclude_none=True),
            True,
        )

    return ref.to_tool_output(), True


async def persist_mcp_binary_outputs(
    result: Any,
    *,
    tool_name: str,
    ctx: Any,
    secrets: Iterable[str] = (),
) -> Any:
    """Persist any binary or embedded-resource MCP outputs in `result` and
    replace them with compact generated-file reference dicts.

    When `ctx` carries no `deps` (for example bare unit tests), `result` is
    returned unchanged so existing truncation behavior is preserved.
    """
    deps = getattr(ctx, "deps", None)
    if deps is None or result is None:
        return result
    stem = _tool_stem(tool_name)
    converted, _ = await _persist_item(
        result,
        tool_name=tool_name,
        stem=stem,
        deps=deps,
        mcp_types=_mcp_types(),
        secrets=tuple(secrets),
    )
    return converted
