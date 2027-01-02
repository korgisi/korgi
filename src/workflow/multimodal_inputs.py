"""Modality-aware native file input routing and generated-media rehydration.

Keeps Postgres `message.content` strictly binary-free (`[ATTACHMENT: ...]`
markers only). At request-build time in the step loop, current-turn media
attachments supported by the active model's cached OpenRouter `input_modalities`
are hydrated from S3 in memory only, and the latest generated media in history
is rehydrated when switching to another input+output multimodal model (or after
compaction drops provider `thought_signature` state).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from src.core.chat_model import retrieval_model_id
from src.core.file_access import key_is_readable, readable_file_metadata
from src.core.mime import OCTET_STREAM, resolve_mime_type
from src.core.openrouter import (
    OpenRouterError,
    bare_openrouter_model_id,
    get_openrouter,
)
from src.core.storage import get_storage
from src.core.storage.keys import GENERATED_PREFIX
from src.deps import RunDeps
from src.workflow.events import emit_data, record_data_part
from src.workflow.state import WorkflowDeps

logger = logging.getLogger(__name__)

# 12 MB raw cap so base64 encoding (~16 MB) stays safely below provider limits.
MAX_INLINE_MEDIA_BYTES = 12 * 1024 * 1024

_ATTACHMENT_MARKER_DETAIL_RE = re.compile(
    r"\[ATTACHMENT:\s*(?P<key>[^\s()]+)\s*\((?P<mime>[^()]+)\)(?:\s*—[^\]]*)?\]"
)

_SIGNATURE_KEYS = frozenset({"thought_signature", "thoughtSignature", "signature"})


@dataclass(frozen=True)
class AttachmentMarkerRef:
    s3_key: str
    media_type: str
    modality: str | None


@dataclass(frozen=True)
class ModelInputCapabilities:
    input_modalities: tuple[str, ...]
    output_modalities: tuple[str, ...]
    supports_tools: bool | None


def input_modality_for_mime(media_type: str | None) -> str | None:
    """Map a MIME type to an OpenRouter input modality, or `None` for local extraction."""
    if not media_type:
        return None
    cleaned = media_type.split(";", 1)[0].strip().lower()
    if cleaned.startswith("image/"):
        return "image"
    if cleaned.startswith("video/"):
        return "video"
    if cleaned.startswith("audio/"):
        return "audio"
    if cleaned == "application/pdf":
        return "file"
    return None


def binary_content_for_media(
    data: bytes,
    media_type: str,
    *,
    identifier: str | None = None,
) -> BinaryImage | BinaryContent:
    """Wrap raw media bytes in `BinaryImage` (for images) or `BinaryContent`."""
    cleaned = (media_type or OCTET_STREAM).split(";", 1)[0].strip().lower()
    if cleaned.startswith("image/"):
        return BinaryImage(data=data, media_type=cleaned, identifier=identifier)
    return BinaryContent(data=data, media_type=cleaned, identifier=identifier)


def parse_attachment_markers(text: str) -> list[AttachmentMarkerRef]:
    """Extract unique `[ATTACHMENT: <s3_key> (<mime_type>) ...]` references in order."""
    if not text or "[ATTACHMENT:" not in text:
        return []
    refs: list[AttachmentMarkerRef] = []
    seen: set[str] = set()
    for match in _ATTACHMENT_MARKER_DETAIL_RE.finditer(text):
        key = match.group("key").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        raw_mime = match.group("mime").split(";", 1)[0].strip().lower()
        effective_mime = resolve_mime_type(key, raw_mime or OCTET_STREAM)
        refs.append(
            AttachmentMarkerRef(
                s3_key=key,
                media_type=effective_mime,
                modality=input_modality_for_mime(effective_mime),
            )
        )
    return refs


def _normalize_modality_tuple(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(
        dict.fromkeys(
            item.strip().lower()
            for item in values
            if isinstance(item, str) and item.strip()
        )
    )


async def resolve_model_capabilities(
    model_id: str | None,
    *,
    deps: WorkflowDeps,
) -> ModelInputCapabilities | None:
    """Resolve input/output modalities and tool support without extra API calls."""
    has_override = (
        deps.input_modalities is not None
        or deps.output_modalities is not None
        or deps.supports_tools is not None
    )
    client = get_openrouter()
    if not has_override and (client is None or not model_id):
        return None

    input_modalities: tuple[str, ...] = ()
    output_modalities: tuple[str, ...] = ()
    supports_tools: bool | None = None

    if deps.input_modalities is not None:
        input_modalities = _normalize_modality_tuple(deps.input_modalities)
    elif client is not None and model_id:
        try:
            input_modalities = await client.input_modalities_for(model_id)
        except OpenRouterError:
            input_modalities = ()

    if deps.output_modalities is not None:
        output_modalities = _normalize_modality_tuple(deps.output_modalities)
    elif client is not None and model_id:
        try:
            output_modalities = await client.output_modalities_for(model_id)
        except OpenRouterError:
            output_modalities = ()

    if deps.supports_tools is not None:
        supports_tools = bool(deps.supports_tools)
    elif client is not None and model_id:
        try:
            supports_tools = await client.supports_tools(model_id)
        except OpenRouterError:
            supports_tools = None

    if not has_override and not input_modalities and not output_modalities:
        return None

    return ModelInputCapabilities(
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        supports_tools=supports_tools,
    )


def _mapping_has_signature(mapping: Mapping[str, Any] | None) -> bool:
    if not isinstance(mapping, Mapping):
        return False
    for key in _SIGNATURE_KEYS:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _response_has_thought_signature(response: ModelResponse) -> bool:
    if _mapping_has_signature(getattr(response, "provider_details", None)):
        return True
    for part in response.parts:
        signature = getattr(part, "signature", None)
        if isinstance(signature, str) and signature.strip():
            return True
        if _mapping_has_signature(getattr(part, "provider_details", None)):
            return True
    return False


def _refs_from_response_metadata(response: ModelResponse) -> list[AttachmentMarkerRef]:
    meta = getattr(response, "metadata", None)
    if not isinstance(meta, Mapping):
        return []
    files = meta.get("files")
    if not isinstance(files, list):
        return []
    refs: list[AttachmentMarkerRef] = []
    for item in files:
        if not isinstance(item, Mapping):
            continue
        key = item.get("key") or item.get("s3Key") or item.get("url")
        if not isinstance(key, str) or not key.startswith(f"{GENERATED_PREFIX}/"):
            continue
        raw_mime = str(item.get("mediaType") or item.get("mimeType") or OCTET_STREAM)
        effective_mime = resolve_mime_type(
            str(item.get("filename") or key),
            raw_mime.split(";", 1)[0].strip().lower() or OCTET_STREAM,
        )
        refs.append(
            AttachmentMarkerRef(
                s3_key=key,
                media_type=effective_mime,
                modality=input_modality_for_mime(effective_mime),
            )
        )
    return refs


def find_latest_rehydratable_generated_media(
    history: Sequence[ModelMessage],
    *,
    active_model_id: str | None,
    editable_modalities: set[str],
    exclude_keys: set[str] | None = None,
) -> AttachmentMarkerRef | None:
    """Find the newest `generated/...` media ref that needs in-memory rehydration.

    Skips media directly attached to a same-model `ModelResponse` that already
    carries a provider `thought_signature`.
    """
    if not editable_modalities:
        return None
    excluded = exclude_keys or set()
    active_bare = bare_openrouter_model_id(active_model_id or "")

    for message in reversed(history):
        if isinstance(message, ModelResponse):
            candidates: list[AttachmentMarkerRef] = []
            for part in message.parts:
                if isinstance(part, TextPart) and part.content:
                    candidates.extend(parse_attachment_markers(part.content))
            candidates.extend(_refs_from_response_metadata(message))
            for ref in reversed(candidates):
                if (
                    ref.s3_key in excluded
                    or not ref.s3_key.startswith(f"{GENERATED_PREFIX}/")
                    or ref.modality not in editable_modalities
                ):
                    continue
                response_model = bare_openrouter_model_id(
                    getattr(message, "model_name", None) or ""
                )
                same_model = bool(active_bare and response_model == active_bare)
                if same_model and _response_has_thought_signature(message):
                    return None
                return ref
        elif isinstance(message, ModelRequest):
            for part in reversed(message.parts):
                if not isinstance(part, UserPromptPart):
                    continue
                content = part.content
                text = (
                    content
                    if isinstance(content, str)
                    else "\n".join(
                        item for item in content if isinstance(item, str)
                    )
                    if isinstance(content, Sequence)
                    else ""
                )
                for ref in reversed(parse_attachment_markers(text)):
                    if (
                        ref.s3_key in excluded
                        or not ref.s3_key.startswith(f"{GENERATED_PREFIX}/")
                        or ref.modality not in editable_modalities
                    ):
                        continue
                    return ref
    return None


def attachment_fallback_data_part(
    *,
    filename: str,
    media_type: str,
    modality: str,
    reason: str,
    model_id: str,
    retrieval_model_id: str,
    s3_key: str | None = None,
) -> dict[str, object]:
    """Build a `data-attachment-fallback` UI part dict for SSE and `metadata.dataParts`."""
    part_id = f"attachment-fallback:{s3_key or filename}"
    data: dict[str, object] = {
        "id": part_id,
        "filename": filename,
        "mediaType": media_type,
        "modality": modality,
        "reason": reason,
        "modelId": model_id,
        "retrievalModelId": retrieval_model_id,
    }
    return {"type": "data-attachment-fallback", "id": part_id, "data": data}


async def emit_attachment_fallback(
    queue: Any,
    *,
    filename: str,
    media_type: str,
    modality: str,
    reason: str,
    model_id: str,
    retrieval_model_id: str,
    s3_key: str | None = None,
) -> dict[str, object]:
    """Stream a `data-attachment-fallback` part onto the SSE event queue."""
    part = attachment_fallback_data_part(
        filename=filename,
        media_type=media_type,
        modality=modality,
        reason=reason,
        model_id=model_id,
        retrieval_model_id=retrieval_model_id,
        s3_key=s3_key,
    )
    if queue is not None:
        data = part["data"]
        assert isinstance(data, dict)
        await emit_data(queue, "attachment-fallback", data)
    return part


async def _record_fallback(
    deps: WorkflowDeps,
    *,
    filename: str,
    media_type: str,
    modality: str,
    reason: str,
    model_id: str,
    ret_model_id: str,
    s3_key: str,
) -> None:
    part = await emit_attachment_fallback(
        deps.event_queue,
        filename=filename,
        media_type=media_type,
        modality=modality,
        reason=reason,
        model_id=model_id,
        retrieval_model_id=ret_model_id,
        s3_key=s3_key,
    )
    record_data_part(deps.data_parts_collector, part)


async def _resolve_display_name(
    s3_key: str,
    *,
    chat_id: str | None,
) -> str:
    try:
        meta = await readable_file_metadata(s3_key, chat_id=chat_id)
    except Exception:
        meta = None
    if meta is not None and meta[0]:
        return meta[0]
    return PurePosixPath(s3_key).name or s3_key


async def _pre_extract_for_no_tools(
    run_deps: RunDeps,
    *,
    ref: AttachmentMarkerRef,
    filename: str,
) -> str | None:
    from src.tools.retrieve_attachment import extract_attachment_text_for_deps

    result = await extract_attachment_text_for_deps(
        run_deps,
        s3_path=ref.s3_key,
        instruction=(
            f"Extract and describe the contents of this attached {ref.modality or 'file'} "
            f"({filename}) so a text-only model can answer the user's request."
        ),
        mime_type=ref.media_type,
    )
    if result.success and result.content:
        return (
            f"[Pre-extracted attachment content for {filename} "
            f"({ref.s3_key}, {ref.media_type})]:\n{result.content}"
        )
    return None


async def build_in_memory_user_prompt(
    *,
    prompt: str,
    history: Sequence[ModelMessage],
    model_id: str | None,
    deps: WorkflowDeps,
    run_deps: RunDeps,
    max_inline_bytes: int | None = None,
) -> str | list[Any]:
    """Hydrate supported current-turn media (and rehydratable generated media)
    in memory for the outgoing model request while emitting fallback notices
    for unsupported or oversized current-turn attachments."""
    caps = await resolve_model_capabilities(model_id, deps=deps)
    if caps is None:
        return prompt

    byte_cap = (
        deps.max_inline_media_bytes
        if deps.max_inline_media_bytes is not None
        else (max_inline_bytes if max_inline_bytes is not None else MAX_INLINE_MEDIA_BYTES)
    )
    bare_model = bare_openrouter_model_id(model_id or "") or (model_id or "")
    ret_model = retrieval_model_id(getattr(deps, "retrieval_model", None))
    chat_scope = deps.thread_id if deps.incognito else None
    input_set = set(caps.input_modalities)

    markers = parse_attachment_markers(prompt)
    current_keys = {ref.s3_key for ref in markers}
    extra_items: list[Any] = []
    pre_extracted_sections: list[str] = []

    for ref in markers:
        if ref.modality is None:
            continue
        try:
            readable = await key_is_readable(ref.s3_key, chat_id=chat_scope)
        except Exception:
            readable = False
        if not readable:
            continue
        filename = await _resolve_display_name(ref.s3_key, chat_id=chat_scope)

        fallback_reason: str | None = None
        if ref.modality in input_set:
            try:
                raw = await get_storage().get(ref.s3_key, max_bytes=byte_cap)
            except ValueError:
                fallback_reason = "size_limit"
            except Exception:
                logger.warning(
                    "Failed to read inline media attachment %s for run_id=%s",
                    ref.s3_key,
                    deps.run_id,
                    exc_info=True,
                )
                continue
            else:
                extra_items.append(
                    binary_content_for_media(raw, ref.media_type, identifier=filename)
                )
        else:
            fallback_reason = "unsupported_modality"

        if fallback_reason is not None:
            await _record_fallback(
                deps,
                filename=filename,
                media_type=ref.media_type,
                modality=ref.modality,
                reason=fallback_reason,
                model_id=bare_model,
                ret_model_id=ret_model,
                s3_key=ref.s3_key,
            )
            if caps.supports_tools is False:
                extracted = await _pre_extract_for_no_tools(
                    run_deps,
                    ref=ref,
                    filename=filename,
                )
                if extracted:
                    pre_extracted_sections.append(extracted)

    editable_modalities = (input_set & set(caps.output_modalities)) - {"text"}
    if editable_modalities and history:
        rehydrated = find_latest_rehydratable_generated_media(
            history,
            active_model_id=model_id,
            editable_modalities=editable_modalities,
            exclude_keys=current_keys,
        )
        if rehydrated is not None:
            try:
                readable = await key_is_readable(rehydrated.s3_key, chat_id=chat_scope)
            except Exception:
                readable = False
            if readable:
                filename = await _resolve_display_name(
                    rehydrated.s3_key, chat_id=chat_scope
                )
                try:
                    raw = await get_storage().get(rehydrated.s3_key, max_bytes=byte_cap)
                except ValueError:
                    logger.info(
                        "Skipping rehydration for oversized generated media %s",
                        rehydrated.s3_key,
                    )
                except Exception:
                    logger.warning(
                        "Failed to rehydrate generated media %s for run_id=%s",
                        rehydrated.s3_key,
                        deps.run_id,
                        exc_info=True,
                    )
                else:
                    extra_items.append(
                        f"[Reference media from earlier turn: {rehydrated.s3_key} "
                        f"({rehydrated.media_type})]"
                    )
                    extra_items.append(
                        binary_content_for_media(
                            raw, rehydrated.media_type, identifier=filename
                        )
                    )

    if not extra_items and not pre_extracted_sections:
        return prompt

    prompt_text = prompt
    if pre_extracted_sections:
        prompt_text = "\n\n".join([prompt_text, *pre_extracted_sections])
    return [prompt_text, *extra_items]


_NATIVE_TOOL_MEDIA_MODALITIES = frozenset({"image", "video", "audio"})


async def load_native_tool_media(
    deps: RunDeps,
    *,
    s3_path: str,
    mime_type: str,
) -> tuple[str, BinaryImage | BinaryContent] | None:
    """Load older `image`/`video`/`audio` bytes for `retrieve_attachment` when
    supported natively by the active model and within the inline byte cap."""
    modality = input_modality_for_mime(mime_type)
    if modality not in _NATIVE_TOOL_MEDIA_MODALITIES:
        return None
    input_modalities: tuple[str, ...] = ()
    if deps.input_modalities is not None:
        input_modalities = _normalize_modality_tuple(deps.input_modalities)
    else:
        client = get_openrouter()
        if client is not None and deps.chat_model:
            try:
                input_modalities = await client.input_modalities_for(deps.chat_model)
            except OpenRouterError:
                return None
    if modality not in input_modalities:
        return None
    byte_cap = (
        deps.max_inline_media_bytes
        if deps.max_inline_media_bytes is not None
        else MAX_INLINE_MEDIA_BYTES
    )
    chat_scope = deps.thread_id if deps.incognito else None
    filename = await _resolve_display_name(s3_path, chat_id=chat_scope)
    try:
        raw = await get_storage().get(s3_path, max_bytes=byte_cap)
    except ValueError:
        logger.info(
            "Falling back to retrieval model for oversized media %s (cap=%d)",
            s3_path,
            byte_cap,
        )
        return None
    except Exception:
        logger.warning(
            "Failed reading native media %s in retrieve_attachment; falling back",
            s3_path,
            exc_info=True,
        )
        return None
    return modality, binary_content_for_media(raw, mime_type, identifier=filename)
