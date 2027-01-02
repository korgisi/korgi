"""OpenRouter model extensions for native multimodal outputs (image, audio, video).

`pydantic_ai`'s `OpenRouterModel` and `OpenRouterStreamedResponse` ignore
OpenRouter's `images` and `audio` fields on chat-completion messages and
streaming deltas. This module subclasses both to decode those payloads into
standard `FilePart` entries (`BinaryImage` for `image/*`, `BinaryContent` for
audio/video/other binary media) so the step loop can persist them via the
unified generated-file pipeline without triggering output retries.
"""

from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from openai.types.chat import (
    ChatCompletionContentPartInputAudioParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
)
from openai.types.chat.chat_completion_content_part_input_audio_param import InputAudio
from openai.types.chat.chat_completion_content_part_param import File, FileFile
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FilePart,
    ModelResponse,
    ModelResponseStreamEvent,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openrouter import (
    OpenRouterModel,
    OpenRouterStreamedResponse,
)
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings

logger = logging.getLogger(__name__)

_AUDIO_FORMAT_MEDIA_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "aac": "audio/aac",
    "webm": "audio/webm",
    "pcm": "audio/pcm",
    "pcm16": "audio/pcm",
}

_AUDIO_INPUT_FORMAT_BY_MEDIA_TYPE: dict[str, str] = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mpga": "mp3",
    "audio/ogg": "ogg",
    "audio/oga": "ogg",
    "audio/opus": "opus",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/aiff": "aiff",
    "audio/x-aiff": "aiff",
    "audio/webm": "webm",
    "audio/pcm": "pcm16",
    "audio/l16": "pcm16",
}


def _binary_input_modality(item: BinaryContent) -> str | None:
    cleaned = (item.media_type or "").split(";", 1)[0].strip().lower()
    if cleaned.startswith("image/"):
        return "image"
    if cleaned.startswith("video/"):
        return "video"
    if cleaned.startswith("audio/"):
        return "audio"
    if cleaned == "application/pdf" or item.is_document:
        return "file"
    return None


def _unsupported_input_text_part(
    modality: str, media_type: str
) -> ChatCompletionContentPartTextParam:
    return ChatCompletionContentPartTextParam(
        type="text",
        text=f"[Unsupported {modality} input omitted: {media_type}]",
    )


def _extra_field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is not None:
        return value
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping):
        return extra.get(name)
    return None


def _media_type_for_audio_format(fmt: str | None) -> str:
    if not isinstance(fmt, str):
        return "audio/wav"
    cleaned = fmt.strip().lower()
    if "/" in cleaned:
        return cleaned
    return _AUDIO_FORMAT_MEDIA_TYPES.get(cleaned, "audio/wav")


def _binary_from_data_uri(uri: str) -> BinaryContent | None:
    if not uri.startswith("data:"):
        return None
    try:
        header = uri[5:].split(",", 1)[0]
        mime = header.split(";", 1)[0].strip().lower()
        if mime.startswith("image/"):
            return BinaryImage.from_data_uri(uri)
        return BinaryContent.from_data_uri(uri)
    except Exception:
        logger.warning(
            "Skipping malformed OpenRouter multimodal data URI (prefix=%r)",
            uri[:48],
            exc_info=True,
        )
        return None


def _binary_from_audio_base64(
    data: str, *, fmt: str | None = None
) -> BinaryContent | None:
    if data.startswith("data:"):
        return _binary_from_data_uri(data)
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        logger.warning("Skipping malformed OpenRouter base64 audio payload")
        return None
    if not raw:
        return None
    return BinaryContent(data=raw, media_type=_media_type_for_audio_format(fmt))


def _extract_image_url(item: Any) -> str | None:
    if isinstance(item, str):
        return item
    image_url = _extra_field(item, "image_url")
    if isinstance(image_url, str):
        return image_url
    url = _extra_field(image_url, "url")
    if isinstance(url, str):
        return url
    direct_url = _extra_field(item, "url")
    if isinstance(direct_url, str):
        return direct_url
    return None


def _decode_images_field(images: Any) -> list[FilePart]:
    if not isinstance(images, list):
        return []
    parts: list[FilePart] = []
    for item in images:
        url = _extract_image_url(item)
        if not url:
            continue
        binary = _binary_from_data_uri(url)
        if binary is not None:
            parts.append(FilePart(content=binary))
    return parts


def _decode_audio_field(audio: Any) -> FilePart | None:
    if audio is None:
        return None
    data = _extra_field(audio, "data")
    if not isinstance(data, str) or not data:
        return None
    fmt = _extra_field(audio, "format")
    binary = _binary_from_audio_base64(data, fmt=fmt if isinstance(fmt, str) else None)
    if binary is None:
        return None
    return FilePart(content=binary)


def extract_multimodal_file_parts(message: Any) -> list[FilePart]:
    """Decode `images` and `audio` fields from an OpenRouter message object."""
    parts = _decode_images_field(_extra_field(message, "images"))
    audio_part = _decode_audio_field(_extra_field(message, "audio"))
    if audio_part is not None:
        parts.append(audio_part)
    return parts


@dataclass
class _AudioBuffer:
    chunks: list[str] = field(default_factory=list)
    fmt: str | None = None


@dataclass
class KorgiOpenRouterStreamedResponse(OpenRouterStreamedResponse):
    """Extends `OpenRouterStreamedResponse` to capture streamed `images` and
    incremental base64 `audio` deltas as `FilePart` events."""

    _multimodal_image_seq: int = field(default=0, init=False, repr=False)
    _multimodal_audio_seq: int = field(default=0, init=False, repr=False)
    _active_audio_id: str = field(default="default", init=False, repr=False)
    _audio_buffers: dict[str, _AudioBuffer] = field(
        default_factory=dict, init=False, repr=False
    )

    def _map_part_delta(self, choice: Any) -> Iterable[ModelResponseStreamEvent]:
        yield from super()._map_part_delta(choice)
        delta = getattr(choice, "delta", None)
        if delta is None:
            return

        images = _extra_field(delta, "images")
        for part in _decode_images_field(images):
            seq = self._multimodal_image_seq
            self._multimodal_image_seq += 1
            yield self._parts_manager.handle_part(
                vendor_part_id=f"image_{seq}",
                part=part,
            )

        audio = _extra_field(delta, "audio")
        if audio is None:
            return
        data = _extra_field(audio, "data")
        fmt = _extra_field(audio, "format")
        audio_id = _extra_field(audio, "id")
        if isinstance(audio_id, str) and audio_id:
            self._active_audio_id = audio_id
        if not isinstance(data, str) or not data:
            if isinstance(fmt, str) and fmt and self._active_audio_id in self._audio_buffers:
                self._audio_buffers[self._active_audio_id].fmt = fmt
            return
        if data.startswith("data:"):
            binary = _binary_from_data_uri(data)
            if binary is not None:
                seq = self._multimodal_audio_seq
                self._multimodal_audio_seq += 1
                yield self._parts_manager.handle_part(
                    vendor_part_id=f"audio_{seq}",
                    part=FilePart(content=binary),
                )
            return
        buf = self._audio_buffers.setdefault(self._active_audio_id, _AudioBuffer())
        buf.chunks.append(data)
        if isinstance(fmt, str) and fmt:
            buf.fmt = fmt

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in super()._get_event_iterator():
            yield event
        for buf in self._audio_buffers.values():
            if not buf.chunks:
                continue
            combined = "".join(buf.chunks)
            binary = _binary_from_audio_base64(combined, fmt=buf.fmt)
            if binary is None:
                continue
            seq = self._multimodal_audio_seq
            self._multimodal_audio_seq += 1
            yield self._parts_manager.handle_part(
                vendor_part_id=f"audio_{seq}",
                part=FilePart(content=binary),
            )
        self._audio_buffers.clear()


class KorgiOpenRouterModel(OpenRouterModel):
    """`OpenRouterModel` subclass that preserves native multimodal outputs
    (`images`, `audio`) on both streaming and non-streaming responses and maps
    OpenRouter-supported audio and PDF binary inputs cleanly."""

    def __init__(
        self,
        model_name: str,
        *,
        provider: Literal["openrouter"] | Provider[Any] = "openrouter",
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
        input_modalities: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            model_name,
            provider=provider,
            profile=profile,
            settings=settings,
        )
        self._input_modalities: tuple[str, ...] | None = (
            tuple(
                dict.fromkeys(
                    m.strip().lower()
                    for m in input_modalities
                    if isinstance(m, str) and m.strip()
                )
            )
            if input_modalities is not None
            else None
        )

    async def _map_binary_content_item(
        self, item: BinaryContent
    ) -> ChatCompletionContentPartParam:
        cleaned_media_type = (item.media_type or "").split(";", 1)[0].strip().lower()
        modality = _binary_input_modality(item)
        if (
            self._input_modalities is not None
            and modality is not None
            and modality not in self._input_modalities
        ):
            return _unsupported_input_text_part(modality, cleaned_media_type or item.media_type)

        if item.is_audio:
            fmt = _AUDIO_INPUT_FORMAT_BY_MEDIA_TYPE.get(cleaned_media_type)
            if fmt is None:
                return _unsupported_input_text_part("audio", cleaned_media_type or item.media_type)
            profile = OpenAIModelProfile.from_profile(self.profile)
            audio_data = (
                item.data_uri
                if profile.openai_chat_audio_input_encoding == "uri"
                else item.base64
            )
            return cast(
                ChatCompletionContentPartParam,
                ChatCompletionContentPartInputAudioParam(
                    type="input_audio",
                    input_audio=cast(InputAudio, {"data": audio_data, "format": fmt}),
                ),
            )

        if cleaned_media_type == "application/pdf" or (
            item.is_document
            and self._input_modalities is not None
            and "file" in self._input_modalities
        ):
            filename = item.identifier or (
                "document.pdf"
                if cleaned_media_type == "application/pdf"
                else f"document.{cleaned_media_type.rsplit('/', 1)[-1] or 'bin'}"
            )
            return File(
                type="file",
                file=FileFile(
                    file_data=item.data_uri,
                    filename=filename,
                ),
            )

        return await super()._map_binary_content_item(item)

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        if (
            model_request_parameters.allow_image_output
            and not self.profile.supports_image_output
        ):
            model_request_parameters = replace(
                model_request_parameters, allow_image_output=False
            )
        return super().prepare_request(model_settings, model_request_parameters)

    def _process_response(self, response: Any) -> ModelResponse:
        model_response = super()._process_response(response)
        choices = getattr(response, "choices", None)
        if not choices:
            return model_response
        message = getattr(choices[0], "message", None)
        file_parts = extract_multimodal_file_parts(message)
        if file_parts:
            model_response.parts.extend(file_parts)
        return model_response

    @property
    def _streamed_response_cls(self):
        return KorgiOpenRouterStreamedResponse
