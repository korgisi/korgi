"""Unit tests for modality-aware native file input routing, rehydration, and fallbacks."""

from __future__ import annotations

import asyncio
import base64
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.openrouter_multimodal import KorgiOpenRouterModel
from src.deps import RunDeps
from src.tools.retrieve_attachment import AttachmentResult, retrieve_attachment
from src.workflow.history import dump_model_message, strip_binary_parts
from src.workflow.loop import run_step_loop
from src.workflow.multimodal_inputs import (
    build_in_memory_user_prompt,
    find_latest_rehydratable_generated_media,
    input_modality_for_mime,
    parse_attachment_markers,
)
from src.workflow.state import WorkflowDeps

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
PDF_BYTES = b"%PDF-1.7 fake content"
OGG_BYTES = b"OggS-fake-audio"
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42"


class _FakeStorage:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        if key not in self.objects:
            raise FileNotFoundError(key)
        data = self.objects[key]
        if len(data) > max_bytes:
            raise ValueError("object too large")
        return data

    async def sign(self, key: str, **_kwargs) -> str:
        return f"https://s3.local/{key}"


async def _drain_queue(queue: asyncio.Queue[str | None]) -> list[str]:
    items: list[str] = []
    while not queue.empty():
        item = queue.get_nowait()
        if item is not None:
            items.append(item)
    return items


def _make_deps(
    prompt: str,
    *,
    input_modalities: tuple[str, ...] | None = None,
    output_modalities: tuple[str, ...] | None = None,
    supports_tools: bool | None = True,
    max_inline_media_bytes: int | None = None,
    history: list | None = None,
) -> WorkflowDeps:
    return WorkflowDeps(
        event_queue=asyncio.Queue(),
        abort_event=asyncio.Event(),
        thread_id="chat-1",
        resource_id="user-1",
        run_id="run-1",
        prompt=prompt,
        context_instructions="Test instructions",
        final_text_collector=[],
        message_history=list(history or []),
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        supports_tools=supports_tools,
        max_inline_media_bytes=max_inline_media_bytes,
    )


class TestOpenRouterBinaryInputMapping(unittest.IsolatedAsyncioTestCase):
    async def test_maps_extended_audio_and_pdf_and_omits_unsupported(self) -> None:
        provider = OpenRouterProvider(api_key="test-key")
        model = KorgiOpenRouterModel(
            "google/gemini-2.5-pro",
            provider=provider,
            input_modalities=("text", "image", "audio", "file"),
        )

        ogg = BinaryContent(data=OGG_BYTES, media_type="audio/ogg", identifier="note.ogg")
        mapped_audio = await model._map_binary_content_item(ogg)
        self.assertEqual(mapped_audio["type"], "input_audio")
        self.assertEqual(mapped_audio["input_audio"]["format"], "ogg")  # type: ignore[index]

        flac = BinaryContent(data=b"fLaC", media_type="audio/flac", identifier="song.flac")
        mapped_flac = await model._map_binary_content_item(flac)
        self.assertEqual(mapped_flac["input_audio"]["format"], "flac")  # type: ignore[index]

        pdf = BinaryContent(data=PDF_BYTES, media_type="application/pdf", identifier="spec.pdf")
        mapped_pdf = await model._map_binary_content_item(pdf)
        self.assertEqual(mapped_pdf["type"], "file")
        self.assertEqual(mapped_pdf["file"]["filename"], "spec.pdf")  # type: ignore[index]

        video = BinaryContent(data=MP4_BYTES, media_type="video/mp4", identifier="clip.mp4")
        mapped_video = await model._map_binary_content_item(video)
        self.assertEqual(mapped_video["type"], "text")
        self.assertIn("Unsupported video input omitted", mapped_video["text"])  # type: ignore[index]


class TestMultimodalInputRouting(unittest.IsolatedAsyncioTestCase):
    def test_input_modality_for_mime_and_marker_parsing(self) -> None:
        self.assertEqual(input_modality_for_mime("image/png"), "image")
        self.assertEqual(input_modality_for_mime("video/mp4"), "video")
        self.assertEqual(input_modality_for_mime("audio/ogg; codecs=opus"), "audio")
        self.assertEqual(input_modality_for_mime("application/pdf"), "file")
        self.assertIsNone(input_modality_for_mime("text/plain"))
        self.assertIsNone(input_modality_for_mime("application/json"))

        refs = parse_attachment_markers(
            "Check [ATTACHMENT: uploads/a.png (image/png) — use retrieve_attachment] "
            "and [ATTACHMENT: uploads/notes.md (text/markdown)]"
        )
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].modality, "image")
        self.assertIsNone(refs[1].modality)

    async def test_routes_supported_media_in_memory_and_keeps_storage_binary_free(self) -> None:
        storage = _FakeStorage(
            {
                "uploads/pic.png": PNG_BYTES,
                "uploads/doc.pdf": PDF_BYTES,
                "uploads/notes.txt": b"hello world",
            }
        )
        prompt = (
            "Review [ATTACHMENT: uploads/pic.png (image/png)] "
            "[ATTACHMENT: uploads/doc.pdf (application/pdf)] "
            "[ATTACHMENT: uploads/notes.txt (text/plain)]"
        )
        deps = _make_deps(
            prompt,
            input_modalities=("text", "image", "file"),
            output_modalities=("text",),
            supports_tools=True,
        )
        seen_contents: list[object] = []

        class _InspectingModel(ScriptedModel):
            async def request(self, messages, model_settings, model_request_parameters):
                for msg in messages:
                    if isinstance(msg, ModelRequest):
                        for part in msg.parts:
                            if isinstance(part, UserPromptPart):
                                seen_contents.append(part.content)
                return await super().request(messages, model_settings, model_request_parameters)

        model = _InspectingModel([ScriptedTurn(text="Looks good.")])

        async def _readable(key: str, *, chat_id: str | None = None) -> bool:
            return key in storage.objects

        async def _meta(key: str, *, chat_id: str | None = None):
            return (key.rsplit("/", 1)[-1], None)

        with (
            patch("src.workflow.multimodal_inputs.get_storage", return_value=storage),
            patch("src.workflow.multimodal_inputs.key_is_readable", side_effect=_readable),
            patch("src.workflow.multimodal_inputs.readable_file_metadata", side_effect=_meta),
        ):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: Agent(model),
                prompt=prompt,
                usage_agent_name="chat",
                usage_model_name="google/gemini-2.5-pro",
            )

        self.assertEqual(result.status, "completed")
        self.assertEqual(deps.data_parts_collector, [])
        self.assertTrue(seen_contents)
        first_user = seen_contents[0]
        self.assertIsInstance(first_user, list)
        self.assertTrue(any(isinstance(item, BinaryImage) for item in first_user))
        self.assertTrue(
            any(
                isinstance(item, BinaryContent) and item.media_type == "application/pdf"
                for item in first_user
            )
        )
        # Persisted prompt request stays strictly binary-free.
        dumped = dump_model_message(deps.new_messages[0])
        self.assertEqual(dumped["parts"][0]["content"], prompt)

    async def test_emits_fallback_for_unsupported_and_oversized_and_pre_extracts_without_tools(
        self,
    ) -> None:
        storage = _FakeStorage(
            {
                "uploads/clip.mp4": MP4_BYTES,
                "uploads/huge.png": PNG_BYTES * 10,
            }
        )
        prompt = (
            "Inspect [ATTACHMENT: uploads/clip.mp4 (video/mp4)] "
            "and [ATTACHMENT: uploads/huge.png (image/png)]"
        )
        deps = _make_deps(
            prompt,
            input_modalities=("text", "image"),
            output_modalities=("text",),
            supports_tools=False,
            max_inline_media_bytes=len(PNG_BYTES),
        )
        run_deps = RunDeps(thread_id="chat-1", resource_id="user-1")

        async def _readable(key: str, *, chat_id: str | None = None) -> bool:
            return key in storage.objects

        async def _meta(key: str, *, chat_id: str | None = None):
            return (key.rsplit("/", 1)[-1], None)

        async def _fake_extract(rd, *, s3_path, instruction, mime_type):
            return AttachmentResult(
                success=True,
                content=f"Extracted summary for {s3_path}",
                s3_path=s3_path,
                mime_type=mime_type,
            )

        with (
            patch("src.workflow.multimodal_inputs.get_storage", return_value=storage),
            patch("src.workflow.multimodal_inputs.key_is_readable", side_effect=_readable),
            patch("src.workflow.multimodal_inputs.readable_file_metadata", side_effect=_meta),
            patch(
                "src.tools.retrieve_attachment.extract_attachment_text_for_deps",
                side_effect=_fake_extract,
            ),
        ):
            out = await build_in_memory_user_prompt(
                prompt=prompt,
                history=[],
                model_id="anthropic/claude-sonnet-4",
                deps=deps,
                run_deps=run_deps,
            )

        self.assertIsInstance(out, list)
        self.assertIn("Extracted summary for uploads/clip.mp4", out[0])
        self.assertIn("Extracted summary for uploads/huge.png", out[0])

        reasons = {
            part["data"]["filename"]: part["data"]["reason"]
            for part in deps.data_parts_collector
        }
        self.assertEqual(
            reasons,
            {"clip.mp4": "unsupported_modality", "huge.png": "size_limit"},
        )
        events = await _drain_queue(deps.event_queue)
        self.assertEqual(len(events), 2)
        self.assertTrue(all("data-attachment-fallback" in ev for ev in events))

    def test_rehydration_rules_for_signature_model_switch_and_compaction(self) -> None:
        same_model_signed = ModelResponse(
            parts=[TextPart(content="[ATTACHMENT: generated/img-1.png (image/png)]")],
            model_name="google/gemini-image",
            provider_details={"thought_signature": "sig-abc"},
        )
        self.assertIsNone(
            find_latest_rehydratable_generated_media(
                [same_model_signed],
                active_model_id="google/gemini-image",
                editable_modalities={"image"},
            )
        )

        # Switching models drops thought_signature applicability -> rehydrate!
        switched = find_latest_rehydratable_generated_media(
            [same_model_signed],
            active_model_id="openai/gpt-image-1",
            editable_modalities={"image"},
        )
        assert switched is not None
        self.assertEqual(switched.s3_key, "generated/img-1.png")

        # Post-compaction summary prompt carrying marker -> rehydrate!
        compacted = ModelRequest(
            parts=[
                UserPromptPart(
                    content="Summary: generated [ATTACHMENT: generated/img-2.png (image/png)]."
                )
            ]
        )
        post_compaction = find_latest_rehydratable_generated_media(
            [compacted],
            active_model_id="google/gemini-image",
            editable_modalities={"image"},
        )
        assert post_compaction is not None
        self.assertEqual(post_compaction.s3_key, "generated/img-2.png")

    async def test_retrieve_attachment_returns_native_media_tool_return_and_strips_on_dump(
        self,
    ) -> None:
        storage = _FakeStorage({"uploads/old.png": PNG_BYTES})
        deps = RunDeps(
            thread_id="chat-1",
            resource_id="user-1",
            chat_model="google/gemini-2.5-pro",
            input_modalities=("text", "image"),
        )
        ctx = SimpleNamespace(deps=deps)

        async def _readable(key: str, *, chat_id: str | None = None) -> bool:
            return key in storage.objects

        async def _meta(key: str, *, chat_id: str | None = None):
            return ("old.png", "image/png")

        with (
            patch("src.tools.retrieve_attachment.key_is_readable", side_effect=_readable),
            patch("src.tools.retrieve_attachment.readable_file_metadata", side_effect=_meta),
            patch("src.workflow.multimodal_inputs.get_storage", return_value=storage),
            patch("src.workflow.multimodal_inputs.readable_file_metadata", side_effect=_meta),
        ):
            result = await retrieve_attachment(
                ctx,  # type: ignore[arg-type]
                s3_path="uploads/old.png",
                instruction="Describe this image",
                mime_type="image/png",
            )

        self.assertIsInstance(result, ToolReturn)
        self.assertEqual(len(result.content or []), 1)
        self.assertIsInstance(result.content[0], BinaryImage)

        # Ensure strip_binary_parts removes raw bytes from ToolReturnPart/UserPromptPart.
        req = ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="retrieve_attachment",
                    tool_call_id="tc-1",
                    content=result.content[0],
                )
            ]
        )
        stripped = strip_binary_parts(req)
        dumped = dump_model_message(stripped)
        self.assertNotIn(base64.b64encode(PNG_BYTES).decode(), str(dumped))
        self.assertEqual(
            dumped["parts"][0]["content"]["omittedBinary"],
            True,
        )

        # Unsupported model falls back instead of returning ToolReturn.
        unsupported_deps = replace(deps, input_modalities=("text",))
        with (
            patch("src.tools.retrieve_attachment.key_is_readable", side_effect=_readable),
            patch("src.tools.retrieve_attachment.get_storage", return_value=storage),
            patch(
                "src.tools.retrieve_attachment._extract_with_agent",
                return_value=AttachmentResult(
                    success=True,
                    content="fallback description",
                    s3_path="uploads/old.png",
                    mime_type="image/png",
                ),
            ),
        ):
            fallback_result = await retrieve_attachment(
                SimpleNamespace(deps=unsupported_deps),  # type: ignore[arg-type]
                s3_path="uploads/old.png",
                instruction="Describe this image",
                mime_type="image/png",
            )
        self.assertIsInstance(fallback_result, AttachmentResult)
        self.assertEqual(fallback_result.content, "fallback description")


if __name__ == "__main__":
    unittest.main()
