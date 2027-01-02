"""Tests for native multimodal model outputs (image, audio, video)."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FilePart,
    ModelRequest,
    ModelResponse,
    TextPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openrouter import (
    _OpenRouterChatCompletion,
    _OpenRouterChatCompletionChunk,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.generated_files import GeneratedFileRef
from src.core.openrouter_multimodal import (
    KorgiOpenRouterModel,
    KorgiOpenRouterStreamedResponse,
    extract_multimodal_file_parts,
)
from src.core.ui_messages import _assistant_parts
from src.deps import RunDeps
from src.workflow.history import dump_model_message, load_model_message
from src.workflow.loop import run_step_loop
from src.workflow.multimodal_outputs import (
    process_response_file_parts,
    response_is_non_image_file_only,
)
from src.workflow.state import WorkflowDeps
from src.workflow.streaming import collect_response_text

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
PNG_DATA_URI = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"
AUDIO_BYTES = b"fake-audio-payload-1234"
AUDIO_B64 = base64.b64encode(AUDIO_BYTES).decode()


class _FakeAsyncChunkStream:
    def __init__(self, chunks: list[object]) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class TestOpenRouterMultimodalParsing(unittest.IsolatedAsyncioTestCase):
    def test_extracts_images_and_audio_from_completion_message(self) -> None:
        completion = _OpenRouterChatCompletion.model_validate(
            {
                "id": "gen-1",
                "object": "chat.completion",
                "created": 123,
                "model": "google/gemini-nano-banana-3",
                "provider": "Google",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Here you go.",
                            "images": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": PNG_DATA_URI},
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "not-a-data-uri"},
                                },
                            ],
                            "audio": {
                                "id": "aud-1",
                                "data": AUDIO_B64,
                                "expires_at": 1735689600,
                                "transcript": "Here you go.",
                                "format": "mp3",
                            },
                        },
                    }
                ],
            }
        )
        parts = extract_multimodal_file_parts(completion.choices[0].message)
        self.assertEqual(len(parts), 2)
        self.assertIsInstance(parts[0].content, BinaryImage)
        self.assertEqual(parts[0].content.media_type, "image/png")
        self.assertEqual(parts[0].content.data, PNG_BYTES)
        self.assertIsInstance(parts[1].content, BinaryContent)
        self.assertEqual(parts[1].content.media_type, "audio/mpeg")
        self.assertEqual(parts[1].content.data, AUDIO_BYTES)

    def test_model_process_response_appends_file_parts(self) -> None:
        provider = OpenRouterProvider(api_key="test-key")
        model = KorgiOpenRouterModel("google/gemini-nano-banana-3", provider=provider)
        completion = _OpenRouterChatCompletion.model_validate(
            {
                "id": "gen-2",
                "object": "chat.completion",
                "created": 123,
                "model": "google/gemini-nano-banana-3",
                "provider": "Google",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "images": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": PNG_DATA_URI},
                                }
                            ],
                        },
                    }
                ],
            }
        )
        model_response = model._process_response(completion)
        self.assertEqual(len(model_response.parts), 1)
        self.assertIsInstance(model_response.parts[0], FilePart)
        self.assertIsInstance(model_response.parts[0].content, BinaryImage)
        self.assertEqual(model_response.parts[0].content.data, PNG_BYTES)

    async def test_streamed_response_emits_multiple_images_and_chunked_audio(
        self,
    ) -> None:
        mid = len(AUDIO_B64) // 2
        chunks = [
            _OpenRouterChatCompletionChunk.model_validate(
                {
                    "id": "gen-s1",
                    "object": "chat.completion.chunk",
                    "created": 123,
                    "model": "google/gemini-nano-banana-3",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": "Generated media.",
                                "images": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": PNG_DATA_URI},
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": PNG_DATA_URI},
                                    },
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            _OpenRouterChatCompletionChunk.model_validate(
                {
                    "id": "gen-s1",
                    "object": "chat.completion.chunk",
                    "created": 123,
                    "model": "google/gemini-nano-banana-3",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "audio": {
                                    "id": "a1",
                                    "data": AUDIO_B64[:mid],
                                    "format": "wav",
                                }
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            _OpenRouterChatCompletionChunk.model_validate(
                {
                    "id": "gen-s1",
                    "object": "chat.completion.chunk",
                    "created": 123,
                    "model": "google/gemini-nano-banana-3",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"audio": {"id": "a1", "data": AUDIO_B64[mid:]}},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ),
        ]
        stream = KorgiOpenRouterStreamedResponse(
            model_request_parameters=ModelRequestParameters(),
            _model_name="google/gemini-nano-banana-3",
            _model_profile=OpenRouterProvider(api_key="test-key").model_profile(
                "google/gemini-nano-banana-3"
            ),
            _response=_FakeAsyncChunkStream(chunks),  # type: ignore[arg-type]
            _provider_name="openrouter",
            _provider_url="https://openrouter.ai/api/v1",
            _provider_timestamp=None,
        )
        async for _ in stream:
            pass
        response = stream.get()
        file_parts = [p for p in response.parts if isinstance(p, FilePart)]
        text_parts = [p for p in response.parts if isinstance(p, TextPart)]
        self.assertEqual("".join(p.content for p in text_parts), "Generated media.")
        self.assertEqual(len(file_parts), 3)
        self.assertIsInstance(file_parts[0].content, BinaryImage)
        self.assertIsInstance(file_parts[1].content, BinaryImage)
        self.assertEqual(file_parts[2].content.media_type, "audio/wav")
        self.assertEqual(file_parts[2].content.data, AUDIO_BYTES)

    def test_prepare_request_clears_allow_image_output_when_profile_lacks_flag(
        self,
    ) -> None:
        provider = OpenRouterProvider(api_key="test-key")
        for model_id in (
            "deepseek/deepseek-flash-latest",
            "google/gemini-nano-banana-3",
        ):
            model = KorgiOpenRouterModel(model_id, provider=provider)
            params = ModelRequestParameters(allow_image_output=True)
            _settings, prepared = model.prepare_request(None, params)
            self.assertFalse(prepared.allow_image_output)


class TestMultimodalProcessingAndReplay(unittest.IsolatedAsyncioTestCase):
    def _make_deps(self, *, persist_fn=None) -> WorkflowDeps:
        return WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="chat-1",
            resource_id="user-1",
            prompt="Draw a corgi",
            context_instructions="",
            final_text_collector=[],
            run_id="run-1",
            persist_generated_file=persist_fn,
        )

    async def test_persists_files_replaces_with_marker_and_strips_from_ui_text(
        self,
    ) -> None:
        persisted: list[dict] = []

        async def fake_persist(**kwargs):
            key = f"generated/test-{len(persisted) + 1}"
            ref = GeneratedFileRef(
                s3_key=key,
                filename="image.png",
                media_type=kwargs["media_type"],
                size_bytes=len(kwargs["data"]),
            )
            kwargs["collector"].append(ref)
            persisted.append(kwargs)
            return ref

        deps = self._make_deps(persist_fn=fake_persist)
        response = ModelResponse(
            parts=[
                TextPart(content="Here is your image."),
                FilePart(content=BinaryImage(data=PNG_BYTES, media_type="image/png")),
            ]
        )
        sanitized = await process_response_file_parts(response, deps=deps)
        self.assertFalse(any(isinstance(p, FilePart) for p in sanitized.parts))
        self.assertEqual(len(deps.generated_files_collector), 1)
        self.assertEqual(
            deps.generated_files_collector[0].s3_key, "generated/test-1"
        )

        dumped = dump_model_message(sanitized)
        self.assertFalse(any(p.get("part_kind") == "file" for p in dumped["parts"]))
        self.assertIn("[ATTACHMENT: generated/test-1", json.dumps(dumped))
        self.assertEqual(collect_response_text([sanitized]), "Here is your image.")
        ui_parts = _assistant_parts([dumped])
        self.assertEqual(
            ui_parts, [{"type": "text", "text": "Here is your image."}]
        )

        # Follow-up turn loading the dumped response replays cleanly without binary blobs.
        reloaded = load_model_message(dumped)
        agent: Agent[RunDeps, str | BinaryImage | DeferredToolRequests] = Agent(
            ScriptedModel([ScriptedTurn(text="I can edit generated/test-1.")]),
            deps_type=RunDeps,
            output_type=[str, BinaryImage, DeferredToolRequests],
        )
        followup_deps = self._make_deps()
        followup_deps.message_history = [
            ModelRequest(parts=[]),
            reloaded,
        ]
        result = await run_step_loop(
            followup_deps,
            agent_factory=lambda: agent,
            prompt="Make it brighter",
            usage_agent_name="chat",
            usage_model_name="fake-model",
        )
        self.assertEqual(result.status, "completed")
        self.assertIn("generated/test-1", result.output)

    async def test_failure_preserves_text_and_drops_binary_part(self) -> None:
        async def failing_persist(**kwargs):
            await kwargs["event_queue"].put(
                json.dumps(
                    {
                        "type": "data-file",
                        "id": "f1",
                        "data": {"id": "f1", "status": "error", "error": "boom"},
                    }
                )
            )
            raise RuntimeError("boom")

        deps = self._make_deps(persist_fn=failing_persist)
        response = ModelResponse(
            parts=[
                TextPart(content="Summary preserved."),
                FilePart(content=BinaryImage(data=PNG_BYTES, media_type="image/png")),
            ]
        )
        sanitized = await process_response_file_parts(response, deps=deps)
        self.assertEqual(collect_response_text([sanitized]), "Summary preserved.")
        self.assertFalse(any(isinstance(p, FilePart) for p in sanitized.parts))
        self.assertEqual(deps.generated_files_collector, [])
        dumped = dump_model_message(sanitized)
        self.assertNotIn("base64", json.dumps(dumped))

    def test_response_is_non_image_file_only(self) -> None:
        audio_only = ModelResponse(
            parts=[FilePart(content=BinaryContent(data=AUDIO_BYTES, media_type="audio/mpeg"))]
        )
        image_only = ModelResponse(
            parts=[FilePart(content=BinaryImage(data=PNG_BYTES, media_type="image/png"))]
        )
        text_and_audio = ModelResponse(
            parts=[
                TextPart(content="Hi"),
                FilePart(content=BinaryContent(data=AUDIO_BYTES, media_type="audio/mpeg")),
            ]
        )
        self.assertTrue(response_is_non_image_file_only(audio_only))
        self.assertFalse(response_is_non_image_file_only(image_only))
        self.assertFalse(response_is_non_image_file_only(text_and_audio))

    async def test_child_run_skips_multimodal_model_settings(self) -> None:
        called = {"count": 0}

        async def fake_resolve(_model_id: str | None):
            called["count"] += 1
            return {"extra_body": {"modalities": ["image", "text"]}}

        agent: Agent[RunDeps, str | BinaryImage | DeferredToolRequests] = Agent(
            ScriptedModel([ScriptedTurn(text="ok")]),
            deps_type=RunDeps,
            output_type=[str, BinaryImage, DeferredToolRequests],
        )
        with patch(
            "src.workflow.loop.resolve_multimodal_model_settings",
            side_effect=fake_resolve,
        ):
            child_deps = self._make_deps()
            child_deps.is_child_run = True
            await run_step_loop(
                child_deps,
                agent_factory=lambda: agent,
                prompt="Run subtask",
                usage_agent_name="subagent",
                usage_model_name="google/gemini-nano-banana-3",
            )
            self.assertEqual(called["count"], 0)

            parent_deps = self._make_deps()
            parent_deps.is_child_run = False
            await run_step_loop(
                parent_deps,
                agent_factory=lambda: agent,
                prompt="Generate image",
                usage_agent_name="chat",
                usage_model_name="google/gemini-nano-banana-3",
            )
            self.assertEqual(called["count"], 1)

    async def test_usage_recorded_before_file_persistence_cancellation(self) -> None:
        async def cancelled_persist(**_kwargs):
            raise asyncio.CancelledError

        deps = self._make_deps(persist_fn=cancelled_persist)
        agent: Agent[RunDeps, str | BinaryImage | DeferredToolRequests] = Agent(
            ScriptedModel(
                [
                    ScriptedTurn(
                        files=[BinaryImage(data=PNG_BYTES, media_type="image/png")],
                        input_tokens=42,
                        output_tokens=17,
                        cost_usd=0.05,
                    )
                ]
            ),
            deps_type=RunDeps,
            output_type=[str, BinaryImage, DeferredToolRequests],
        )
        with self.assertRaises(asyncio.CancelledError):
            await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt="Draw a corgi",
                usage_agent_name="chat",
                usage_model_name="fake-model",
            )
        self.assertEqual(len(deps.usage_collector), 1)
        self.assertEqual(deps.usage_collector[0]["tokens"]["input"], 42)
        self.assertEqual(deps.usage_collector[0]["tokens"]["output"], 17)
        self.assertEqual(deps.usage_collector[0]["costUsd"], 0.05)


if __name__ == "__main__":
    unittest.main()
