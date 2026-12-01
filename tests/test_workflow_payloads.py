"""
Unit tests for `src.workflow.payloads` — the pure helpers that shape one
agent call's `RunUsage` into a JSON-safe record and derive the files a run
produced.

Each test is written INPUT → OUTPUT: we build a concrete input, call the
helper once, and assert on the exact resulting dict.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import RequestUsage, RunUsage

from src.deps import RunDeps
from src.workflow.loop import run_step_loop
from src.workflow.payloads import (
    build_agent_call_usage,
    extract_generated_files,
)
from src.workflow.state import WorkflowDeps


def _usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    requests: int = 0,
    tool_calls: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
) -> RunUsage:
    """Tiny ctor shim so tests stay readable."""
    return RunUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        requests=requests,
        tool_calls=tool_calls,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


@dataclass
class _FakeAgentResult:
    """Minimal stand-in for the AgentRunResult methods used by payloads."""

    messages: list[Any]
    run_usage: RunUsage

    def new_messages(self) -> list[Any]:
        return self.messages

    def usage(self) -> RunUsage:
        return self.run_usage


def _response(*, cost: float | None = None, text: str = "ok") -> ModelResponse:
    details = {"cost": cost} if cost is not None else None
    return ModelResponse(parts=[TextPart(content=text)], provider_details=details)


class TestBuildAgentCallUsage(unittest.TestCase):
    def test_full_shape(self) -> None:
        record = build_agent_call_usage(
            agent_name="classifier",
            model_name="openai:gpt-4o-mini",
            result=_FakeAgentResult(
                messages=[],
                run_usage=_usage(
                    input_tokens=100,
                    output_tokens=50,
                    requests=1,
                    tool_calls=2,
                    cache_read=10,
                    cache_write=5,
                ),
            ),
        )

        self.assertEqual(
            record,
            {
                "agent": "classifier",
                "model": "openai:gpt-4o-mini",
                "tokens": {
                    "input": 100,
                    "output": 50,
                    "total": 150,
                    "cacheRead": 10,
                    "cacheWrite": 5,
                },
                "requests": 1,
                "toolCalls": 2,
                "costUsd": 0.0,
            },
        )

    def test_zero_usage_preserves_zeros(self) -> None:
        """Empty usage must still produce a record — the call happened."""
        record = build_agent_call_usage(
            agent_name="evaluator",
            model_name="anthropic:claude-4.5",
            result=_FakeAgentResult(messages=[], run_usage=_usage()),
        )

        self.assertEqual(record["agent"], "evaluator")
        self.assertEqual(record["model"], "anthropic:claude-4.5")
        self.assertEqual(record["tokens"]["total"], 0)
        self.assertEqual(record["requests"], 0)
        self.assertEqual(record["costUsd"], 0.0)
        self.assertNotIn("cost", record)

    def test_model_name_captured_per_call(self) -> None:
        """Each record carries its own model — multi-model runs stay honest."""
        main = build_agent_call_usage(
            agent_name="executor",
            model_name="openai:gpt-4o",
            result=_FakeAgentResult(
                messages=[],
                run_usage=_usage(input_tokens=1, output_tokens=1, requests=1),
            ),
        )
        sub = build_agent_call_usage(
            agent_name="retrieve_attachment",
            model_name="google:gemini-2.0-flash",
            result=_FakeAgentResult(
                messages=[],
                run_usage=_usage(input_tokens=1, output_tokens=1, requests=1),
            ),
        )

        self.assertEqual(main["model"], "openai:gpt-4o")
        self.assertEqual(sub["model"], "google:gemini-2.0-flash")

    def test_sums_openrouter_cost_across_model_responses(self) -> None:
        """costUsd is the sum of provider_details['cost'] on every ModelResponse."""
        result = _FakeAgentResult(
            messages=[
                ModelRequest(parts=[UserPromptPart(content="hi")]),
                _response(cost=0.0012),
                ModelRequest(parts=[UserPromptPart(content="tool done")]),
                _response(cost=0.0003),
                _response(cost=None),  # missing cost → 0
            ],
            run_usage=_usage(input_tokens=10, output_tokens=5, requests=2),
        )

        record = build_agent_call_usage(
            agent_name="chat",
            model_name="openrouter:gpt-4o-mini",
            result=result,
        )

        self.assertAlmostEqual(record["costUsd"], 0.0015)
        self.assertNotIn("cost", record)

    def test_missing_provider_details_defaults_cost_to_zero(self) -> None:
        result = _FakeAgentResult(
            messages=[
                ModelResponse(parts=[TextPart(content="no details")]),
            ],
            run_usage=_usage(requests=1),
        )

        record = build_agent_call_usage(
            agent_name="chat",
            model_name="openrouter:gpt-4o-mini",
            result=result,
        )

        self.assertEqual(record["costUsd"], 0.0)
        self.assertNotIn("cost", record)

    def test_result_is_json_serialisable(self) -> None:
        record = build_agent_call_usage(
            agent_name="chat",
            model_name="openai:gpt-4o-mini",
            result=_FakeAgentResult(
                messages=[_response(cost=0.0001)],
                run_usage=_usage(input_tokens=1, output_tokens=1, requests=1),
            ),
        )

        json.dumps(record)  # must not raise


class TestExtractGeneratedFiles(unittest.TestCase):
    def test_extracts_successful_s3_file_outputs_and_carries_s3_path(self) -> None:
        """Only successful outputs with an `s3_path` become files; the key is the url."""
        tool_calls = [
            {
                "toolName": "some_transfer",
                "output": {
                    "success": True,
                    "s3_path": "generated/a",
                    "mime_type": "application/octet-stream",
                    "filename": "report.bin",
                },
            },
            {
                "toolName": "another_transfer",
                "output": {
                    "success": True,
                    "s3_path": "generated/i",
                    "content_type": "image/png",
                },
            },
            {
                "toolName": "web_search",
                "output": {"ok": True},
            },
            {
                "toolName": "failed_transfer",
                "output": {"success": False, "url": "https://..."},
            },
            {
                "toolName": "url_only",
                "output": {"success": True, "url": "https://example.com/no-s3"},
            },
        ]

        files = extract_generated_files(tool_calls)

        self.assertEqual(
            files,
            [
                {
                    "url": "generated/a",
                    "mediaType": "application/octet-stream",
                    "filename": "report.bin",
                },
                {
                    "url": "generated/i",
                    "mediaType": "image/png",
                    "filename": "file",
                },
            ],
        )

    def test_empty_or_non_file_inputs_yield_empty_list(self) -> None:
        self.assertEqual(extract_generated_files([]), [])
        self.assertEqual(
            extract_generated_files([{"toolName": "foo", "output": {}}]),
            [],
        )


def _openrouter_sse_response(*, reasoning_tokens: int, cost: float) -> httpx.Response:
    """Build an offline OpenRouter chat-completions SSE response with usage details."""
    chunks = [
        {
            "id": "gen-test-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek/deepseek-v4.1-flash",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "gen-test-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek/deepseek-v4.1-flash",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "gen-test-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek/deepseek-v4.1-flash",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": None,
                }
            ],
            "usage": {
                "prompt_tokens": 32,
                "completion_tokens": 5,
                "total_tokens": 37,
                "cost": cost,
                "completion_tokens_details": {
                    "reasoning_tokens": reasoning_tokens,
                },
            },
        },
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body.encode("utf-8"),
    )


class TestOpenRouterUsageExtraction(unittest.IsolatedAsyncioTestCase):
    """Guard against silent zero-token extraction when OpenRouter returns
    `completion_tokens_details.reasoning_tokens`."""

    def test_request_usage_extract_keeps_tokens_with_reasoning_details(self) -> None:
        base = {"prompt_tokens": 32, "completion_tokens": 5, "total_tokens": 37}
        payloads = {
            "no details": base,
            "reasoning 0": {**base, "completion_tokens_details": {"reasoning_tokens": 0}},
            "reasoning 5": {**base, "completion_tokens_details": {"reasoning_tokens": 5}},
        }
        for label, usage_payload in payloads.items():
            with self.subTest(label=label):
                extracted = RequestUsage.extract(
                    {"model": "deepseek/deepseek-v4.1-flash", "usage": usage_payload},
                    provider="openrouter",
                    provider_url="https://openrouter.ai/api/v1",
                    provider_fallback="openai",
                    api_flavor="chat",
                )
                self.assertEqual(extracted.input_tokens, 32)
                self.assertEqual(extracted.output_tokens, 5)
                self.assertEqual(extracted.total_tokens, 37)

    async def test_step_loop_records_openrouter_tokens_with_reasoning_details(self) -> None:
        for reasoning_tokens in (0, 5):
            with self.subTest(reasoning_tokens=reasoning_tokens):
                requests_made = 0

                def handler(_request: httpx.Request, rt: int = reasoning_tokens) -> httpx.Response:
                    nonlocal requests_made
                    requests_made += 1
                    return _openrouter_sse_response(reasoning_tokens=rt, cost=0.00042)

                transport = httpx.MockTransport(handler)
                async with httpx.AsyncClient(transport=transport) as client:
                    model = OpenRouterModel(
                        "deepseek/deepseek-v4.1-flash",
                        provider=OpenRouterProvider(api_key="test-key", http_client=client),
                    )
                    agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)
                    deps = WorkflowDeps(
                        event_queue=asyncio.Queue(),
                        abort_event=asyncio.Event(),
                        thread_id="chat-1",
                        resource_id="user-1",
                        run_id="run-1",
                        prompt="Say hi",
                        context_instructions="",
                        final_text_collector=[],
                        tool_calls_collector={},
                        usage_collector=[],
                    )

                    async def on_delta(_tid: str, delta: str) -> None:
                        deps.final_text_collector.append(delta)

                    with agent.override(model=model):
                        await run_step_loop(
                            deps,
                            agent_factory=lambda: agent,
                            prompt=deps.prompt,
                            usage_agent_name="chat",
                            usage_model_name="openrouter:deepseek/deepseek-v4.1-flash",
                            on_text_delta=on_delta,
                        )

                self.assertEqual(requests_made, 1)
                self.assertEqual(len(deps.usage_collector), 1)
                record = deps.usage_collector[0]
                self.assertEqual(record["tokens"]["input"], 32)
                self.assertEqual(record["tokens"]["output"], 5)
                self.assertEqual(record["tokens"]["total"], 37)
                self.assertAlmostEqual(record["costUsd"], 0.00042)


if __name__ == "__main__":
    unittest.main()
