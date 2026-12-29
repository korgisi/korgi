"""Tests for lifespan-scoped HTTP/2 OpenRouterProvider reuse and clean shutdown."""

from __future__ import annotations

import asyncio
import json
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai.messages import ModelRequest, UserPromptPart
from secret_fakes import SECRET_SETTINGS
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.core.openrouter import (
    OPENROUTER_KEEPALIVE_EXPIRY_SECONDS,
    OPENROUTER_MAX_CONNECTIONS,
    OPENROUTER_MAX_KEEPALIVE_CONNECTIONS,
    OpenRouterClient,
    build_openrouter_http_client,
    get_openrouter,
    get_openrouter_provider,
)
from src.core.settings import Settings
from src.deps import RunDeps
from src.workflow import agents
from src.workflow.chat import run_chat_turn
from src.workflow.chat_title import NEW_CHAT_TITLE, generate_chat_title
from src.workflow.compaction import compact_messages
from src.workflow.goal_verifier import verify_goal_completion
from src.workflow.state import WorkflowDeps
from src.workflow.subagent_profiles import subagent_for
from src.workflow.subagents import run_subagent


def _make_settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **ADMIN_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
    )


def _sse_completion_response(model: str, text: str) -> httpx.Response:
    chunks = [
        {
            "id": "gen-1",
            "provider": "OpenRouterTest",
            "model": model,
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": text},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "gen-1",
            "provider": "OpenRouterTest",
            "model": model,
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "total_tokens": 16,
                "cost": 0.0001,
            },
        },
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body.encode("utf-8"),
    )


def _json_completion_response(model: str, text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-2",
            "provider": "OpenRouterTest",
            "model": model,
            "object": "chat.completion",
            "created": 1_700_000_000,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
                "cost": 0.00005,
            },
        },
    )


def _tool_completion_response(
    model: str, tool_name: str, arguments: dict
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-3",
            "provider": "OpenRouterTest",
            "model": model,
            "object": "chat.completion",
            "created": 1_700_000_000,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_out_1",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 6,
                "total_tokens": 21,
                "cost": 0.00005,
            },
        },
    )


class TestOpenRouterHttp2PoolAndLifespan(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        agents.chat_agent.cache_clear()
        agents.compaction_agent.cache_clear()
        agents.chat_title_agent.cache_clear()
        agents.error_explanation_agent.cache_clear()
        agents.goal_verifier_agent.cache_clear()
        subagent_for.cache_clear()

    async def test_http_client_enables_http2_and_configured_pool_limits(self) -> None:
        http_client = build_openrouter_http_client()
        try:
            pool = http_client._transport._pool  # type: ignore[attr-defined]
            self.assertTrue(pool._http2)
            self.assertEqual(pool._max_connections, OPENROUTER_MAX_CONNECTIONS)
            self.assertEqual(
                pool._max_keepalive_connections,
                OPENROUTER_MAX_KEEPALIVE_CONNECTIONS,
            )
            self.assertEqual(
                pool._keepalive_expiry,
                OPENROUTER_KEEPALIVE_EXPIRY_SECONDS,
            )
        finally:
            await http_client.aclose()

    async def test_consecutive_runs_across_model_overrides_share_provider_and_pool(
        self,
    ) -> None:
        seen_requests: list[tuple[str, str, dict]] = []

        class FakeOpenRouterTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                if request.url.path.endswith("/models"):
                    seen_requests.append((request.method, request.url.path, {}))
                    return httpx.Response(
                        200,
                        json={
                            "data": [
                                {
                                    "id": "anthropic/claude-sonnet-4.5",
                                    "name": "Claude Sonnet",
                                    "context_length": 200_000,
                                },
                                {
                                    "id": "moonshotai/kimi-k3.2-flash",
                                    "name": "Kimi Flash",
                                    "context_length": 256_000,
                                },
                                {
                                    "id": "~deepseek/deepseek-flash-latest",
                                    "name": "DeepSeek Flash",
                                    "context_length": 128_000,
                                },
                            ]
                        },
                    )
                payload = json.loads(request.content.decode("utf-8"))
                seen_requests.append((request.method, request.url.path, payload))
                model = payload["model"]
                if payload.get("stream"):
                    return _sse_completion_response(model, f"Reply from {model}")
                tools = payload.get("tools") or []
                output_tool = next(
                    (
                        t["function"]["name"]
                        for t in tools
                        if t["function"]["name"] == "final_result"
                    ),
                    None,
                )
                if output_tool is not None:
                    return _tool_completion_response(
                        model, output_tool, {"verified": True, "missing": []}
                    )
                return _json_completion_response(model, f"Reply from {model}")

        openrouter = OpenRouterClient(
            "sk-or-test",
            transport=FakeOpenRouterTransport(),
        )
        app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=MagicMock(recover=AsyncMock(), shutdown=AsyncMock()),
            openrouter=openrouter,
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ResourceWarning)
            async with app.router.lifespan_context(app):
                shared_provider = get_openrouter_provider()
                self.assertIsNotNone(shared_provider)
                self.assertIs(shared_provider, openrouter.provider)
                shared_http_client = openrouter.http_client
                self.assertFalse(shared_http_client.is_closed)

                # Startup prewarm populates /models in the background.
                if openrouter._prewarm_task is not None:
                    await openrouter._prewarm_task
                models_calls_after_prewarm = sum(
                    1 for _, path, _ in seen_requests if path.endswith("/models")
                )
                self.assertEqual(models_calls_after_prewarm, 1)

                # Disallow cold provider creation via infer_provider for every run below.
                with patch(
                    "pydantic_ai.models.infer_provider",
                    side_effect=AssertionError(
                        "Cold OpenRouterProvider must never be instantiated per run"
                    ),
                ):
                    for idx, override_model in enumerate(
                        (
                            "openrouter:anthropic/claude-sonnet-4.5",
                            "openrouter:moonshotai/kimi-k3.2-flash",
                            "~deepseek/deepseek-flash-latest",
                        ),
                        start=1,
                    ):
                        final_text: list[str] = []
                        deps = WorkflowDeps(
                            event_queue=asyncio.Queue(),
                            abort_event=asyncio.Event(),
                            thread_id=f"chat-{idx}",
                            resource_id="user-1",
                            prompt=f"Hello {idx}",
                            context_instructions="",
                            final_text_collector=final_text,
                            tool_calls_collector={},
                            usage_collector=[],
                            chat_model=override_model,
                        )
                        await run_chat_turn(deps)
                        expected_bare = override_model.removeprefix("openrouter:")
                        self.assertEqual(
                            "".join(final_text), f"Reply from {expected_bare}"
                        )

                    # Child sub-agent run shares the exact same provider & HTTP/2 pool.
                    parent_ctx = SimpleNamespace(
                        deps=RunDeps(
                            thread_id="chat-sub",
                            run_id="parent-1",
                            chat_model="openrouter:moonshotai/kimi-k3.2-flash",
                        )
                    )
                    sub_res = await run_subagent(
                        parent_ctx,  # type: ignore[arg-type]
                        description="Quick analysis",
                        prompt="Check numbers",
                        agent_type="analyst",
                    )
                    self.assertTrue(sub_res.success)
                    self.assertEqual(
                        sub_res.answer, "Reply from moonshotai/kimi-k3.2-flash"
                    )

                    # Compaction, chat title, and goal verifier runs also share the pool.
                    compacted = await compact_messages(
                        [ModelRequest(parts=[UserPromptPart(content="Hello world")])]
                    )
                    self.assertIsNotNone(compacted)

                    with (
                        patch(
                            "src.workflow.chat_title.ChatRepository.set_title_if_unchanged",
                            new=AsyncMock(return_value=True),
                        ) as set_title,
                        patch("src.workflow.chat_title.publish_chat_updated"),
                    ):
                        await generate_chat_title(
                            chat_id="chat-1", user_id="user-1", text="Build a parser"
                        )
                    set_title.assert_awaited_once_with(
                        "chat-1",
                        placeholder=NEW_CHAT_TITLE,
                        title="Reply from ~deepseek/deepseek-flash-latest",
                    )

                    verification = await verify_goal_completion(
                        objective="Finish task",
                        summary="Done",
                        evidence="- result calculate: 42",
                    )
                    self.assertTrue(verification.verified)

                self.assertIs(openrouter.provider, shared_provider)
                self.assertIs(openrouter.http_client, shared_http_client)
                # Cached Agent singletons hold lazy model strings rather than
                # pinning a lifespan-specific HTTP client in `@cache`.
                self.assertIsInstance(agents.chat_agent().model, str)
                # Zero extra /models fetches occurred during any of the runs above.
                total_models_calls = sum(
                    1 for _, path, _ in seen_requests if path.endswith("/models")
                )
                self.assertEqual(total_models_calls, 1)
                completion_models = [
                    body["model"]
                    for _, path, body in seen_requests
                    if path.endswith("/chat/completions")
                ]
                self.assertEqual(
                    completion_models[:4],
                    [
                        "anthropic/claude-sonnet-4.5",
                        "moonshotai/kimi-k3.2-flash",
                        "~deepseek/deepseek-flash-latest",
                        "moonshotai/kimi-k3.2-flash",
                    ],
                )

            # Lifespan exit cleanly closes the shared HTTP/2 client and clears globals.
            self.assertTrue(shared_http_client.is_closed)
            self.assertIsNone(get_openrouter())
            self.assertIsNone(get_openrouter_provider())

            # A second lifespan reuses the cached Agent singletons without
            # hitting the closed HTTP client from the first lifespan.
            second_openrouter = OpenRouterClient(
                "sk-or-test",
                transport=FakeOpenRouterTransport(),
            )
            second_app = create_app(
                _make_settings(),
                engine=create_async_engine("sqlite+aiosqlite://"),
                run_engine=MagicMock(recover=AsyncMock(), shutdown=AsyncMock()),
                openrouter=second_openrouter,
            )
            async with second_app.router.lifespan_context(second_app):
                second_http_client = second_openrouter.http_client
                if second_openrouter._prewarm_task is not None:
                    await second_openrouter._prewarm_task
                compacted_again = await compact_messages(
                    [ModelRequest(parts=[UserPromptPart(content="Second lifespan")])]
                )
                self.assertIsNotNone(compacted_again)
            self.assertTrue(second_http_client.is_closed)

        resource_warnings = [
            w for w in caught_warnings if issubclass(w.category, ResourceWarning)
        ]
        self.assertEqual(resource_warnings, [])

    async def test_lifespan_shutdown_cancels_inflight_prewarm_and_closes_cleanly(
        self,
    ) -> None:
        gate = asyncio.Event()
        started = asyncio.Event()

        class HangingModelsTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                started.set()
                await gate.wait()
                return httpx.Response(200, json={"data": []})

        openrouter = OpenRouterClient(
            "sk-or-test",
            transport=HangingModelsTransport(),
        )
        app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=MagicMock(recover=AsyncMock(), shutdown=AsyncMock()),
            openrouter=openrouter,
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ResourceWarning)
            async with app.router.lifespan_context(app):
                shared_http_client = openrouter.http_client
                await asyncio.wait_for(started.wait(), timeout=1.0)
            self.assertTrue(shared_http_client.is_closed)
            self.assertIsNone(openrouter._prewarm_task)
            self.assertIsNone(openrouter._fetch_task)

        resource_warnings = [
            w for w in caught_warnings if issubclass(w.category, ResourceWarning)
        ]
        self.assertEqual(resource_warnings, [])

    async def test_lifespan_startup_failure_cancels_prewarm_and_closes_client(
        self,
    ) -> None:
        gate = asyncio.Event()
        started = asyncio.Event()
        captured_clients: list[httpx.AsyncClient] = []

        class HangingModelsTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                started.set()
                await gate.wait()
                return httpx.Response(200, json={"data": []})

        openrouter = OpenRouterClient(
            "sk-or-test",
            transport=HangingModelsTransport(),
        )

        async def failing_startup() -> None:
            await asyncio.wait_for(started.wait(), timeout=1.0)
            captured_clients.append(openrouter.http_client)
            raise RuntimeError("startup hook failed")

        scheduler = MagicMock(start=AsyncMock(), stop=AsyncMock())
        app = create_app(
            _make_settings(),
            engine=create_async_engine("sqlite+aiosqlite://"),
            scheduler=scheduler,
            run_engine=MagicMock(recover=AsyncMock(), shutdown=AsyncMock()),
            openrouter=openrouter,
            on_startup=failing_startup,
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ResourceWarning)
            with self.assertRaisesRegex(RuntimeError, "startup hook failed"):
                async with app.router.lifespan_context(app):
                    pass

            self.assertEqual(len(captured_clients), 1)
            self.assertTrue(captured_clients[0].is_closed)
            self.assertIsNone(openrouter._prewarm_task)
            self.assertIsNone(openrouter._fetch_task)
            self.assertIsNone(get_openrouter())
            self.assertIsNone(get_openrouter_provider())
            scheduler.stop.assert_not_awaited()

        resource_warnings = [
            w for w in caught_warnings if issubclass(w.category, ResourceWarning)
        ]
        self.assertEqual(resource_warnings, [])


if __name__ == "__main__":
    unittest.main()
