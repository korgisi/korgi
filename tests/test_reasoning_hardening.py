"""Unit tests for reasoning-effort gating, singleton settings isolation,
ThinkingPart token estimation, and partial reasoning persistence."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import RunUsage

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.core.chat_model import (
    DEFAULT_CHAT_MODEL_ID,
    DEFAULT_RETRIEVAL_MODEL_ID,
    DEFAULT_SMALL_MODEL_ID,
    configure_models,
)
from src.core.openrouter import OpenRouterClient, configure_openrouter
from src.core.run_limits import RunLimits
from src.core.ui_messages import to_chat_messages
from src.db.models import Message
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_ABORTED,
    RUN_COMPLETED,
    RUN_INTERRUPTED,
    STOP_TIMEOUT,
)
from src.tools.retrieve_attachment import _extract_with_agent
from src.workflow import agents
from src.workflow.chat_title import generate_chat_title
from src.workflow.compaction import compact_messages, estimate_message_tokens
from src.workflow.error_utils import stream_error_explanation
from src.workflow.goal_verifier import GoalVerification, verify_goal_completion
from src.workflow.loop import run_step_loop
from src.workflow.resume import plan_resume
from src.workflow.run_record import build_run_record
from src.workflow.state import WorkflowDeps


def _mock_openrouter_client(*, reasoning_ids: set[str]) -> OpenRouterClient:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "~deepseek/deepseek-flash-latest",
                        "context_length": 128000,
                        "supported_parameters": (
                            ["tools", "reasoning"]
                            if "~deepseek/deepseek-flash-latest" in reasoning_ids
                            else ["tools"]
                        ),
                    },
                    {
                        "id": DEFAULT_RETRIEVAL_MODEL_ID,
                        "context_length": 128000,
                        "supported_parameters": (
                            ["tools", "reasoning"]
                            if DEFAULT_RETRIEVAL_MODEL_ID in reasoning_ids
                            else ["tools"]
                        ),
                    },
                    {
                        "id": "openai/gpt-4o-mini",
                        "context_length": 128000,
                        "supported_parameters": ["tools"],
                    },
                ]
            },
        )

    return OpenRouterClient("sk-test", transport=httpx.MockTransport(handler))


class TestHelperAgentReasoningGating(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        configure_openrouter(None)
        configure_models(
            default_model=DEFAULT_CHAT_MODEL_ID,
            small_model=DEFAULT_SMALL_MODEL_ID,
        )

    async def test_helper_calls_gate_reasoning_on_model_capability(self) -> None:
        client = _mock_openrouter_client(
            reasoning_ids={"~deepseek/deepseek-flash-latest"}
        )
        self.addAsyncCleanup(client.aclose)
        configure_openrouter(client)

        fake_result = SimpleNamespace(
            output="Short summary",
            usage=RunUsage,
            new_messages=list,
        )
        compactor = MagicMock()
        compactor.run = AsyncMock(return_value=fake_result)
        titler = MagicMock()
        titler.run = AsyncMock(return_value=SimpleNamespace(output="Budget Plan"))
        verifier = MagicMock()
        verifier.run = AsyncMock(
            return_value=SimpleNamespace(
                output=GoalVerification(verified=True, missing=[]),
                usage=RunUsage,
                new_messages=list,
            )
        )

        messages = [ModelRequest(parts=[UserPromptPart(content="Hello")])]
        with (
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
            patch("src.workflow.chat_title.chat_title_agent", return_value=titler),
            patch(
                "src.workflow.chat_title.ChatRepository.set_title_if_unchanged",
                AsyncMock(return_value=False),
            ),
            patch("src.workflow.agents.goal_verifier_agent", return_value=verifier),
        ):
            await compact_messages(messages)
            await generate_chat_title(chat_id="c1", user_id="u1", text="Hello")
            await verify_goal_completion(
                objective="Finish", summary="Done", evidence="ok"
            )

        self.assertEqual(
            compactor.run.await_args.kwargs["model_settings"]["openrouter_reasoning"],
            {"effort": "none", "exclude": True},
        )
        self.assertEqual(
            titler.run.await_args.kwargs["model_settings"]["openrouter_reasoning"],
            {"effort": "none", "exclude": True},
        )
        self.assertEqual(
            verifier.run.await_args.kwargs["model_settings"]["openrouter_reasoning"],
            {"effort": "low", "exclude": False},
        )

        # Switch SMALL_MODEL to a non-reasoning model: no `model_settings` override is sent.
        configure_models(
            default_model=DEFAULT_CHAT_MODEL_ID,
            small_model="openai/gpt-4o-mini",
        )
        compactor.run.reset_mock()
        verifier.run.reset_mock()
        with (
            patch("src.workflow.compaction.compaction_agent", return_value=compactor),
            patch("src.workflow.agents.goal_verifier_agent", return_value=verifier),
        ):
            await compact_messages(messages)
            await verify_goal_completion(
                objective="Finish", summary="Done", evidence="ok"
            )

        self.assertNotIn("model_settings", compactor.run.await_args.kwargs)
        self.assertNotIn("model_settings", verifier.run.await_args.kwargs)

    async def test_error_explainer_gates_reasoning_on_capability(self) -> None:
        client = _mock_openrouter_client(
            reasoning_ids={"~deepseek/deepseek-flash-latest"}
        )
        self.addAsyncCleanup(client.aclose)
        configure_openrouter(client)

        async def empty_stream(*_args, **_kwargs):
            if False:
                yield ""

        stream_obj = MagicMock()
        stream_obj.stream_text = empty_stream
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=stream_obj)
        cm.__aexit__ = AsyncMock(return_value=None)
        explainer = MagicMock()
        explainer.run_stream = MagicMock(return_value=cm)

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with patch(
            "src.workflow.error_utils.error_explanation_agent",
            return_value=explainer,
        ):
            await stream_error_explanation(
                queue=queue, prompt="Hi", error=RuntimeError("boom")
            )

        self.assertEqual(
            explainer.run_stream.call_args.kwargs["model_settings"][
                "openrouter_reasoning"
            ],
            {"effort": "none", "exclude": True},
        )

    async def test_retrieval_agent_gates_reasoning_on_capability(self) -> None:
        client = _mock_openrouter_client(reasoning_ids={DEFAULT_RETRIEVAL_MODEL_ID})
        self.addAsyncCleanup(client.aclose)
        configure_openrouter(client)

        retriever = MagicMock()
        retriever.run = AsyncMock(
            return_value=SimpleNamespace(
                output="Extracted text",
                usage=RunUsage,
                new_messages=list,
            )
        )
        ctx = SimpleNamespace(deps=RunDeps(thread_id="c1"))
        with patch(
            "src.tools.retrieve_attachment._get_retrieval_agent",
            return_value=retriever,
        ):
            res = await _extract_with_agent(
                ctx,  # type: ignore[arg-type]
                file_content="raw body",
                instruction="summarize",
                s3_path="uploads/1",
                mime_type="text/plain",
                thread_id="c1",
                started=0.0,
            )
        self.assertTrue(res.success)
        self.assertEqual(
            retriever.run.await_args.kwargs["model_settings"]["openrouter_reasoning"],
            {"effort": "low", "exclude": False},
        )

    def test_openrouter_prepare_request_does_not_pop_from_singleton_settings(
        self,
    ) -> None:
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "sk-test"}):
            agents.compaction_agent.cache_clear()
            self.addCleanup(agents.compaction_agent.cache_clear)
            singleton = agents.compaction_agent()
            before = dict(singleton.model_settings or {})
            model = OpenRouterModel(
                "deepseek/deepseek-chat",
                provider=OpenRouterProvider(api_key="sk-test"),
            )
            run_override = {"openrouter_reasoning": {"effort": "none", "exclude": True}}
            from pydantic_ai.settings import merge_model_settings

            merged = merge_model_settings(singleton.model_settings, run_override)
            prepared, _ = model.prepare_request(merged, ModelRequestParameters())

            self.assertEqual(singleton.model_settings, before)
            self.assertEqual(
                prepared["extra_body"]["reasoning"],
                {"effort": "none", "exclude": True},
            )


class TestThinkingTokenEstimationAndPartialPersistence(
    unittest.IsolatedAsyncioTestCase
):
    def test_estimate_message_tokens_counts_thinking_part_content(self) -> None:
        without_thinking = ModelResponse(parts=[TextPart(content="Hi")])
        with_thinking = ModelResponse(
            parts=[
                ThinkingPart(content="x" * 400, signature="sig" * 200),
                TextPart(content="Hi"),
            ]
        )
        self.assertGreaterEqual(
            estimate_message_tokens(with_thinking)
            - estimate_message_tokens(without_thinking),
            100,
        )

    def test_build_run_record_persists_partial_reasoning_on_abort_only(self) -> None:
        # User abort mid-reasoning (no answer text yet): reasoning block is saved.
        aborted = build_run_record(
            run_id="r-abort",
            chat_id="c1",
            user_id="u1",
            model="m",
            prompt="Think hard",
            user_message=None,
            assistant_message_id="a1",
            final_text="",
            final_reasoning="Step 1: analyze constraints.",
            tool_calls=[],
            usage=[],
            new_messages=[],
            finish_reason="aborted",
            error=None,
        )
        self.assertEqual(aborted.status, RUN_ABORTED)
        self.assertEqual(len(aborted.assistant_messages), 1)
        self.assertEqual(
            aborted.assistant_messages[0].content["parts"],
            [
                {
                    "part_kind": "thinking",
                    "content": "Step 1: analyze constraints.",
                    "id": None,
                    "signature": None,
                    "provider_name": None,
                    "provider_details": None,
                }
            ],
        )

        # Server crash (`interrupted`) mid-reasoning with no answer text yet:
        # do NOT write a thinking-only ModelResponse so plan_resume re-runs the turn.
        interrupted = build_run_record(
            run_id="r-int",
            chat_id="c1",
            user_id="u1",
            model="m",
            prompt="Think hard",
            user_message=None,
            assistant_message_id="a2",
            final_text="",
            final_reasoning="Step 1: cut off before text.",
            tool_calls=[],
            usage=[],
            new_messages=[],
            finish_reason="interrupted",
            error=None,
        )
        self.assertEqual(interrupted.status, RUN_INTERRUPTED)
        self.assertEqual(interrupted.assistant_messages, ())
        plan = plan_resume([ModelRequest(parts=[UserPromptPart(content="Think hard")])])
        self.assertFalse(plan.already_completed)

    async def test_timeout_mid_step_preserves_partial_reasoning_with_notice(
        self,
    ) -> None:
        agent: Agent[RunDeps, str] = Agent(ScriptedModel([]), deps_type=RunDeps)
        model = ScriptedModel(
            [
                ScriptedTurn(
                    thinking="Partial thought before timeout.",
                    text="Partial answer.",
                )
            ]
        )
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            prompt="Go",
            context_instructions="",
            final_text_collector=[],
            limits=RunLimits(max_steps=5, max_cost_usd=1.0, timeout_seconds=5.0),
        )

        async def on_r_delta(_rid: str, delta: str) -> None:
            deps.final_reasoning_collector.append(delta)
            raise TimeoutError("step timed out mid-reasoning")

        with agent.override(model=model):
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt="Go",
                usage_agent_name="chat",
                usage_model_name="fake",
                on_reasoning_delta=on_r_delta,
            )

        self.assertEqual(
            (result.status, result.stop_reason), (RUN_COMPLETED, STOP_TIMEOUT)
        )
        self.assertEqual(len(result.messages), 1)
        last = result.messages[-1]
        self.assertIsInstance(last, ModelResponse)
        assert isinstance(last, ModelResponse)
        self.assertIsInstance(last.parts[0], ThinkingPart)
        self.assertEqual(last.parts[0].content, "Partial thought before timeout.")
        self.assertIsInstance(last.parts[1], TextPart)

    async def test_slow_reasoning_lookup_times_out_without_exceeding_run_deadline(
        self,
    ) -> None:
        agent: Agent[RunDeps, str] = Agent(ScriptedModel([]), deps_type=RunDeps)
        model = ScriptedModel([ScriptedTurn(text="Fast reply.")])
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c1",
            resource_id="u1",
            prompt="Go",
            context_instructions="",
            final_text_collector=[],
            limits=RunLimits(max_steps=5, max_cost_usd=1.0, timeout_seconds=0.03),
        )

        async def stalled_lookup(_model_id: str, **_kwargs):
            await asyncio.sleep(5.0)
            return {"openrouter_reasoning": {"effort": "medium", "exclude": False}}

        with (
            patch(
                "src.workflow.loop.resolve_reasoning_model_settings",
                side_effect=stalled_lookup,
            ),
            agent.override(model=model),
        ):
            result = await asyncio.wait_for(
                run_step_loop(
                    deps,
                    agent_factory=lambda: agent,
                    prompt="Go",
                    usage_agent_name="chat",
                    usage_model_name="openrouter:slow/catalog",
                ),
                timeout=0.5,
            )

        self.assertEqual(
            (result.status, result.stop_reason), (RUN_COMPLETED, STOP_TIMEOUT)
        )

    def test_ui_messages_preserves_interleaved_reasoning_and_text_order(
        self,
    ) -> None:
        def msg(msg_id: str, role: str, seq: int, content: dict) -> Message:
            return Message(
                id=msg_id,
                chat_id="c1",
                user_id="u1",
                run_id="r1",
                role=role,
                kind=content["kind"],
                seq=seq,
                content=content,
            )

        rows = [
            msg(
                "u1",
                "user",
                0,
                {
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "Go"}],
                },
            ),
            msg(
                "a1",
                "assistant",
                1,
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "thinking", "content": "Thought 1"},
                        {"part_kind": "text", "content": "Preamble 1."},
                        {
                            "part_kind": "tool-call",
                            "tool_name": "calc",
                            "args": {},
                            "tool_call_id": "c1",
                        },
                    ],
                },
            ),
            msg(
                "a1:1",
                "assistant",
                2,
                {
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "tool-return",
                            "tool_name": "calc",
                            "tool_call_id": "c1",
                            "content": "4",
                        }
                    ],
                },
            ),
            msg(
                "a1:2",
                "assistant",
                3,
                {
                    "kind": "response",
                    "parts": [
                        {"part_kind": "thinking", "content": "Thought 2"},
                        {"part_kind": "text", "content": "Final 2."},
                    ],
                },
            ),
        ]
        messages = to_chat_messages(rows)
        self.assertEqual(
            messages[1].parts,
            [
                {"type": "reasoning", "text": "Thought 1"},
                {"type": "text", "text": "Preamble 1."},
                {"type": "reasoning", "text": "Thought 2"},
                {"type": "text", "text": "Final 2."},
            ],
        )


if __name__ == "__main__":
    unittest.main()
