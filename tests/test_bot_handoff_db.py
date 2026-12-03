"""Postgres + RunEngine + HTTP end-to-end tests and engine scenarios for
visible multi-bot turns (`hand_off_to_bot`):
- Visible bot-attributed assistant turns (`botId`, `botName`, `botAvatar`) and
  `[Bot: <Name>]: ` history prefixing for peer turns.
- Autonomous consecutive handoff cap (4) and reset on the next human message.
- Stop cancelling pending bot handoffs before they start.
- Mid-flight steering of a visible bot handoff turn.
- Restart recovery (`RunEngine.recover`) draining a persisted queued handoff as
  the target bot.

Skipped when PGHOST is unset.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import ChatRun
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_ABORTED
from src.domain.message.models import QUEUE_MODE_QUEUE
from src.domain.message.repository import MessageRepository
from src.runs.engine import RunEngine
from src.tools.bots import ask_bot, hand_off_to_bot, list_bots
from src.workflow.agents import _context_instructions, hide_incognito_tools
from src.workflow.run_record import build_queued_message
from src.workflow.tool_errors import ToolErrorRepair

V1 = "/api/v1"


def _msg_body(message_id: str, text: str, *, mode: str | None = None) -> dict:
    payload: dict[str, Any] = {
        "message": {"id": message_id, "parts": [{"type": "text", "text": text}]}
    }
    if mode is not None:
        payload["mode"] = mode
    return payload


def _chat_agent(model: ScriptedModel) -> Agent[RunDeps, str | DeferredToolRequests]:
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=[list_bots, ask_bot, hand_off_to_bot],
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
    )
    agent.instructions(_context_instructions)
    return agent


class _GatedStreamModel(ScriptedModel):
    def __init__(
        self,
        turns: list[ScriptedTurn],
        *,
        pause_on_call: int,
        entered: asyncio.Event,
        release: asyncio.Event,
        on_request=None,
    ) -> None:
        super().__init__(turns, on_request=on_request)
        self._pause_on_call = pause_on_call
        self._entered = entered
        self._release = release

    @contextlib.asynccontextmanager
    async def request_stream(
        self,
        messages,
        model_settings,
        model_request_parameters,
        run_context=None,
    ):
        if self.calls == self._pause_on_call:
            self._entered.set()
            await self._release.wait()
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as stream:
            yield stream


class TestBotHandoffDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        self.run_engine = RunEngine()
        self.app = create_app(
            self.settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)

    async def asyncTearDown(self) -> None:
        await self.run_engine.shutdown()
        await super().asyncTearDown()

    async def _wait_settled(self, engine: RunEngine | None = None) -> None:
        target = engine or self.run_engine
        while target._settling or target._by_id:
            pending = [
                t
                for t in (
                    *target._settling,
                    *(r.task for r in target._by_id.values() if r.task),
                )
                if not t.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    @contextlib.contextmanager
    def _with_model(self, model: ScriptedModel):
        agent = _chat_agent(model)
        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            yield

    async def _create_bot(
        self,
        name: str,
        *,
        avatar: str | None = None,
        persona: str | None = None,
        default_model_id: str | None = None,
    ) -> dict[str, Any]:
        res = await self.client.post(
            f"{V1}/bots",
            json={
                "name": name,
                "avatar": avatar,
                "persona": persona,
                "defaultModelId": default_model_id,
            },
        )
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()

    async def test_visible_handoff_turns_attribution_and_history_prefixing(
        self,
    ) -> None:
        researcher = await self._create_bot(
            "Researcher",
            avatar="microscope",
            persona="Argue with evidence.",
            default_model_id="openai/gpt-4o",
        )
        critic = await self._create_bot(
            "Critic",
            avatar="monocle",
            persona="Challenge assumptions.",
            default_model_id="anthropic/claude-sonnet-4",
        )

        seen_history_by_call: list[list[ModelMessage]] = []
        debate_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hand_off_to_bot",
                            args={
                                "bot_name": "Researcher",
                                "message": "Researcher, present the case for Rust.",
                            },
                            tool_call_id="tc-h1",
                        )
                    ]
                ),
                ScriptedTurn(text="Passing this over to Researcher."),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hand_off_to_bot",
                            args={
                                "bot_name": "Critic",
                                "message": "Critic, poke holes in my Rust case.",
                            },
                            tool_call_id="tc-h2",
                        )
                    ]
                ),
                ScriptedTurn(text="Rust eliminates data races at compile time."),
                ScriptedTurn(text="Borrow checker friction slows early prototyping."),
            ],
            on_request=lambda m: seen_history_by_call.append(list(m)),
        )

        with self._with_model(debate_model):
            res = await self.client.post(
                f"{V1}/chats/c1/messages",
                json=_msg_body("run-debate", "Have Researcher and Critic debate Rust."),
            )
            self.assertEqual(res.status_code, 200)
            await self._wait_settled()

        critic_history = seen_history_by_call[-1]
        assistant_texts = [
            part.content
            for msg in critic_history
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, TextPart)
        ]
        self.assertIn(
            "[Bot: Researcher]: Rust eliminates data races at compile time.",
            assistant_texts,
        )
        self.assertIn("Passing this over to Researcher.", assistant_texts)

        chat_detail = (await self.client.get(f"{V1}/chats/c1")).json()
        assistants = [m for m in chat_detail["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(assistants), 3)
        self.assertNotIn("botId", assistants[0]["metadata"])
        self.assertEqual(assistants[1]["metadata"]["botId"], researcher["id"])
        self.assertEqual(assistants[1]["metadata"]["botName"], "Researcher")
        self.assertEqual(assistants[1]["metadata"]["botAvatar"], "microscope")
        self.assertEqual(assistants[1]["metadata"]["model"], "openrouter:openai/gpt-4o")
        self.assertEqual(assistants[2]["metadata"]["botId"], critic["id"])
        self.assertEqual(assistants[2]["metadata"]["botName"], "Critic")
        self.assertEqual(assistants[2]["metadata"]["botAvatar"], "monocle")
        self.assertEqual(
            assistants[2]["metadata"]["model"], "openrouter:anthropic/claude-sonnet-4"
        )

    async def test_handoff_cap_blocks_fifth_and_human_message_resets_cap(self) -> None:
        await self._create_bot("Alpha", persona="Bot Alpha")
        await self._create_bot("Beta", persona="Bot Beta")
        seen_requests: list[str] = []

        def _handoff_turns(target: str, text: str, idx: int) -> list[ScriptedTurn]:
            return [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hand_off_to_bot",
                            args={"bot_name": target, "message": f"Go {target} #{idx}"},
                            tool_call_id=f"tc-h-{idx}",
                        )
                    ]
                ),
                ScriptedTurn(text=text),
            ]

        cap_model = ScriptedModel(
            [
                *_handoff_turns("Alpha", "H0->Alpha", 1),
                *_handoff_turns("Beta", "H1->Beta", 2),
                *_handoff_turns("Alpha", "H2->Alpha", 3),
                *_handoff_turns("Beta", "H3->Beta", 4),
                *_handoff_turns("Alpha", "H4 tried H5", 5),
            ],
            on_request=lambda msgs: seen_requests.append(str(msgs)),
        )

        with self._with_model(cap_model):
            res = await self.client.post(
                f"{V1}/chats/c1/messages",
                json=_msg_body("run-cap-1", "Keep debating"),
            )
            self.assertEqual(res.status_code, 200)
            await self._wait_settled()

        self.assertTrue(
            any("max_bot_handoffs_exceeded" in entry for entry in seen_requests)
        )
        chat1 = (await self.client.get(f"{V1}/chats/c1")).json()
        self.assertEqual(
            len([m for m in chat1["messages"] if m["role"] == "assistant"]), 5
        )

        reset_model = ScriptedModel(
            [
                *_handoff_turns("Alpha", "Human reset -> Alpha", 6),
                ScriptedTurn(text="Alpha answered after reset."),
            ]
        )
        with self._with_model(reset_model):
            res2 = await self.client.post(
                f"{V1}/chats/c1/messages",
                json=_msg_body("run-cap-2", "Continue one more round"),
            )
            self.assertEqual(res2.status_code, 200)
            await self._wait_settled()

        chat2 = (await self.client.get(f"{V1}/chats/c1")).json()
        self.assertEqual(
            len([m for m in chat2["messages"] if m["role"] == "assistant"]), 7
        )

    async def test_stop_cancels_pending_bot_handoffs_and_steering_works_mid_flight(
        self,
    ) -> None:
        await self._create_bot("Researcher", persona="Researcher")
        await self._create_bot("Critic", persona="Critic")

        # 1) Stop cancels pending bot handoffs before they start.
        handoff_queued = asyncio.Event()
        release_turn1 = asyncio.Event()
        gated_stop = _GatedStreamModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hand_off_to_bot",
                            args={
                                "bot_name": "Critic",
                                "message": "Critic should be cancelled on Stop.",
                            },
                            tool_call_id="tc-cancel-me",
                        )
                    ]
                ),
                ScriptedTurn(text="Should not finish"),
            ],
            pause_on_call=1,
            entered=handoff_queued,
            release=release_turn1,
        )

        with self._with_model(gated_stop):
            stream_task = asyncio.create_task(
                self.client.post(
                    f"{V1}/chats/c1/messages",
                    json=_msg_body("run-stop-handoff", "Hand off to Critic"),
                )
            )
            await asyncio.wait_for(handoff_queued.wait(), timeout=5)
            queued_before = (await self.client.get(f"{V1}/chats/c1/queue")).json()
            self.assertEqual(len(queued_before), 1)

            stop_res = await self.client.post(f"{V1}/runs/run-stop-handoff/stop")
            self.assertEqual(stop_res.status_code, 200)
            self.assertTrue(stop_res.json()["stopped"])
            release_turn1.set()
            await asyncio.wait_for(stream_task, timeout=5)
            await self._wait_settled()

        queued_after = (await self.client.get(f"{V1}/chats/c1/queue")).json()
        self.assertEqual(queued_after, [])
        async with self.Session() as session:
            runs = list((await session.scalars(select(ChatRun))).all())
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, RUN_ABORTED)

        # 2) Steering a visible handoff turn mid-flight delivers user input to the bot.
        bot_step_gate = asyncio.Event()
        release_bot = asyncio.Event()
        seen_bot_prompts: list[str] = []
        steerable = _GatedStreamModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hand_off_to_bot",
                            args={
                                "bot_name": "Researcher",
                                "message": "Researcher, analyze topic X.",
                            },
                            tool_call_id="tc-steer-handoff",
                        )
                    ]
                ),
                ScriptedTurn(text="Handing to Researcher."),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="list_bots", args={}, tool_call_id="tc-b"
                        )
                    ]
                ),
                ScriptedTurn(text="Focused on Europe as steered!"),
            ],
            pause_on_call=2,
            entered=bot_step_gate,
            release=release_bot,
            on_request=lambda msgs: seen_bot_prompts.append(str(msgs)),
        )

        with self._with_model(steerable):
            r_start = await self.client.post(
                f"{V1}/chats/c1/messages",
                json=_msg_body("run-steer-1", "Let Researcher take over"),
            )
            self.assertEqual(r_start.status_code, 200)
            await asyncio.wait_for(bot_step_gate.wait(), timeout=5)

            steer_task = asyncio.create_task(
                self.client.post(
                    f"{V1}/chats/c1/messages",
                    json=_msg_body(
                        "msg-steer-europe", "Focus only on Europe", mode="steer"
                    ),
                )
            )
            active_run = self.run_engine.active_for_chat("c1")
            self.assertIsNotNone(active_run)
            await asyncio.wait_for(active_run.steer_event.wait(), timeout=5)
            release_bot.set()
            steer_res = await asyncio.wait_for(steer_task, timeout=5)
            self.assertEqual(steer_res.status_code, 200)
            await self._wait_settled()

        self.assertTrue(
            any("Focus only on Europe" in entry for entry in seen_bot_prompts)
        )

    async def test_recover_drains_persisted_bot_handoff_as_target_bot(self) -> None:
        coder = await self._create_bot(
            "Coder",
            avatar="laptop",
            persona="Recover gracefully.",
            default_model_id="anthropic/claude-sonnet-4",
        )
        # Seed a pending queued bot handoff row as if left before restart.
        record = build_queued_message(
            message_id="handoff-after-restart",
            chat_id="c1",
            user_id="u1",
            run_id=None,  # type: ignore[arg-type]
            mode=QUEUE_MODE_QUEUE,
            prompt="Coder, finish the review after restart.",
            parts=[{"type": "text", "text": "Coder, finish the review after restart."}],
            target_bot_id=coder["id"],
        )
        await MessageRepository.enqueue_bot_handoff(record, max_consecutive=4)

        restarted_engine = RunEngine()
        self.addAsyncCleanup(restarted_engine.shutdown)
        with self._with_model(
            ScriptedModel([ScriptedTurn(text="Coder completed review after restart.")])
        ):
            await restarted_engine.recover()
            await self._wait_settled(restarted_engine)

        chat_detail = (await self.client.get(f"{V1}/chats/c1")).json()
        assistants = [m for m in chat_detail["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(assistants), 1)
        self.assertEqual(assistants[0]["metadata"]["botId"], coder["id"])
        self.assertEqual(assistants[0]["metadata"]["botName"], "Coder")
        self.assertEqual(
            assistants[0]["metadata"]["model"], "openrouter:anthropic/claude-sonnet-4"
        )
