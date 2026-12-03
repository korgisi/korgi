"""Postgres + RunEngine + HTTP end-to-end tests for live bot discovery
(`list_bots`) and in-turn bot consultation (`ask_bot`):
- Dynamic discovery of 5 bots created after a chat has already started.
- `ask_bot` running the target bot with its own persona, isolated memory, and
  preferred model, streaming live `data-bot-call` cards, and appearing in
  `GET /api/v1/runs/{id}` (`childRuns`).
- `abort_event` propagating across `ask_bot` when the parent run is stopped.

Skipped when PGHOST is unset.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ModelMessage, ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_ABORTED, RUN_COMPLETED, STOP_USER_ABORT
from src.runs.engine import RunEngine
from src.tools.bots import ask_bot, hand_off_to_bot, list_bots
from src.tools.memory import memory
from src.tools.search_chats import search_chats
from src.workflow import prompts
from src.workflow.agents import _context_instructions, hide_incognito_tools
from src.workflow.bot_consult import BOT_CONSULT_TOOLS, run_bot_consult
from src.workflow.tool_errors import ToolErrorRepair

V1 = "/api/v1"


def _parse_sse(text: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


def _msg_body(message_id: str, text: str) -> dict:
    return {
        "message": {"id": message_id, "parts": [{"type": "text", "text": text}]}
    }


def _chat_agent(model: ScriptedModel) -> Agent[RunDeps, str | DeferredToolRequests]:
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=[list_bots, ask_bot, hand_off_to_bot, memory, search_chats],
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
    )
    agent.instructions(_context_instructions)
    return agent


def _consult_agent() -> Agent[RunDeps, str | DeferredToolRequests]:
    agent: Agent[RunDeps, str | DeferredToolRequests] = Agent(
        ScriptedModel([]),
        name="bot_consult",
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=list(BOT_CONSULT_TOOLS),
        prepare_tools=hide_incognito_tools,
        capabilities=[ToolErrorRepair()],
        instructions=prompts.BOT_CONSULT,
    )
    agent.instructions(_context_instructions)
    return agent


class _GatedRequestModel(ScriptedModel):
    def __init__(
        self,
        turns: list[ScriptedTurn],
        *,
        entered: asyncio.Event,
        release: asyncio.Event,
    ) -> None:
        super().__init__(turns)
        self._entered = entered
        self._release = release

    async def request(self, messages, model_settings, model_request_parameters):
        self._entered.set()
        await self._release.wait()
        return await super().request(messages, model_settings, model_request_parameters)


class TestBotConsultDb(SharedDbTestCase):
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

    async def _wait_settled(self) -> None:
        while self.run_engine._settling or self.run_engine._by_id:
            pending = [
                t
                for t in (
                    *self.run_engine._settling,
                    *(r.task for r in self.run_engine._by_id.values() if r.task),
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
        description: str | None = None,
        avatar: str | None = None,
        persona: str | None = None,
        default_model_id: str | None = None,
    ) -> dict[str, Any]:
        res = await self.client.post(
            f"{V1}/bots",
            json={
                "name": name,
                "description": description,
                "avatar": avatar,
                "persona": persona,
                "defaultModelId": default_model_id,
            },
        )
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()

    async def test_dynamic_discovery_of_five_new_bots_and_ask_bot_run_inspector(
        self,
    ) -> None:
        # Turn 1 starts the chat before any bots exist.
        with self._with_model(
            ScriptedModel([ScriptedTurn(text="Started regular chat.")])
        ):
            r1 = await self.client.post(
                f"{V1}/chats/c1/messages", json=_msg_body("run-1", "Hello Korgi")
            )
            self.assertEqual(r1.status_code, 200)
        await self._wait_settled()

        # Create 5 bots after the chat has already started.
        coder = await self._create_bot(
            "Coder",
            description="Systems engineer",
            avatar="laptop",
            persona="Review code strictly for memory safety.",
            default_model_id="anthropic/claude-sonnet-4",
        )
        for name in ("Researcher", "Critic", "Writer", "Designer"):
            await self._create_bot(name, description=f"{name} specialist")

        mem_res = await self.client.post(
            f"{V1}/bots/{coder['id']}/memory",
            json={"content": "Repo uses Python 3.12 with unittest"},
        )
        self.assertEqual(mem_res.status_code, 201)

        seen_parent_messages: list[list[ModelMessage]] = []
        seen_coder_instructions: list[str] = []
        turn2_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="list_bots", args={}, tool_call_id="tc-list"
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ask_bot",
                            args={
                                "bot_name": "coder",
                                "prompt": "Check this snippet for bugs.",
                            },
                            tool_call_id="tc-ask",
                        )
                    ]
                ),
                ScriptedTurn(text="Coder found no issues and confirmed Python 3.12."),
            ],
            on_request=lambda msgs: seen_parent_messages.append(list(msgs)),
        )
        coder_model = ScriptedModel(
            [
                ScriptedTurn(
                    text="Snippet looks solid for Python 3.12 unittest.",
                    input_tokens=40,
                    output_tokens=15,
                    cost_usd=0.002,
                )
            ],
            on_instructions=seen_coder_instructions.append,
        )

        async def _patched_consult(ctx, *, bot_name: str, prompt: str):
            return await run_bot_consult(
                ctx,
                bot_name=bot_name,
                prompt=prompt,
                agent_factory=_consult_agent,
                model_override=coder_model,
            )

        with (
            self._with_model(turn2_model),
            patch(
                "src.workflow.bot_consult.run_bot_consult",
                side_effect=_patched_consult,
            ),
        ):
            r2 = await self.client.post(
                f"{V1}/chats/c1/messages",
                json=_msg_body("run-2", "Ask Coder to check this snippet."),
            )
            self.assertEqual(r2.status_code, 200)
        await self._wait_settled()

        # Verify list_bots saw all 5 newly created bots.
        list_return_str = str(seen_parent_messages[1])
        for name in ("Coder", "Researcher", "Critic", "Writer", "Designer"):
            self.assertIn(name, list_return_str)

        # Verify Coder ran with its own persona and isolated memory.
        self.assertTrue(seen_coder_instructions)
        self.assertIn(
            "Review code strictly for memory safety.", seen_coder_instructions[0]
        )
        self.assertIn("Repo uses Python 3.12 with unittest", seen_coder_instructions[0])

        # Verify live data-bot-call SSE frames.
        frames = _parse_sse(r2.text)
        bot_calls = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-bot-call"
        ]
        self.assertEqual([ev["status"] for ev in bot_calls], ["running", "completed"])
        self.assertEqual(bot_calls[0]["botId"], coder["id"])
        self.assertEqual(bot_calls[0]["botName"], "Coder")
        self.assertEqual(bot_calls[0]["botAvatar"], "laptop")
        self.assertEqual(bot_calls[0]["prompt"], "Check this snippet for bugs.")
        self.assertIsNone(bot_calls[0]["answer"])
        self.assertEqual(
            bot_calls[1]["answer"], "Snippet looks solid for Python 3.12 unittest."
        )
        child_run_id = bot_calls[0]["runId"]

        # Verify run inspector exposes child bot_consult run with bot metadata & model.
        parent_detail = (await self.client.get(f"{V1}/runs/run-2")).json()
        self.assertEqual(len(parent_detail["childRuns"]), 1)
        child_summary = parent_detail["childRuns"][0]
        self.assertEqual(child_summary["id"], child_run_id)
        self.assertEqual(child_summary["trigger"], "bot_consult")
        self.assertEqual(child_summary["botId"], coder["id"])
        self.assertEqual(child_summary["botName"], "Coder")
        self.assertEqual(child_summary["botAvatar"], "laptop")
        self.assertEqual(child_summary["model"], "openrouter:anthropic/claude-sonnet-4")
        self.assertEqual(child_summary["status"], RUN_COMPLETED)

        child_detail = (await self.client.get(f"{V1}/runs/{child_run_id}")).json()
        self.assertEqual(child_detail["trigger"], "bot_consult")
        self.assertEqual(child_detail["botId"], coder["id"])
        self.assertEqual(child_detail["parentRunId"], "run-2")

    async def test_abort_propagates_across_ask_bot_child_run(self) -> None:
        coder = await self._create_bot(
            "Coder", avatar="laptop", persona="Careful reviewer."
        )
        consult_started = asyncio.Event()
        release_consult = asyncio.Event()

        parent_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ask_bot",
                            args={"bot_name": "Coder", "prompt": "Slow review"},
                            tool_call_id="tc-slow",
                        )
                    ]
                ),
                ScriptedTurn(text="Never reached"),
            ]
        )
        slow_coder = _GatedRequestModel(
            [ScriptedTurn(text="Never reached")],
            entered=consult_started,
            release=release_consult,
        )

        async def _patched_consult(ctx, *, bot_name: str, prompt: str):
            return await run_bot_consult(
                ctx,
                bot_name=bot_name,
                prompt=prompt,
                agent_factory=_consult_agent,
                model_override=slow_coder,
            )

        with (
            self._with_model(parent_model),
            patch(
                "src.workflow.bot_consult.run_bot_consult",
                side_effect=_patched_consult,
            ),
        ):
            req_task = asyncio.create_task(
                self.client.post(
                    f"{V1}/chats/c1/messages",
                    json=_msg_body("run-abort-consult", "Ask Coder for a slow review"),
                )
            )
            await asyncio.wait_for(consult_started.wait(), timeout=5)
            stop_res = await self.client.post(f"{V1}/runs/run-abort-consult/stop")
            self.assertEqual(stop_res.status_code, 200)
            self.assertTrue(stop_res.json()["stopped"])
            release_consult.set()
            resp = await asyncio.wait_for(req_task, timeout=5)
            await self._wait_settled()

        parent_detail = (await self.client.get(f"{V1}/runs/run-abort-consult")).json()
        self.assertEqual(parent_detail["status"], RUN_ABORTED)
        self.assertEqual(parent_detail["stopReason"], STOP_USER_ABORT)
        self.assertEqual(len(parent_detail["childRuns"]), 1)
        child = parent_detail["childRuns"][0]
        self.assertEqual(child["botId"], coder["id"])
        self.assertEqual(child["trigger"], "bot_consult")
        self.assertEqual(child["status"], RUN_ABORTED)
        self.assertEqual(child["stopReason"], STOP_USER_ABORT)

        frames = _parse_sse(resp.text)
        bot_calls = [
            f["data"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-bot-call"
        ]
        self.assertEqual([ev["status"] for ev in bot_calls], ["running", "aborted"])
