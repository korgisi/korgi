"""End-to-end tests for steering, queueing, cancellation, restart survival and
answering pending questions against Alembic-migrated Postgres + real FastAPI
app, RunEngine and workflow step loop.

Skipped when Postgres (PGHOST) is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import Chat, ChatRun, Message, RunRequest
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    RUN_WAITING_INPUT,
    RunRecord,
    RunStart,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.message.repository import MessageRepository
from src.domain.run_request.models import (
    REQUEST_KIND_PERMISSION,
    REQUEST_KIND_QUESTION,
    REQUEST_STATUS_ANSWERED,
    RunRequestRecord,
)
from src.domain.run_request.repository import RunRequestRepository
from src.runs.engine import RunEngine
from src.workflow.run_record import (
    build_queued_message,
    build_step_records,
    build_user_message,
)
from test_step_loop import _ScriptedModel, _ScriptedTurn


def _parse_sse(text: str) -> list[dict | str]:
    frames: list[dict | str] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


def _prompt_texts(messages: list[ModelMessage]) -> list[str]:
    texts: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    texts.append(part.content)
    return texts


def _tool_return_contents(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    returns: list[tuple[str, object]] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    returns.append((part.tool_call_id, part.content))
    return returns


def _msg_body(message_id: str, text: str, *, mode: str | None = None) -> dict:
    payload: dict = {
        "message": {
            "id": message_id,
            "parts": [{"type": "text", "text": text}],
        }
    }
    if mode is not None:
        payload["mode"] = mode
    return payload


class TestSteeringAndQueueDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_engine = RunEngine()
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url=self.url,
            **S3_SETTINGS,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
        )
        self.app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=self.run_engine,
        )
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.run_engine.shutdown)
        self.addAsyncCleanup(self.client.aclose)

    async def _wait_for_no_active_run(self, chat_id: str = "c1") -> None:
        for _ in range(200):
            active = self.run_engine.active_for_chat(chat_id)
            if active is None:
                return
            await active.finished.wait()
            await asyncio.sleep(0.01)
        self.fail(f"Active run in chat {chat_id} did not finish")

    async def test_steer_mid_run_changes_next_step_and_persists_in_order(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        seen_prompts: list[list[str]] = []

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="slow_lookup",
                            args={"topic": "sales"},
                            tool_call_id="tc-1",
                        )
                    ]
                ),
                _ScriptedTurn(text="Focusing on Q4 as requested."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def slow_lookup(ctx: RunContext[RunDeps], topic: str) -> str:
            tool_entered.set()
            await release_tool.wait()
            return f"data:{topic}"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            first_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m1", "Build annual report"),
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            # Send steering message while Run 1 is mid-tool-call.
            steer_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m2", "Actually focus on Q4 only", mode="steer"),
                )
            )

            # Wait until `m2` is persisted in the chat's queue.
            for _ in range(100):
                q_res = await self.client.get("/api/v1/chats/c1/queue")
                if q_res.status_code == 200 and q_res.json():
                    break
                await asyncio.sleep(0.01)

            self.assertEqual(q_res.status_code, 200)
            self.assertEqual(
                [(item["id"], item["mode"]) for item in q_res.json()],
                [("m2", "steer")],
            )
            chat_during = (await self.client.get("/api/v1/chats/c1")).json()
            self.assertEqual(
                [item["id"] for item in chat_during["queuedMessages"]], ["m2"]
            )

            release_tool.set()
            first_res, steer_res = await asyncio.gather(first_task, steer_task)

        self.assertEqual(first_res.status_code, 200)
        self.assertEqual(steer_res.status_code, 200)
        self.assertEqual(steer_res.headers["x-stream-id"], "m1")
        self.assertEqual(steer_res.headers["x-active-run-id"], "m1")
        self.assertEqual(steer_res.headers["x-queued-message-id"], "m2")
        self.assertEqual(steer_res.headers["x-queue-mode"], "steer")

        # Model step 1 only saw m1; step 2 saw m1 + steered m2.
        self.assertEqual(seen_prompts[0], ["Build annual report"])
        self.assertEqual(
            seen_prompts[1], ["Build annual report", "Actually focus on Q4 only"]
        )

        # Stream emitted queued + injected lifecycle events.
        frames = _parse_sse(steer_res.text)
        queue_statuses = [
            f["data"]["status"]
            for f in frames
            if isinstance(f, dict) and f.get("type") == "data-queued-message"
        ]
        self.assertIn("queued", queue_statuses)
        self.assertIn("injected", queue_statuses)

        # Queue is now empty and chat transcript shows m2 between step 1 and step 2.
        self.assertEqual((await self.client.get("/api/v1/chats/c1/queue")).json(), [])
        chat_after = (await self.client.get("/api/v1/chats/c1")).json()
        self.assertEqual(chat_after["queuedMessages"], [])
        self.assertEqual(
            [(m["id"], m["role"]) for m in chat_after["messages"]],
            [
                ("m1", "user"),
                (unittest.mock.ANY, "assistant"),
                ("m2", "user"),
                (unittest.mock.ANY, "assistant"),
            ],
        )
        self.assertEqual(
            chat_after["messages"][2]["parts"],
            [{"type": "text", "text": "Actually focus on Q4 only"}],
        )
        self.assertEqual(
            chat_after["messages"][3]["parts"],
            [{"type": "text", "text": "Focusing on Q4 as requested."}],
        )

        # Future turns see the steered message in history.
        history_rows = await MessageRepository.list_history_rows("c1")
        self.assertIn("m2", [row.id for row in history_rows])

    async def test_multiple_steer_messages_inject_in_fifo_order_once_each(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        seen_prompts: list[list[str]] = []

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="pause_tool", args={"step": 1}, tool_call_id="tc-1"
                        )
                    ]
                ),
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="pause_tool", args={"step": 2}, tool_call_id="tc-2"
                        )
                    ]
                ),
                _ScriptedTurn(text="All done."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def pause_tool(ctx: RunContext[RunDeps], step: int) -> str:
            if step == 1:
                tool_entered.set()
                await release_tool.wait()
            return f"ok:{step}"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            run_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m1", "Start"),
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            s1_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("s1", "First steer"),
                )
            )
            # Ensure s1 is persisted before s2 so timestamps strictly order them.
            for _ in range(100):
                if await MessageRepository.get_by_id("s1") is not None:
                    break
                await asyncio.sleep(0.01)

            s2_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("s2", "Second steer"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("s2") is not None:
                    break
                await asyncio.sleep(0.01)

            release_tool.set()
            await asyncio.gather(run_task, s1_task, s2_task)

        self.assertEqual(seen_prompts[0], ["Start"])
        self.assertEqual(seen_prompts[1], ["Start", "First steer", "Second steer"])
        # Injected once each, never duplicated on step 3.
        self.assertEqual(seen_prompts[2], ["Start", "First steer", "Second steer"])

    async def test_queue_mode_starts_next_runs_in_order_once_each(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        seen_prompts: list[list[str]] = []

        model = _ScriptedModel(
            [
                # Run 1 (m1)
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="hold", args={}, tool_call_id="tc-1"
                        )
                    ]
                ),
                _ScriptedTurn(text="Reply 1."),
                # Run 2 (q1)
                _ScriptedTurn(text="Reply 2."),
                # Run 3 (q2)
                _ScriptedTurn(text="Reply 3."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def hold(ctx: RunContext[RunDeps]) -> str:
            tool_entered.set()
            await release_tool.wait()
            return "released"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m1", "Turn 1"),
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            q1_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("q1", "Turn 2", mode="queue"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("q1") is not None:
                    break
                await asyncio.sleep(0.01)

            q2_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("q2", "Turn 3", mode="queue"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("q2") is not None:
                    break
                await asyncio.sleep(0.01)

            queued = (await self.client.get("/api/v1/chats/c1/queue")).json()
            self.assertEqual(
                [(item["id"], item["mode"]) for item in queued],
                [("q1", "queue"), ("q2", "queue")],
            )

            release_tool.set()
            _r1_res, q1_res, q2_res = await asyncio.gather(r1_task, q1_task, q2_task)
            await self._wait_for_no_active_run("c1")

        self.assertEqual(q1_res.headers["x-active-run-id"], "m1")
        self.assertEqual(q1_res.headers["x-queued-message-id"], "q1")
        self.assertEqual(q1_res.headers["x-queue-mode"], "queue")
        self.assertEqual(q2_res.headers["x-queued-message-id"], "q2")

        # Run 1 did NOT see q1 or q2; Run 2 saw Turn 1 + Turn 2; Run 3 saw all three.
        self.assertEqual(seen_prompts[0], ["Turn 1"])
        self.assertEqual(seen_prompts[1], ["Turn 1"])
        self.assertEqual(seen_prompts[2], ["Turn 1", "Turn 2"])
        self.assertEqual(seen_prompts[3], ["Turn 1", "Turn 2", "Turn 3"])

        # Three separate completed chat_runs in DB, one per turn.
        async with self.Session() as session:
            runs = list(
                await session.scalars(
                    select(ChatRun)
                    .where(ChatRun.chat_id == "c1")
                    .order_by(ChatRun.started_at, ChatRun.id)
                )
            )
        self.assertEqual(
            [(r.id, r.status) for r in runs],
            [("m1", RUN_COMPLETED), ("q1", RUN_COMPLETED), ("q2", RUN_COMPLETED)],
        )
        self.assertEqual((await self.client.get("/api/v1/chats/c1/queue")).json(), [])

    async def test_mixed_steer_and_queue_modes(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        seen_prompts: list[list[str]] = []

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="hold", args={}, tool_call_id="tc-1")
                    ]
                ),
                _ScriptedTurn(text="Steered reply 1."),
                _ScriptedTurn(text="Queued reply 2."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def hold(ctx: RunContext[RunDeps]) -> str:
            tool_entered.set()
            await release_tool.wait()
            return "ok"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1 = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages", json=_msg_body("m1", "Initial")
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            # Queue first, then steer.
            q_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("q1", "Afterward", mode="queue"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("q1") is not None:
                    break
                await asyncio.sleep(0.01)

            s_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("s1", "Steer now", mode="steer"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("s1") is not None:
                    break
                await asyncio.sleep(0.01)

            release_tool.set()
            await asyncio.gather(r1, q_task, s_task)
            await self._wait_for_no_active_run("c1")

        # Steer injected into Run 1; Queue waited and ran as Run 2.
        self.assertEqual(seen_prompts[0], ["Initial"])
        self.assertEqual(seen_prompts[1], ["Initial", "Steer now"])
        self.assertEqual(seen_prompts[2], ["Initial", "Steer now", "Afterward"])

    async def test_queued_messages_visible_and_cancellable_before_running(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        seen_prompts: list[list[str]] = []

        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="hold", args={}, tool_call_id="tc-1")
                    ]
                ),
                _ScriptedTurn(text="Run 1 done."),
                _ScriptedTurn(text="Run 2 done."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def hold(ctx: RunContext[RunDeps]) -> str:
            tool_entered.set()
            await release_tool.wait()
            return "ok"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1 = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages", json=_msg_body("m1", "Start")
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            s_cancel = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("s-cancel", "Never mind", mode="steer"),
                )
            )
            q_cancel = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("q-cancel", "Skip this", mode="queue"),
                )
            )
            q_keep = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("q-keep", "Keep this", mode="queue"),
                )
            )
            for mid in ("s-cancel", "q-cancel", "q-keep"):
                for _ in range(100):
                    if await MessageRepository.get_by_id(mid) is not None:
                        break
                    await asyncio.sleep(0.01)

            # Cancel the steer and first queue message before they run.
            del_s = await self.client.delete("/api/v1/chats/c1/queue/s-cancel")
            del_q = await self.client.delete("/api/v1/chats/c1/queue/q-cancel")
            del_missing = await self.client.delete("/api/v1/chats/c1/queue/nope")
            self.assertEqual(del_s.status_code, 200)
            self.assertEqual(del_q.status_code, 200)
            self.assertEqual(del_missing.status_code, 404)

            remaining = (await self.client.get("/api/v1/chats/c1/queue")).json()
            self.assertEqual([item["id"] for item in remaining], ["q-keep"])

            release_tool.set()
            r1_res, *_ = await asyncio.gather(r1, s_cancel, q_cancel, q_keep)
            await self._wait_for_no_active_run("c1")

        # Cancelled messages never reached the model; kept message ran as Run 2.
        self.assertEqual(seen_prompts, [["Start"], ["Start"], ["Start", "Keep this"]])

        # Stream included cancellation events.
        frames = _parse_sse(r1_res.text)
        cancelled_ids = {
            f["data"]["messageId"]
            for f in frames
            if isinstance(f, dict)
            and f.get("type") == "data-queued-message"
            and f["data"].get("status") == "cancelled"
        }
        self.assertEqual(cancelled_ids, {"s-cancel", "q-cancel"})

        # Cancelling a message that already ran returns 409 conflict.
        already = await self.client.delete("/api/v1/chats/c1/queue/q-keep")
        self.assertEqual(already.status_code, 409)
        self.assertEqual(already.json()["error"]["code"], "conflict")

    async def test_queued_messages_survive_server_restart(self) -> None:
        # Simulate Run 1 with step 1 stored plus queued steer + queue messages,
        # followed by a server restart before step 2 ran.
        await ChatRunRepository.start(
            RunStart(
                id="m1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="m1",
                    prompt="Start work",
                    parts=[{"type": "text", "text": "Start work"}],
                ),
            )
        )
        await ChatRunRepository.save_steps(
            "m1",
            chat_id="c1",
            user_id="u1",
            messages=build_step_records(
                assistant_message_id="asst-1",
                messages=[
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="calc", args={"x": 1}, tool_call_id="tc-1"
                            )
                        ]
                    ),
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                tool_name="calc", content="2", tool_call_id="tc-1"
                            )
                        ]
                    ),
                ],
            ),
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="s1",
                chat_id="c1",
                user_id="u1",
                run_id="m1",
                mode="steer",
                prompt="Steer after restart",
                parts=[{"type": "text", "text": "Steer after restart"}],
            )
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="q1",
                chat_id="c1",
                user_id="u1",
                run_id="m1",
                mode="queue",
                prompt="Follow up after restart",
                parts=[{"type": "text", "text": "Follow up after restart"}],
            )
        )

        # Restart: new RunEngine recovers interrupted run and restores queued chats.
        self.assertEqual(await self.run_engine.recover(), ["m1"])
        queued = (await self.client.get("/api/v1/chats/c1/queue")).json()
        self.assertEqual(
            [(item["id"], item["mode"]) for item in queued],
            [("s1", "steer"), ("q1", "queue")],
        )

        seen_prompts: list[list[str]] = []
        model = _ScriptedModel(
            [
                _ScriptedTurn(text="Resumed with steer."),
                _ScriptedTurn(text="Follow-up done."),
            ],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            resume_res = await self.client.post("/api/v1/runs/m1/resume")
            self.assertEqual(resume_res.status_code, 200)
            await self._wait_for_no_active_run("c1")

        # Resumed Run 1 received the persisted steer message; then q1 ran as Run 2.
        self.assertEqual(seen_prompts[0], ["Start work", "Steer after restart"])
        self.assertEqual(
            seen_prompts[1],
            ["Start work", "Steer after restart", "Follow up after restart"],
        )
        self.assertEqual((await self.client.get("/api/v1/chats/c1/queue")).json(), [])

    async def test_message_answers_pending_question_and_resumes_waiting_run(
        self,
    ) -> None:
        # Set up a run paused in `waiting_input` with an open `question` request.
        await ChatRunRepository.start(
            RunStart(
                id="run-q1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-q1",
                    prompt="Set up a database",
                    parts=[{"type": "text", "text": "Set up a database"}],
                ),
            )
        )
        question_call = ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="question",
                    args={"question": "Which database should I use?"},
                    tool_call_id="tc-q1",
                )
            ]
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-q1",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-q1",
                    messages=[question_call],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-q1",
                    run_id="run-q1",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-q1",
                    tool_name="question",
                    payload={"question": "Which database should I use?"},
                )
            ]
        )

        seen_prompts: list[list[str]] = []
        seen_returns: list[list[tuple[str, object]]] = []
        model = _ScriptedModel(
            [_ScriptedTurn(text="Configured PostgreSQL.")],
            on_request=lambda msgs: (
                seen_prompts.append(_prompt_texts(msgs)),
                seen_returns.append(_tool_return_contents(msgs)),
            ),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            res = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("m-ans", "Use PostgreSQL"),
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["x-stream-id"], "run-q1")
        self.assertEqual(res.headers["x-active-run-id"], "run-q1")

        # Pending question is marked answered.
        async with self.Session() as session:
            req = await session.get(RunRequest, "req-q1")
            run = await session.get(ChatRun, "run-q1")
        assert req is not None and run is not None
        self.assertEqual(req.status, REQUEST_STATUS_ANSWERED)
        self.assertEqual(
            req.answer,
            {"messageId": "m-ans", "text": "Use PostgreSQL", "via": "message"},
        )
        self.assertEqual(run.status, RUN_COMPLETED)

        # Model received the question tool return AND the user reply.
        self.assertEqual(seen_prompts, [["Set up a database", "Use PostgreSQL"]])
        self.assertEqual(
            seen_returns,
            [[("tc-q1", "The user replied instead: Use PostgreSQL")]],
        )

        # Stream included tool-output-available closing the question card.
        frames = _parse_sse(res.text)
        tool_outputs = [
            f
            for f in frames
            if isinstance(f, dict) and f.get("type") == "tool-output-available"
        ]
        self.assertEqual(len(tool_outputs), 1)
        self.assertEqual(tool_outputs[0]["toolCallId"], "tc-q1")

    async def test_queued_message_answers_question_when_run_enters_waiting_input(
        self,
    ) -> None:
        # Simulate Run 1 that pauses into `waiting_input` with a pending question
        # right after a message was queued onto it mid-run.
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def first_turn(deps):
            entered.set()
            await gate.wait()
            from src.workflow.step_decision import PendingToolRequest

            q_resp = ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="question",
                        args={"question": "Confirm?"},
                        tool_call_id="tc-q2",
                    )
                ]
            )
            deps.existing_steps.append(q_resp)
            if deps.persist_steps is not None:
                await deps.persist_steps(
                    [ModelRequest(parts=[UserPromptPart(content=deps.prompt)]), q_resp]
                )
            deps.run_status = RUN_WAITING_INPUT
            deps.pending_requests[:] = [
                PendingToolRequest(
                    kind="question",
                    tool_call_id="tc-q2",
                    tool_name="question",
                    payload={"question": "Confirm?"},
                )
            ]

        seen_prompts: list[list[str]] = []
        model = _ScriptedModel(
            [_ScriptedTurn(text="Confirmed and finished.")],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        calls = 0

        async def turn_dispatch(deps):
            nonlocal calls
            calls += 1
            if calls == 1:
                await first_turn(deps)
            else:
                from src.workflow.chat import run_chat_turn as real_turn

                await real_turn(deps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.workflow.runner.run_chat_turn", side_effect=turn_dispatch),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1 = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m1", "Deploy app"),
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=5)

            q_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("m-yes", "Yes, go ahead", mode="queue"),
                )
            )
            for _ in range(100):
                if await MessageRepository.get_by_id("m-yes") is not None:
                    break
                await asyncio.sleep(0.01)

            gate.set()
            await asyncio.gather(r1, q_task)
            await self._wait_for_no_active_run("c1")

        async with self.Session() as session:
            run = await session.get(ChatRun, "m1")
            reqs = list(
                await session.scalars(
                    select(RunRequest).where(RunRequest.run_id == "m1")
                )
            )
        assert run is not None
        self.assertEqual(run.status, RUN_COMPLETED)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0].status, REQUEST_STATUS_ANSWERED)
        self.assertEqual(seen_prompts, [["Deploy app", "Yes, go ahead"]])

    async def test_branch_excludes_pending_queued_messages(self) -> None:
        await ChatRunRepository.start(
            RunStart(
                id="m1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="m1",
                    prompt="Hello",
                    parts=[{"type": "text", "text": "Hello"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="m1",
                chat_id="c1",
                user_id="u1",
                status=RUN_COMPLETED,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-1",
                    messages=[ModelResponse(parts=[])],
                ),
            )
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="q-pending",
                chat_id="c1",
                user_id="u1",
                run_id="m1",
                mode="queue",
                prompt="Still queued",
                parts=[{"type": "text", "text": "Still queued"}],
            )
        )

        branch_res = await self.client.post(
            "/api/v1/chats/c1/branch", json={"messageId": "asst-1"}
        )
        self.assertEqual(branch_res.status_code, 201)
        branch_id = branch_res.json()["id"]
        branch_detail = (await self.client.get(f"/api/v1/chats/{branch_id}")).json()
        self.assertEqual(branch_detail["queuedMessages"], [])
        self.assertNotIn(
            "Still queued",
            [
                part.get("text")
                for msg in branch_detail["messages"]
                for part in msg["parts"]
            ],
        )

    async def test_recover_launches_orphaned_queued_message_left_starting(
        self,
    ) -> None:
        # Run 1 already finished, and a queued follow-up was marked `starting`
        # right before a crash.
        await ChatRunRepository.start(
            RunStart(
                id="m1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="m1",
                    prompt="First turn",
                    parts=[{"type": "text", "text": "First turn"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="m1",
                chat_id="c1",
                user_id="u1",
                status=RUN_COMPLETED,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-1",
                    messages=[ModelResponse(parts=[])],
                ),
            )
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="q-crash",
                chat_id="c1",
                user_id="u1",
                run_id="m1",
                mode="queue",
                prompt="Run after crash",
                parts=[{"type": "text", "text": "Run after crash"}],
            )
        )
        claimed = await MessageRepository.claim_next_queued("c1")
        assert claimed is not None and claimed.id == "q-crash"

        seen_prompts: list[list[str]] = []
        model = _ScriptedModel(
            [_ScriptedTurn(text="Recovered queued reply.")],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            await self.run_engine.recover()
            await self._wait_for_no_active_run("c1")

        self.assertEqual(seen_prompts, [["First turn", "Run after crash"]])
        async with self.Session() as session:
            recovered_run = await session.get(ChatRun, "q-crash")
        assert recovered_run is not None
        self.assertEqual(recovered_run.status, RUN_COMPLETED)

    async def test_queue_endpoints_enforce_chat_ownership(self) -> None:
        self.assertEqual(
            (await self.client.get("/api/v1/chats/missing/queue")).status_code, 404
        )
        self.assertEqual(
            (await self.client.delete("/api/v1/chats/missing/queue/m1")).status_code,
            404,
        )

    async def test_foreign_user_gets_404_instead_of_streaming_active_run(self) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="hold", args={}, tool_call_id="tc-1")
                    ]
                ),
                _ScriptedTurn(text="Secret reply."),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def hold(ctx: RunContext[RunDeps]) -> str:
            tool_entered.set()
            await release_tool.wait()
            return "ok"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1 = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages", json=_msg_body("m1", "Owner turn")
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            self.app.dependency_overrides[require_user] = lambda: CurrentUser("u-other")
            try:
                foreign = await asyncio.wait_for(
                    self.client.post(
                        "/api/v1/chats/c1/messages",
                        json=_msg_body("m-other", "Intruder"),
                    ),
                    timeout=5,
                )
            finally:
                self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")
                release_tool.set()
            await r1

        self.assertEqual(foreign.status_code, 404)
        self.assertEqual(foreign.json()["error"]["code"], "not_found")

    async def test_starting_message_remains_visible_and_non_cancellable(self) -> None:
        await ChatRunRepository.start(
            RunStart(
                id="m1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="m1",
                    prompt="Hi",
                    parts=[{"type": "text", "text": "Hi"}],
                ),
            )
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="q-start",
                chat_id="c1",
                user_id="u1",
                run_id="m1",
                mode="queue",
                prompt="Launching now",
                parts=[{"type": "text", "text": "Launching now"}],
            )
        )
        claimed = await MessageRepository.claim_next_queued("c1")
        assert claimed is not None and claimed.id == "q-start"

        queue_res = await self.client.get("/api/v1/chats/c1/queue")
        chat_res = await self.client.get("/api/v1/chats/c1")
        cancel_res = await self.client.delete("/api/v1/chats/c1/queue/q-start")

        self.assertEqual([item["id"] for item in queue_res.json()], ["q-start"])
        self.assertEqual(
            [item["id"] for item in chat_res.json()["queuedMessages"]], ["q-start"]
        )
        self.assertEqual(cancel_res.status_code, 409)

    async def test_recover_drains_queued_reply_for_waiting_question(self) -> None:
        await ChatRunRepository.start(
            RunStart(
                id="run-wq",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-wq",
                    prompt="Pick region",
                    parts=[{"type": "text", "text": "Pick region"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-wq",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-wq",
                    messages=[
                        ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="question",
                                    args={"question": "Region?"},
                                    tool_call_id="tc-wq",
                                )
                            ]
                        )
                    ],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-wq",
                    run_id="run-wq",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-wq",
                    tool_name="question",
                    payload={"question": "Region?"},
                )
            ]
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="q-ans",
                chat_id="c1",
                user_id="u1",
                run_id="run-wq",
                mode="queue",
                prompt="eu-central",
                parts=[{"type": "text", "text": "eu-central"}],
            )
        )

        seen_prompts: list[list[str]] = []
        model = _ScriptedModel(
            [_ScriptedTurn(text="Deployed to eu-central.")],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            await self.run_engine.recover()
            await self._wait_for_no_active_run("c1")

        self.assertEqual(seen_prompts, [["Pick region", "eu-central"]])
        async with self.Session() as session:
            run = await session.get(ChatRun, "run-wq")
            req = await session.get(RunRequest, "req-wq")
        assert run is not None and req is not None
        self.assertEqual(run.status, RUN_COMPLETED)
        self.assertEqual(req.status, REQUEST_STATUS_ANSWERED)

    async def test_answering_question_with_remaining_permission_does_not_report_queued(
        self,
    ) -> None:
        await ChatRunRepository.start(
            RunStart(
                id="run-both",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-both",
                    prompt="Do both",
                    parts=[{"type": "text", "text": "Do both"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-both",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-both",
                    messages=[
                        ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="question",
                                    args={"question": "Name?"},
                                    tool_call_id="tc-q",
                                ),
                                ToolCallPart(
                                    tool_name="mcp__srv__write",
                                    args={},
                                    tool_call_id="tc-p",
                                ),
                            ]
                        )
                    ],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-q",
                    run_id="run-both",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-q",
                    tool_name="question",
                    payload={"question": "Name?"},
                ),
                RunRequestRecord(
                    id="req-p",
                    run_id="run-both",
                    kind=REQUEST_KIND_PERMISSION,
                    tool_call_id="tc-p",
                    tool_name="mcp__srv__write",
                    payload={"toolName": "mcp__srv__write"},
                ),
            ]
        )

        res = await self.client.post(
            "/api/v1/chats/c1/messages", json=_msg_body("m-reply", "Alpha")
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["x-active-run-id"], "run-both")
        self.assertNotIn("x-queued-message-id", res.headers)
        self.assertEqual((await self.client.get("/api/v1/chats/c1/queue")).json(), [])

    async def test_waiting_question_rejects_message_id_from_another_chat(self) -> None:
        # Create a second chat with a queued message `shared-id`.
        async with self.Session.begin() as session:
            session.add(Chat(id="c2", user_id="u1", title="Other"))
        await ChatRunRepository.start(
            RunStart(
                id="run-c2",
                chat_id="c2",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-c2",
                    prompt="C2",
                    parts=[{"type": "text", "text": "C2"}],
                ),
            )
        )
        await MessageRepository.enqueue(
            build_queued_message(
                message_id="shared-id",
                chat_id="c2",
                user_id="u1",
                run_id="run-c2",
                mode="queue",
                prompt="Belongs to c2",
                parts=[{"type": "text", "text": "Belongs to c2"}],
            )
        )
        await ChatRunRepository.start(
            RunStart(
                id="run-c1",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-c1",
                    prompt="C1",
                    parts=[{"type": "text", "text": "C1"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-c1",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-c1",
                    messages=[ModelResponse(parts=[])],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-c1",
                    run_id="run-c1",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-c1",
                    tool_name="question",
                    payload={"question": "Q?"},
                )
            ]
        )

        res = await self.client.post(
            "/api/v1/chats/c1/messages",
            json=_msg_body("shared-id", "Attempt overwrite"),
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(_parse_sse(res.text), ["[DONE]"])

        async with self.Session() as session:
            other_msg = await session.get(Message, "shared-id")
            req = await session.get(RunRequest, "req-c1")
        assert other_msg is not None and req is not None
        self.assertEqual(other_msg.chat_id, "c2")
        self.assertEqual(other_msg.run_id, "run-c2")
        self.assertEqual(req.status, "pending")

    async def test_attachment_processing_failure_on_queued_message_returns_502(
        self,
    ) -> None:
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        model = _ScriptedModel(
            [
                _ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(tool_name="hold", args={}, tool_call_id="tc-1")
                    ]
                ),
                _ScriptedTurn(text="Done."),
            ]
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        @agent.tool
        async def hold(ctx: RunContext[RunDeps]) -> str:
            tool_entered.set()
            await release_tool.wait()
            return "ok"

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
        ):
            r1 = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages", json=_msg_body("m1", "Start")
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=5)

            with (
                patch(
                    "src.runs.admission.process_attachments",
                    AsyncMock(side_effect=RuntimeError("s3 down")),
                ),
                self.assertLogs("src.runs.admission", level="ERROR"),
            ):
                bad = await self.client.post(
                    "/api/v1/chats/c1/messages", json=_msg_body("m-bad", "With file")
                )

            release_tool.set()
            await r1

        self.assertEqual(bad.status_code, 502)
        self.assertEqual(bad.json()["error"]["code"], "upstream_error")

    async def test_crash_right_after_answer_commit_is_recoverable_on_restart(
        self,
    ) -> None:
        # Set up a `waiting_input` run with one pending question.
        await ChatRunRepository.start(
            RunStart(
                id="run-crash-q",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-crash-q",
                    prompt="Choose option",
                    parts=[{"type": "text", "text": "Choose option"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-crash-q",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-crash-q",
                    messages=[
                        ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="question",
                                    args={"question": "A or B?"},
                                    tool_call_id="tc-crash-q",
                                )
                            ]
                        )
                    ],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-crash-q",
                    run_id="run-crash-q",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-crash-q",
                    tool_name="question",
                    payload={"question": "A or B?"},
                )
            ]
        )

        # Commit the answer transaction (atomically transitions `waiting_input`
        # -> `running`), then simulate a server crash before execution starts.
        from src.workflow.run_record import build_question_answer_tool_message

        answered, has_remaining, resumed = (
            await ChatRunRepository.answer_waiting_questions(
                "run-crash-q",
                chat_id="c1",
                user_id="u1",
                prompt="Option B",
                build_tool_return=lambda reqs: build_question_answer_tool_message(
                    message_id="question-answer:m-crash-ans",
                    requests=reqs,
                    prompt="Option B",
                ),
                user_message=build_user_message(
                    message_id="m-crash-ans",
                    prompt="Option B",
                    parts=[{"type": "text", "text": "Option B"}],
                ),
            )
        )
        self.assertEqual(len(answered), 1)
        self.assertFalse(has_remaining)
        self.assertTrue(resumed)

        # Server restarts: `recover()` marks the `running` run `interrupted`,
        # and `POST /runs/{id}/resume` finishes it with the committed answer.
        self.assertEqual(await self.run_engine.recover(), ["run-crash-q"])

        seen_prompts: list[list[str]] = []
        model = _ScriptedModel(
            [_ScriptedTurn(text="Finished with Option B.")],
            on_request=lambda msgs: seen_prompts.append(_prompt_texts(msgs)),
        )
        agent: Agent[RunDeps, str] = Agent(model, deps_type=RunDeps)

        with (
            agent.override(model=model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
        ):
            res = await self.client.post("/api/v1/runs/run-crash-q/resume")
            self.assertEqual(res.status_code, 200)
            await self._wait_for_no_active_run("c1")

        self.assertEqual(seen_prompts, [["Choose option", "Option B"]])
        async with self.Session() as session:
            run = await session.get(ChatRun, "run-crash-q")
        assert run is not None
        self.assertEqual(run.status, RUN_COMPLETED)

    async def test_chat_lookup_failure_leaves_waiting_question_and_run_unchanged(
        self,
    ) -> None:
        await ChatRunRepository.start(
            RunStart(
                id="run-lookup-fail",
                chat_id="c1",
                user_id="u1",
                model="fake-model",
                user_message=build_user_message(
                    message_id="run-lookup-fail",
                    prompt="Pick",
                    parts=[{"type": "text", "text": "Pick"}],
                ),
            )
        )
        await ChatRunRepository.save(
            RunRecord(
                id="run-lookup-fail",
                chat_id="c1",
                user_id="u1",
                status=RUN_WAITING_INPUT,
                model="fake-model",
                assistant_messages=build_step_records(
                    assistant_message_id="asst-lookup-fail",
                    messages=[
                        ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="question",
                                    args={"question": "Which?"},
                                    tool_call_id="tc-lf",
                                )
                            ]
                        )
                    ],
                ),
            )
        )
        await RunRequestRepository.create_many(
            [
                RunRequestRecord(
                    id="req-lf",
                    run_id="run-lookup-fail",
                    kind=REQUEST_KIND_QUESTION,
                    tool_call_id="tc-lf",
                    tool_name="question",
                    payload={"question": "Which?"},
                )
            ]
        )

        with (
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(side_effect=RuntimeError("db hiccup")),
            ),
            self.assertLogs("src.api.handlers", level="ERROR"),
            self.assertRaises(RuntimeError),
        ):
            await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("m-lf", "Option A"),
            )

        async with self.Session() as session:
            run = await session.get(ChatRun, "run-lookup-fail")
            req = await session.get(RunRequest, "req-lf")
        assert run is not None and req is not None
        self.assertEqual(run.status, RUN_WAITING_INPUT)
        self.assertEqual(req.status, "pending")

    def test_step_records_never_collide_with_client_steering_id(self) -> None:
        records = build_step_records(
            assistant_message_id="asst-1",
            messages=[
                ModelResponse(parts=[]),
                ModelRequest(parts=[UserPromptPart(content="steer")]),
                ModelResponse(parts=[]),
            ],
            step_identities={1: ("asst-1:2", "user")},
        )
        ids = [r.id for r in records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(records[1].id, "asst-1:2")
        self.assertEqual(records[1].role, "user")


if __name__ == "__main__":
    unittest.main()
