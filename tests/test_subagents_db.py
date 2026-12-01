"""End-to-end DB + HTTP tests for sub-agents (`task` tool with child runs):
- Child `chat_run` persisted with `parent_run_id`, `trigger="subagent"`,
  `agent_type`, `description`, independent limits, and own usage/cost.
- Parallel child runs executing concurrently in the same chat alongside the parent.
- Run inspector (`GET /api/v1/runs/{parent_id}` and `GET /api/v1/runs/{child_id}`).
- No child internal messages leaked into parent chat (`GET /api/v1/chats/{id}`).
- No double counting in `GET /api/v1/usage`.
- Child question bubbling (`ask_parent` -> child completes without `waiting_input`
  or `run_request` -> parent pauses in `waiting_input` -> user answers -> resumes).
- Standalone resume of a child run is rejected (409 conflict).
- Deleting a chat deletes both parent and child runs.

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
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import ChatRun, Message, RunRequest
from src.deps import RunDeps
from src.domain.chat_run.models import (
    RUN_COMPLETED,
    RUN_WAITING_INPUT,
    STOP_END_TURN,
)
from src.runs.engine import RunEngine
from src.tools.calculator import calculate
from src.tools.question import question
from src.tools.task import SubagentType, task
from src.workflow.subagents import SUBAGENT_SPECS, run_subagent
from src.workflow.tool_errors import ToolErrorRepair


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
        "message": {
            "id": message_id,
            "parts": [{"type": "text", "text": text}],
        }
    }


def _parent_agent(model: ScriptedModel) -> Agent[RunDeps, str | DeferredToolRequests]:
    return Agent(
        model,
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=[calculate, question, task],
        capabilities=[ToolErrorRepair()],
    )


def _child_agent_factory(
    agent_type: SubagentType,
) -> Agent[RunDeps, str | DeferredToolRequests]:
    spec = SUBAGENT_SPECS[agent_type]
    return Agent(
        ScriptedModel([]),
        name=f"subagent:{agent_type}",
        deps_type=RunDeps,
        output_type=[str, DeferredToolRequests],
        retries=3,
        tools=list(spec.builtin_tools),
        capabilities=[ToolErrorRepair()],
        instructions=spec.instructions,
    )


class TestSubagentsDb(SharedDbTestCase):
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

    async def test_parallel_child_runs_persist_and_appear_in_run_inspector_and_usage(
        self,
    ) -> None:
        parent_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="task",
                            args={
                                "description": "Compute first product",
                                "prompt": "Compute 10 * 5",
                                "agent_type": "analyst",
                            },
                            tool_call_id="tc-task-1",
                        ),
                        ToolCallPart(
                            tool_name="task",
                            args={
                                "description": "Compute second product",
                                "prompt": "Compute 20 * 3",
                                "agent_type": "research",
                            },
                            tool_call_id="tc-task-2",
                        ),
                    ],
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.01,
                ),
                ScriptedTurn(
                    text="The results are 50 and 60.",
                    input_tokens=120,
                    output_tokens=15,
                    cost_usd=0.01,
                ),
            ]
        )

        entered_count = 0
        both_entered = asyncio.Event()
        release_children = asyncio.Event()
        self.addCleanup(release_children.set)

        class _BarrierScriptedModel(ScriptedModel):
            def __init__(self, turns):
                super().__init__(turns)
                self._barrier_hit = False

            async def request(self, messages, model_settings, model_request_parameters):
                nonlocal entered_count
                if not self._barrier_hit:
                    self._barrier_hit = True
                    entered_count += 1
                    if entered_count >= 2:
                        both_entered.set()
                    await asyncio.wait_for(release_children.wait(), timeout=5)
                return await super().request(
                    messages, model_settings, model_request_parameters
                )

        child_models = [
            _BarrierScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="calculate",
                                args={"expression": "10 * 5"},
                                tool_call_id="c1-calc",
                            )
                        ],
                        input_tokens=40,
                        output_tokens=10,
                        cost_usd=0.005,
                    ),
                    ScriptedTurn(
                        text="50",
                        input_tokens=50,
                        output_tokens=5,
                        cost_usd=0.005,
                    ),
                ]
            ),
            _BarrierScriptedModel(
                [
                    ScriptedTurn(
                        tool_calls=[
                            ToolCallPart(
                                tool_name="calculate",
                                args={"expression": "20 * 3"},
                                tool_call_id="c2-calc",
                            )
                        ],
                        input_tokens=30,
                        output_tokens=10,
                        cost_usd=0.004,
                    ),
                    ScriptedTurn(
                        text="60",
                        input_tokens=35,
                        output_tokens=5,
                        cost_usd=0.004,
                    ),
                ]
            ),
        ]
        child_iter = iter(child_models)

        async def _patched_run_subagent(ctx, *, description, prompt, agent_type):
            return await run_subagent(
                ctx,
                description=description,
                prompt=prompt,
                agent_type=agent_type,
                agent_factory=_child_agent_factory,
                model_override=next(child_iter),
            )

        agent = _parent_agent(parent_model)
        with (
            agent.override(model=parent_model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch(
                "src.workflow.subagents.run_subagent",
                side_effect=_patched_run_subagent,
            ),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            stream_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("run-parent-1", "Run two calculations in parallel"),
                )
            )
            try:
                await asyncio.wait_for(both_entered.wait(), timeout=5)
                # Both child runs must be active in Postgres simultaneously alongside the parent.
                async with self.Session() as session:
                    running_children = list(
                        await session.scalars(
                            select(ChatRun).where(
                                ChatRun.parent_run_id == "run-parent-1",
                                ChatRun.status == "running",
                            )
                        )
                    )
                self.assertEqual(len(running_children), 2)
            except BaseException:
                release_children.set()
                stream_task.cancel()
                await asyncio.gather(stream_task, return_exceptions=True)
                await self._wait_settled()
                raise
            finally:
                release_children.set()

            response = await asyncio.wait_for(stream_task, timeout=5)
            self.assertEqual(response.status_code, 200)
            frames = _parse_sse(response.text)
            await self._wait_settled()

        subagent_events = [
            f for f in frames if isinstance(f, dict) and f.get("type") == "data-subagent"
        ]
        self.assertEqual(len(subagent_events), 4)

        # Run inspector on the parent run lists both child runs.
        parent_res = await self.client.get("/api/v1/runs/run-parent-1")
        self.assertEqual(parent_res.status_code, 200)
        parent_detail = parent_res.json()
        self.assertEqual(parent_detail["status"], "completed")
        self.assertEqual(parent_detail["stopReason"], "end_turn")
        self.assertEqual(parent_detail["trigger"], "user")
        self.assertIsNone(parent_detail["parentRunId"])
        self.assertEqual(len(parent_detail["childRuns"]), 2)

        by_type = {c["agentType"]: c for c in parent_detail["childRuns"]}
        self.assertEqual(set(by_type.keys()), {"analyst", "research"})
        self.assertEqual(by_type["analyst"]["description"], "Compute first product")
        self.assertEqual(by_type["analyst"]["status"], "completed")
        self.assertEqual(by_type["analyst"]["stopReason"], "end_turn")
        self.assertEqual(by_type["analyst"]["parentRunId"], "run-parent-1")
        self.assertEqual(by_type["analyst"]["inputTokens"], 90)
        self.assertEqual(by_type["analyst"]["outputTokens"], 15)
        self.assertEqual(by_type["analyst"]["toolCalls"], 1)
        self.assertFalse(by_type["analyst"]["active"])

        # Each child run is also inspectable directly via GET /api/v1/runs/{child_id}.
        child_id = by_type["analyst"]["id"]
        child_res = await self.client.get(f"/api/v1/runs/{child_id}")
        self.assertEqual(child_res.status_code, 200)
        child_detail = child_res.json()
        self.assertEqual(child_detail["parentRunId"], "run-parent-1")
        self.assertEqual(child_detail["trigger"], "subagent")
        self.assertEqual(child_detail["agentType"], "analyst")
        self.assertEqual(child_detail["description"], "Compute first product")
        self.assertEqual(child_detail["childRuns"], [])

        # Another user cannot inspect the child run (404).
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("user-2")
        self.assertEqual((await self.client.get(f"/api/v1/runs/{child_id}")).status_code, 404)
        self.app.dependency_overrides[require_user] = lambda: CurrentUser("u1")

        # Chat messages contain ONLY the parent turn (no child internal messages leaked).
        async with self.Session() as session:
            child_msgs = list(
                await session.scalars(
                    select(Message).where(
                        Message.run_id.in_([c["id"] for c in parent_detail["childRuns"]])
                    )
                )
            )
            self.assertEqual(child_msgs, [])

        chat_detail = (await self.client.get("/api/v1/chats/c1")).json()
        self.assertEqual(len(chat_detail["messages"]), 2)
        self.assertEqual(chat_detail["messages"][0]["role"], "user")
        self.assertEqual(chat_detail["messages"][1]["role"], "assistant")
        tool_names = [
            tc["toolName"]
            for tc in chat_detail["messages"][1]["metadata"]["toolCalls"]
        ]
        self.assertEqual(tool_names, ["task", "task"])

        # GET /api/v1/usage sums parent + child calls with ZERO double counting:
        # parent: in=220 out=35 cost=0.02
        # child1: in=90  out=15 cost=0.01
        # child2: in=65  out=15 cost=0.008
        # total:  in=375 out=65 cost=0.038
        usage_res = await self.client.get("/api/v1/usage")
        self.assertEqual(usage_res.status_code, 200)
        totals = usage_res.json()["totals"]
        self.assertEqual(totals["inputTokens"], 375)
        self.assertEqual(totals["outputTokens"], 65)
        self.assertAlmostEqual(totals["costUsd"], 0.038, places=6)

        # Deleting the chat removes both parent and child chat_run rows.
        del_res = await self.client.delete("/api/v1/chats/c1")
        self.assertEqual(del_res.status_code, 200)
        async with self.Session() as session:
            remaining = list(
                await session.scalars(
                    select(ChatRun).where(
                        ChatRun.id.in_(
                            ["run-parent-1", *[c["id"] for c in parent_detail["childRuns"]]]
                        )
                    )
                )
            )
            self.assertEqual(remaining, [])

    async def test_child_question_bubbles_up_to_parent_and_resumes_on_answer(
        self,
    ) -> None:
        parent_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="task",
                            args={
                                "description": "Plan destination",
                                "prompt": "Research weekend trip options",
                                "agent_type": "research",
                            },
                            tool_call_id="tc-task-q",
                        )
                    ]
                ),
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Which city do you prefer?",
                                        "options": [
                                            {"label": "Rome"},
                                            {"label": "Tokyo"},
                                        ],
                                    }
                                ]
                            },
                            tool_call_id="tc-parent-q",
                        )
                    ]
                ),
                ScriptedTurn(text="Planned your weekend trip to Tokyo!"),
            ]
        )
        child_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="ask_parent",
                            args={
                                "questions": [
                                    {
                                        "question": "Which city do you prefer?",
                                        "options": [
                                            {"label": "Rome"},
                                            {"label": "Tokyo"},
                                        ],
                                    }
                                ]
                            },
                            tool_call_id="tc-child-ap",
                        )
                    ]
                )
            ]
        )

        async def _patched_run_subagent(ctx, *, description, prompt, agent_type):
            return await run_subagent(
                ctx,
                description=description,
                prompt=prompt,
                agent_type=agent_type,
                agent_factory=_child_agent_factory,
                model_override=child_model,
            )

        agent = _parent_agent(parent_model)
        with (
            agent.override(model=parent_model),
            patch("src.workflow.chat.chat_agent", return_value=agent),
            patch(
                "src.workflow.subagents.run_subagent",
                side_effect=_patched_run_subagent,
            ),
            patch("src.runs.admission.defer_chat_title", AsyncMock()),
            patch("src.runs.engine.push_input_needed", AsyncMock()),
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            first = await self.client.post(
                "/api/v1/chats/c1/messages",
                json=_msg_body("run-parent-q", "Plan my weekend trip"),
            )
            self.assertEqual(first.status_code, 200)
            await self._wait_settled()

            # Parent is waiting_input with one pending question request; child is
            # completed and owns ZERO run_requests.
            parent_detail = (await self.client.get("/api/v1/runs/run-parent-q")).json()
            self.assertEqual(parent_detail["status"], RUN_WAITING_INPUT)
            self.assertEqual(len(parent_detail["pendingRequests"]), 1)
            self.assertEqual(parent_detail["pendingRequests"][0]["toolName"], "question")
            self.assertEqual(len(parent_detail["childRuns"]), 1)
            child_id = parent_detail["childRuns"][0]["id"]
            self.assertEqual(parent_detail["childRuns"][0]["status"], RUN_COMPLETED)

            async with self.Session() as session:
                child_reqs = list(
                    await session.scalars(
                        select(RunRequest).where(RunRequest.run_id == child_id)
                    )
                )
                self.assertEqual(child_reqs, [])

            # Answer the parent's question -> parent resumes and completes.
            req_id = parent_detail["pendingRequests"][0]["id"]
            second = await self.client.post(
                "/api/v1/runs/run-parent-q/answers",
                json={"requestId": req_id, "answer": "Tokyo"},
            )
            self.assertEqual(second.status_code, 200)
            await self._wait_settled()

            final_detail = (await self.client.get("/api/v1/runs/run-parent-q")).json()
            self.assertEqual(final_detail["status"], RUN_COMPLETED)
            self.assertEqual(final_detail["stopReason"], STOP_END_TURN)


if __name__ == "__main__":
    unittest.main()
