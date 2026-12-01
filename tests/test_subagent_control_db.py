"""End-to-end DB + HTTP tests for sub-agent control operations:
- Standalone resume of an interrupted child run is rejected (409 conflict).
- Stopping a parent run aborts its active child run, emits terminal
  `data-subagent` status, and updates run-inspector `active` flags.

Skipped when Postgres (PGHOST) is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ToolCallPart
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.deps import RunDeps
from src.domain.chat_run.models import RUN_INTERRUPTED, TRIGGER_SUBAGENT, RunStart
from src.domain.chat_run.repository import ChatRunRepository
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


class TestSubagentControlDb(SharedDbTestCase):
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

    async def test_interrupted_child_run_cannot_be_resumed_standalone(self) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        await ChatRunRepository.start(
            RunStart(id="parent-1", chat_id="c1", user_id="u1", started_at=now)
        )
        await ChatRunRepository.start(
            RunStart(
                id="child-1",
                chat_id="c1",
                user_id="u1",
                parent_run_id="parent-1",
                agent_type="research",
                description="Interrupted child",
                trigger=TRIGGER_SUBAGENT,
                started_at=now,
            )
        )
        await ChatRunRepository.mark_interrupted("child-1", "server restarted")

        res = await self.client.post("/api/v1/runs/child-1/resume")
        self.assertEqual(res.status_code, 409)
        self.assertEqual(res.json()["error"]["code"], "conflict")

        detail = (await self.client.get("/api/v1/runs/child-1")).json()
        self.assertEqual(detail["status"], RUN_INTERRUPTED)

    async def test_stopping_parent_aborts_active_child_and_inspector_reflects_active_state(
        self,
    ) -> None:
        child_started = asyncio.Event()
        release_child = asyncio.Event()
        self.addCleanup(release_child.set)

        parent_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="task",
                            args={
                                "description": "Long running research",
                                "prompt": "Wait and research",
                                "agent_type": "research",
                            },
                            tool_call_id="tc-task-stop",
                        )
                    ]
                ),
                ScriptedTurn(text="Should not finish after abort."),
            ]
        )

        class _BlockingChildModel(ScriptedModel):
            async def request(self, messages, model_settings, model_request_parameters):
                child_started.set()
                await release_child.wait()
                return await super().request(
                    messages, model_settings, model_request_parameters
                )

        child_model = _BlockingChildModel([ScriptedTurn(text="done")])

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
            patch("src.runs.engine.push_reply_ready", AsyncMock()),
        ):
            stream_task = asyncio.create_task(
                self.client.post(
                    "/api/v1/chats/c1/messages",
                    json=_msg_body("run-parent-stop", "Start long subtask"),
                )
            )
            await asyncio.wait_for(child_started.wait(), timeout=5)

            live_parent = (await self.client.get("/api/v1/runs/run-parent-stop")).json()
            self.assertTrue(live_parent["active"])
            self.assertEqual(len(live_parent["childRuns"]), 1)
            live_child = live_parent["childRuns"][0]
            self.assertTrue(live_child["active"])
            self.assertEqual(live_child["status"], "running")

            child_id = live_child["id"]
            self.assertTrue(
                (await self.client.get(f"/api/v1/runs/{child_id}")).json()["active"]
            )

            stop_res = await self.client.post("/api/v1/runs/run-parent-stop/stop")
            self.assertEqual(stop_res.status_code, 200)
            self.assertTrue(stop_res.json()["stopped"])

            stream_res = await asyncio.wait_for(stream_task, timeout=5)
            await self._wait_settled()

        aborted_events = [
            f["data"]
            for f in _parse_sse(stream_res.text)
            if isinstance(f, dict) and f.get("type") == "data-subagent"
        ]
        self.assertEqual(
            [(e["status"], e.get("stopReason")) for e in aborted_events],
            [("running", None), ("aborted", "user_abort")],
        )

        final_parent = (await self.client.get("/api/v1/runs/run-parent-stop")).json()
        self.assertEqual(final_parent["status"], "aborted")
        self.assertEqual(final_parent["stopReason"], "user_abort")
        self.assertFalse(final_parent["active"])
        self.assertEqual(len(final_parent["childRuns"]), 1)
        self.assertEqual(final_parent["childRuns"][0]["status"], "aborted")
        self.assertEqual(final_parent["childRuns"][0]["stopReason"], "user_abort")
        self.assertFalse(final_parent["childRuns"][0]["active"])


if __name__ == "__main__":
    unittest.main()
