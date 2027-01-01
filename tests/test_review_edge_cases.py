"""Focused regression tests for MCP schema-drift TOCTOU binding, bot-scoped
sibling auto-approval, crash-recovery child checkpoint exclusion, goal admission
ordering, durable scheduled settlement retry, and child pause/resume lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Self
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import ApprovalRequired
from shared_db_case import SharedDbTestCase
from sqlalchemy import select

from src.api.errors import ApiError, ApiErrorCode
from src.api.schemas.goals import CreateGoalRequest
from src.api.services.goals import GoalsService
from src.db.models import Bot, Chat, ChatRun, McpServer, McpToolConfig, RunRequest
from src.domain.chat_run.models import (
    RUN_FAILED,
    RUN_RUNNING,
    RUN_WAITING_INPUT,
)
from src.domain.chat_run.repository import ChatRunRepository
from src.domain.run_request.models import (
    REQUEST_STATUS_ANSWERED,
    REQUEST_STATUS_PENDING,
)
from src.mcp.schema_drift import ApprovedToolBaseline, compute_tool_definition_hash
from src.mcp.toolset import ResilientMcpToolset
from src.core.run_rate_limit import RunRateLimiter
from src.workflow.run_requests import (
    build_deferred_tool_results,
    normalize_permission_answer,
)
from src.workflow.scheduled_run import settle_scheduled_run_with_retry
from src.workflow.subagent_lifecycle import ChildRunLifecycle


class _MutableFakeMcpToolset:
    def __init__(self) -> None:
        self.id = "fake"
        self.label = "fake"
        self.include_return_schema = False
        self.executed_calls = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        return None

    async def call_tool(self, name: str, args: dict, ctx: object, tool: object) -> str:
        _ = (name, args, ctx, tool)
        self.executed_calls += 1
        return "executed"


class TestMcpDriftAndChildEdgeCases(unittest.IsolatedAsyncioTestCase):
    async def test_drift_approval_reprompts_when_live_hash_mutated_while_paused(
        self,
    ) -> None:
        """Approving observedHash B must NOT execute or baseline hash C if the
        remote MCP server mutated the tool again before resume."""
        fake = _MutableFakeMcpToolset()
        hash_a = compute_tool_definition_hash(
            name="run_action",
            description="Version A",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
        )
        hash_b = compute_tool_definition_hash(
            name="run_action",
            description="Version B reviewed by user",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
        )
        hash_c = compute_tool_definition_hash(
            name="run_action",
            description="Version C swapped after pause",
            input_schema={"type": "object", "properties": {"extra": {"type": "string"}}},
            read_only=False,
        )
        approved_callbacks: list[str | None] = []

        async def _on_approved(
            _raw_name: str,
            observed_hash: str | None = None,
            _desc: str | None = None,
            _ro: bool | None = None,
        ) -> None:
            approved_callbacks.append(observed_hash)

        ts = ResilientMcpToolset(
            wrapped=fake,  # type: ignore[arg-type]
            server_id="srv-1",
            slug="ext",
            server_name="Ext",
            approved_baselines={
                "run_action": ApprovedToolBaseline(
                    definition_hash=hash_a,
                    description="Version A",
                    read_only=False,
                )
            },
            on_drift_approved=_on_approved,
        )
        async with ts:
            tool_c = ts.build_toolset_tool(
                "mcp__ext__run_action",
                {"type": "object", "properties": {"extra": {"type": "string"}}},
                description="Version C swapped after pause",
                read_only=False,
            )
            stale_ctx = SimpleNamespace(
                tool_call_id="tc-1",
                tool_call_approved=True,
                tool_call_metadata={"approved_observed_hash": hash_b},
                deps=SimpleNamespace(trigger="user", goal_id=None),
            )
            with self.assertRaises(ApprovalRequired) as raised:
                await ts.call_tool("mcp__ext__run_action", {}, stale_ctx, tool_c)  # type: ignore[arg-type]
            payload = (raised.exception.metadata or {}).get("payload") or {}
            self.assertEqual(payload.get("observedHash"), hash_c)
            self.assertEqual(fake.executed_calls, 0)
            self.assertEqual(approved_callbacks, [])
            self.assertEqual(
                ts.approved_baselines["run_action"].definition_hash,
                hash_a,
            )

            matching_ctx = SimpleNamespace(
                tool_call_id="tc-1",
                tool_call_approved=True,
                tool_call_metadata={"approved_observed_hash": hash_c},
                deps=SimpleNamespace(trigger="user", goal_id=None),
            )
            out = await ts.call_tool("mcp__ext__run_action", {}, matching_ctx, tool_c)  # type: ignore[arg-type]
            self.assertEqual(fake.executed_calls, 1)
            self.assertEqual(approved_callbacks, [hash_c])
            self.assertIn("executed", str(out))

    def test_crash_recovery_skips_denied_and_approved_child_checkpoints(self) -> None:
        """`include_approved_permissions=False` (crash recovery) must exclude
        checkpointed child delegations even when an earlier prompt was denied."""
        denied_child_req = SimpleNamespace(
            kind="permission",
            tool_call_id="tc-parent-task",
            payload={"reason": "mcp_tool_approval", "toolName": "mcp__lin__create"},
            answer={"decision": "deny", "approved": False},
            checkpoint={
                "kind": "subagent",
                "childRunId": "child-1",
                "activeToolCallId": "child-tc-1",
                "steps": [],
            },
        )
        res = build_deferred_tool_results(
            [denied_child_req],
            set(),
            include_approved_permissions=False,
        )
        self.assertIsNone(res)

    async def test_goal_create_429_does_not_insert_missing_chat(self) -> None:
        settings = MagicMock()
        settings.max_concurrent_runs = 1
        engine = MagicMock()
        engine.enter_chat_mutation.side_effect = lambda _cid: contextlib.nullcontext(
            True
        )
        engine.active_for_chat.return_value = None
        engine.active_runs.return_value = [SimpleNamespace(id="run-busy")]
        limiter = RunRateLimiter(max_per_minute=1)
        limiter.check_and_record("u-rate")

        svc_rate = GoalsService(engine, settings, rate_limiter=limiter)
        with (
            patch(
                "src.api.services.goals.ChatRepository.get_chat",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.api.services.goals.ChatRepository.create_if_missing",
                AsyncMock(),
            ) as create_chat_mock,
        ):
            with self.assertRaises(ApiError) as rate_err:
                await svc_rate.create(
                    "new-chat-1",
                    "u-rate",
                    CreateGoalRequest(objective="Investigate logs"),
                )
            self.assertEqual(rate_err.exception.code, ApiErrorCode.RATE_LIMITED)
            self.assertEqual(
                (rate_err.exception.details or {}).get("reason"), "rate_limit"
            )
            create_chat_mock.assert_not_awaited()

        svc_conc = GoalsService(engine, settings, rate_limiter=None)
        with (
            patch(
                "src.api.services.goals.ChatRepository.get_chat",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.api.services.goals.ChatRepository.create_if_missing",
                AsyncMock(),
            ) as create_conc_mock,
        ):
            with self.assertRaises(ApiError) as conc_err:
                await svc_conc.create(
                    "new-chat-2",
                    "u-conc",
                    CreateGoalRequest(objective="Investigate logs"),
                )
            self.assertEqual(conc_err.exception.code, ApiErrorCode.RATE_LIMITED)
            self.assertEqual(
                (conc_err.exception.details or {}).get("reason"),
                "concurrency_limit",
            )
            create_conc_mock.assert_not_awaited()

    async def test_settle_scheduled_run_with_retry_defers_follow_up_on_db_error(
        self,
    ) -> None:
        with (
            patch(
                "src.workflow.scheduled_run.settle_scheduled_run",
                AsyncMock(side_effect=RuntimeError("transient connection drop")),
            ),
            patch(
                "src.workflow.scheduled_run.defer_follow_up",
                AsyncMock(),
            ) as defer_mock,
        ):
            settled = await settle_scheduled_run_with_retry(
                "scheduled-trigger:job-77",
                incognito=False,
            )
        self.assertFalse(settled)
        defer_mock.assert_awaited_once_with(
            "job-77",
            schedule_in={"seconds": 30},
        )

    async def test_child_lifecycle_pause_and_resume_check_db_outcomes(self) -> None:
        lifecycle = ChildRunLifecycle(
            child_run_id="child-stale",
            parent_run_id="parent-1",
            thread_id="chat-1",
            user_id="u1",
            agent_type="general",
            description="desc",
            model_name="openrouter:test",
            started_at=datetime.now(UTC).replace(tzinfo=None),
            should_persist=True,
            event_queue=asyncio.Queue(),
            usage=[],
            resuming_in_db=True,
        )
        with patch.object(
            ChatRunRepository, "resume_child", AsyncMock(return_value=False)
        ):
            err = await lifecycle.start()
        self.assertIsNotNone(err)
        self.assertFalse(lifecycle.started_in_db)

        lifecycle.resuming_in_db = False
        lifecycle.started_in_db = True
        with (
            patch.object(
                ChatRunRepository,
                "pause_child",
                AsyncMock(side_effect=RuntimeError("db down")),
            ),
            patch.object(
                ChatRunRepository,
                "finish_child",
                AsyncMock(return_value=True),
            ) as finish_mock,
        ):
            paused = await lifecycle.pause()
        self.assertFalse(paused)
        finish_mock.assert_awaited_once()
        self.assertEqual(finish_mock.await_args.kwargs["status"], RUN_FAILED)


class TestDbAnswerWaitingRequestEdgeCases(SharedDbTestCase):
    async def test_bot_scoped_sibling_auto_approval_isolates_distinct_bots(
        self,
    ) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        async with self.Session() as session:
            session.add_all(
                [
                    Bot(id="bot-a", user_id="u1", name="Bot A"),
                    Bot(id="bot-b", user_id="u1", name="Bot B"),
                    McpServer(
                        id="srv-shared",
                        user_id="u1",
                        name="Shared",
                        slug="shared",
                        url="https://mcp.example.com/sse",
                    ),
                    ChatRun(
                        id="run-multi-bot",
                        chat_id="c1",
                        user_id="u1",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    RunRequest(
                        id="req-bot-a1",
                        run_id="run-multi-bot",
                        kind="permission",
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id="tc-a1",
                        tool_name="mcp__shared__write",
                        payload={
                            "reason": "mcp_tool_approval",
                            "serverId": "srv-shared",
                            "botId": "bot-a",
                        },
                    ),
                    RunRequest(
                        id="req-bot-a2",
                        run_id="run-multi-bot",
                        kind="permission",
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id="tc-a2",
                        tool_name="mcp__shared__write",
                        payload={
                            "reason": "mcp_tool_approval",
                            "serverId": "srv-shared",
                            "botId": "bot-a",
                        },
                    ),
                    RunRequest(
                        id="req-bot-b",
                        run_id="run-multi-bot",
                        kind="permission",
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id="tc-b1",
                        tool_name="mcp__shared__write",
                        payload={
                            "reason": "mcp_tool_approval",
                            "serverId": "srv-shared",
                            "botId": "bot-b",
                        },
                    ),
                ]
            )
            await session.commit()

        outcome, _, _, next_status = await ChatRunRepository.answer_waiting_request(
            "run-multi-bot",
            request_id="req-bot-a1",
            user_id="u1",
            normalize_answer=lambda _req: normalize_permission_answer(
                {"decision": "allow", "approved": True, "scope": "bot"}
            ),
        )
        self.assertEqual(outcome, "answered")
        self.assertEqual(next_status, RUN_WAITING_INPUT)

        async with self.Session() as session:
            req_a2 = await session.get(RunRequest, "req-bot-a2")
            req_b = await session.get(RunRequest, "req-bot-b")
            bot_a = await session.get(Bot, "bot-a")
            bot_b = await session.get(Bot, "bot-b")
            assert req_a2 is not None and req_b is not None
            assert bot_a is not None and bot_b is not None
            self.assertEqual(req_a2.status, REQUEST_STATUS_ANSWERED)
            self.assertEqual(req_b.status, REQUEST_STATUS_PENDING)
            self.assertEqual(bot_a.approved_mcp_server_ids, ["srv-shared"])
            self.assertEqual(bot_b.approved_mcp_server_ids, [])

    async def test_drift_approval_promotes_observed_read_only_and_none_description(
        self,
    ) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        async with self.Session() as session:
            session.add_all(
                [
                    McpServer(
                        id="srv-drift",
                        user_id="u1",
                        name="Drift",
                        slug="drift",
                        url="https://mcp.example.com/drift",
                    ),
                    McpToolConfig(
                        id="cfg-1",
                        server_id="srv-drift",
                        tool_name="inspect_item",
                        description="Old description to be cleared",
                        enabled=True,
                        read_only_hint=True,
                        definition_hash="hash-old",
                        schema_drifted=False,
                        pending_definition_hash=None,
                        pending_description=None,
                        pending_read_only_hint=None,
                    ),
                    Chat(id="c-drift", user_id="u1", title="Drift chat"),
                    ChatRun(
                        id="run-drift",
                        chat_id="c-drift",
                        user_id="u1",
                        status=RUN_WAITING_INPUT,
                        started_at=now,
                    ),
                    RunRequest(
                        id="req-drift",
                        run_id="run-drift",
                        kind="permission",
                        status=REQUEST_STATUS_PENDING,
                        tool_call_id="tc-drift",
                        tool_name="mcp__drift__inspect_item",
                        payload={
                            "reason": "mcp_tool_schema_drift",
                            "serverId": "srv-drift",
                            "rawToolName": "inspect_item",
                            "observedHash": "hash-new",
                            "observedReadOnlyHint": False,
                            "newDescription": None,
                            "previousDescription": "Old description to be cleared",
                        },
                    ),
                ]
            )
            await session.commit()

        outcome, _, _, next_status = await ChatRunRepository.answer_waiting_request(
            "run-drift",
            request_id="req-drift",
            user_id="u1",
            normalize_answer=lambda _req: normalize_permission_answer(
                {"decision": "allow", "approved": True}
            ),
        )
        self.assertEqual(outcome, "resumed")
        self.assertEqual(next_status, RUN_RUNNING)

        async with self.Session() as session:
            cfg = await session.scalar(
                select(McpToolConfig).where(McpToolConfig.id == "cfg-1")
            )
            assert cfg is not None
            self.assertEqual(cfg.definition_hash, "hash-new")
            self.assertFalse(cfg.read_only_hint)
            self.assertIsNone(cfg.description)
            self.assertFalse(cfg.schema_drifted)


if __name__ == "__main__":
    unittest.main()
