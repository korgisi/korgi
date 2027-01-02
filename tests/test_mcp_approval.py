"""Unit tests for server-level MCP approval policy, YOLO unattended runs,
scoped permission answers, and scheduling tool guards."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Self
from unittest.mock import AsyncMock, patch

from pydantic_ai import ApprovalRequired, RunContext, ToolApproved, ToolDenied
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from src.deps import RunDeps
from src.domain.chat_run.models import TRIGGER_GOAL, TRIGGER_SCHEDULED, TRIGGER_USER
from src.domain.run_request.models import REQUEST_KIND_PERMISSION
from src.mcp.discovery import LazyMcpRegistry, LazyMcpServerSummary, LazyMcpToolEntry
from src.mcp.policy import (
    destructive_from_metadata,
    is_safe_read_only_metadata,
    open_world_from_metadata,
    read_only_from_metadata,
    requires_mcp_tool_approval,
)
from src.mcp.toolset import ResilientMcpToolset
from src.tools.routines import routine
from src.tools.schedule_follow_up import schedule_follow_up
from src.workflow.run_requests import (
    build_deferred_tool_results,
    normalize_permission_answer,
)


def _run_ctx(
    *,
    trigger: str = TRIGGER_USER,
    goal_id: str | None = None,
    incognito: bool = False,
    bot_id: str | None = None,
    is_child_run: bool = False,
    tool_call_approved: bool = False,
    trusted_mcp_server_ids: frozenset[str] | None = None,
) -> RunContext[RunDeps]:
    deps = RunDeps(
        thread_id="chat-1",
        resource_id="user-1",
        run_id="run-1",
        trigger=trigger,
        goal_id=goal_id,
        incognito=incognito,
        bot_id=bot_id,
        is_child_run=is_child_run,
        trusted_mcp_server_ids=trusted_mcp_server_ids,
    )
    return RunContext(
        deps=deps,
        model=TestModel(),
        usage=RunUsage(),
        tool_call_id="tc-1",
        tool_call_approved=tool_call_approved,
    )


class TestMcpApprovalPolicy(unittest.TestCase):
    def test_metadata_hints_and_safe_read_only(self) -> None:
        self.assertTrue(read_only_from_metadata({"readOnlyHint": True}))
        self.assertTrue(
            destructive_from_metadata({"annotations": {"destructiveHint": True}})
        )
        self.assertTrue(open_world_from_metadata({"openWorldHint": True}))
        self.assertTrue(
            is_safe_read_only_metadata({"readOnlyHint": True, "destructiveHint": False})
        )
        # Destructive hint overrides readOnlyHint for safety.
        self.assertFalse(
            is_safe_read_only_metadata({"readOnlyHint": True, "destructiveHint": True})
        )
        self.assertFalse(is_safe_read_only_metadata(None))

    def test_policy_matrix_and_unattended_yolo(self) -> None:
        ro_meta = {"readOnlyHint": True, "destructiveHint": False}
        write_meta = {"readOnlyHint": False, "destructiveHint": False}
        unannotated_meta: dict[str, object] = {}

        # Default `auto`: read-only runs, writes & unannotated ask.
        self.assertFalse(
            requires_mcp_tool_approval(
                server_policy="auto",
                server_id="srv-1",
                trusted_server_ids=(),
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=ro_meta,
            )
        )
        self.assertTrue(
            requires_mcp_tool_approval(
                server_policy="auto",
                server_id="srv-1",
                trusted_server_ids=(),
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=write_meta,
            )
        )
        self.assertTrue(
            requires_mcp_tool_approval(
                server_policy="auto",
                server_id="srv-1",
                trusted_server_ids=(),
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=unannotated_meta,
            )
        )

        # `allow` never asks.
        self.assertFalse(
            requires_mcp_tool_approval(
                server_policy="allow",
                server_id="srv-1",
                trusted_server_ids=(),
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=write_meta,
            )
        )

        # `ask` asks even for read-only until server is trusted in chat/bot.
        self.assertTrue(
            requires_mcp_tool_approval(
                server_policy="ask",
                server_id="srv-1",
                trusted_server_ids=(),
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=ro_meta,
            )
        )
        self.assertFalse(
            requires_mcp_tool_approval(
                server_policy="ask",
                server_id="srv-1",
                trusted_server_ids={"srv-1"},
                trigger=TRIGGER_USER,
                goal_id=None,
                metadata=write_meta,
            )
        )

        # Unattended `scheduled` and `goal` runs always allow (YOLO mode).
        for trigger, goal_id in (
            (TRIGGER_SCHEDULED, None),
            (TRIGGER_GOAL, None),
            (TRIGGER_USER, "goal-1"),
        ):
            self.assertFalse(
                requires_mcp_tool_approval(
                    server_policy="ask",
                    server_id="srv-1",
                    trusted_server_ids=(),
                    trigger=trigger,
                    goal_id=goal_id,
                    metadata=write_meta,
                )
            )

    def test_lazy_registry_read_only_view_excludes_destructive_tools(self) -> None:
        registry = LazyMcpRegistry(
            servers=[
                LazyMcpServerSummary(
                    server_id="srv-1",
                    slug="srv",
                    name="Server",
                    tool_names=("safe_read", "bad_read"),
                )
            ],
            tools=[
                LazyMcpToolEntry(
                    server_id="srv-1",
                    server_slug="srv",
                    server_name="Server",
                    name="safe_read",
                    namespaced_name="mcp__srv__safe_read",
                    read_only=True,
                    destructive=False,
                ),
                LazyMcpToolEntry(
                    server_id="srv-1",
                    server_slug="srv",
                    server_name="Server",
                    name="bad_read",
                    namespaced_name="mcp__srv__bad_read",
                    read_only=True,
                    destructive=True,
                ),
            ],
        )
        ro_view = registry.read_only_view()
        self.assertEqual([t.name for t in ro_view.tools], ["safe_read"])


class TestScopedPermissionAnswers(unittest.TestCase):
    def test_normalize_permission_answer_scopes(self) -> None:
        self.assertEqual(
            normalize_permission_answer({"decision": "allow", "scope": "bot"}),
            {"decision": "allow", "approved": True, "scope": "bot"},
        )
        self.assertEqual(
            normalize_permission_answer({"decision": "allow", "scope": "chat"}),
            {"decision": "allow", "approved": True, "scope": "chat"},
        )
        self.assertEqual(
            normalize_permission_answer({"decision": "allow", "scope": "server"}),
            {"decision": "allow", "approved": True, "scope": "server"},
        )
        # Denied answers never carry a trust scope.
        self.assertEqual(
            normalize_permission_answer(
                {"decision": "deny", "approved": False, "scope": "server"}
            ),
            {"decision": "deny", "approved": False},
        )
        with self.assertRaises(ValueError):
            normalize_permission_answer({"decision": "allow", "scope": "forever"})

    def test_build_deferred_results_skips_approved_on_crash_resume(self) -> None:
        req = SimpleNamespace(
            kind=REQUEST_KIND_PERMISSION,
            tool_call_id="tc-1",
            payload={"toolName": "mcp__linear__create_issue"},
            answer={"decision": "allow", "approved": True, "scope": "once"},
        )
        normal = build_deferred_tool_results([req], set())
        assert normal is not None
        self.assertIsInstance(normal.approvals["tc-1"], ToolApproved)

        crash_resume = build_deferred_tool_results(
            [req], set(), include_approved_permissions=False
        )
        self.assertIsNone(crash_resume)

        denied_req = SimpleNamespace(
            kind=REQUEST_KIND_PERMISSION,
            tool_call_id="tc-2",
            payload={"toolName": "mcp__linear__delete_issue"},
            answer={"decision": "deny", "approved": False, "note": "No"},
        )
        denied = build_deferred_tool_results([denied_req], set())
        assert denied is not None
        self.assertIsInstance(denied.approvals["tc-2"], ToolDenied)


class _FakeInnerToolset:
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def call_tool(self, *args: object) -> dict[str, bool]:
        return {"ok": True}


class TestResilientToolsetAndSchedulingGuards(unittest.IsolatedAsyncioTestCase):
    async def test_child_run_raises_approval_required_unless_non_interactive(
        self,
    ) -> None:
        toolset = ResilientMcpToolset(
            wrapped=_FakeInnerToolset(),  # type: ignore[arg-type]
            server_id="srv-1",
            server_name="Linear",
            slug="linear",
            approval_policy="auto",
        )
        tool = toolset.build_toolset_tool(
            "mcp__linear__create_issue", {}, read_only=False
        )
        async with toolset:
            with self.assertRaises(ApprovalRequired) as exc_info:
                await toolset.call_tool(
                    "mcp__linear__create_issue",
                    {"title": "Hi"},
                    _run_ctx(is_child_run=False),
                    tool,
                )
            payload = exc_info.exception.metadata["payload"]
            self.assertEqual(payload["serverId"], "srv-1")
            self.assertEqual(payload["serverName"], "Linear")
            self.assertEqual(payload["rawToolName"], "create_issue")
            self.assertEqual(payload["reason"], "mcp_tool_approval")

            with self.assertRaises(ApprovalRequired) as child_exc:
                await toolset.call_tool(
                    "mcp__linear__create_issue", {"title": "Hi"}, _run_ctx(is_child_run=True), tool
                )
            self.assertEqual(child_exc.exception.metadata["payload"]["reason"], "mcp_tool_approval")
            goal_res = await toolset.call_tool(
                "mcp__linear__create_issue", {"title": "Hi"}, _run_ctx(trigger=TRIGGER_GOAL), tool
            )
            self.assertIn("ok", str(goal_res))

        non_interactive = ResilientMcpToolset(
            wrapped=_FakeInnerToolset(),  # type: ignore[arg-type]
            server_id="srv-1",
            server_name="Linear",
            slug="linear",
            approval_policy="auto",
            allow_approval_requests=False,
        )
        async with non_interactive:
            ni_res = await non_interactive.call_tool(
                "mcp__linear__create_issue",
                {"title": "Hi"},
                _run_ctx(is_child_run=True),
                tool,
            )
            self.assertTrue(ni_res["error"])
            self.assertTrue(ni_res["approval_required"])

    async def test_schedule_follow_up_blocks_incognito_and_scheduled_runs(self) -> None:
        incognito_res = await schedule_follow_up(
            _run_ctx(incognito=True),
            title="Check",
            instruction="Check status",
            scheduled_for="2099-01-01T10:00:00+00:00",
        )
        self.assertFalse(incognito_res.success)
        self.assertEqual(
            incognito_res.error, "schedule_follow_up_disabled_in_incognito"
        )

        sched_res = await schedule_follow_up(
            _run_ctx(trigger=TRIGGER_SCHEDULED),
            title="Check",
            instruction="Check status",
            scheduled_for="2099-01-01T10:00:00+00:00",
        )
        self.assertFalse(sched_res.success)
        self.assertEqual(
            sched_res.error, "schedule_follow_up_restricted_in_scheduled_run"
        )

    async def test_routine_blocks_scheduled_runs_but_allows_interactive_without_approval(
        self,
    ) -> None:
        sched_res = await routine(
            _run_ctx(trigger=TRIGGER_SCHEDULED, bot_id="bot-1"),
            action="create",
            title="Daily",
            instruction="Summarize",
            cron="0 9 * * *",
        )
        self.assertFalse(sched_res.success)
        self.assertEqual(sched_res.error, "routine_restricted_in_scheduled_run")

        with patch(
            "src.tools.routines.RoutineRepository.list_for_bot",
            new=AsyncMock(return_value=[]),
        ):
            list_res = await routine(
                _run_ctx(trigger=TRIGGER_SCHEDULED, bot_id="bot-1"),
                action="list",
            )
            self.assertTrue(list_res.success)

    async def test_deps_trusted_mcp_server_ids_overrides_parent_toolset_trust(
        self,
    ) -> None:
        # Simulates `ask_bot`: parent toolset may trust `srv-1` (caller bot),
        # while child `deps.trusted_mcp_server_ids` carries only consulted bot's
        # trust (`frozenset()` when untrusted, `frozenset({"srv-1"})` when trusted).
        toolset = ResilientMcpToolset(
            wrapped=_FakeInnerToolset(),
            server_id="srv-1",
            server_name="Linear",
            slug="linear",
            approval_policy="auto",
            trusted_server_ids=frozenset({"srv-1"}),
        )
        async with toolset:
            tool = toolset.build_toolset_tool(
                "mcp__linear__create_issue",
                {"type": "object", "properties": {"title": {"type": "string"}}},
                description="Create issue",
                read_only=False,
            )
            with self.assertRaises(ApprovalRequired):
                await toolset.call_tool(
                    "mcp__linear__create_issue",
                    {"title": "Hi"},
                    _run_ctx(is_child_run=True, trusted_mcp_server_ids=frozenset()),
                    tool,
                )

        untrusted_parent_toolset = ResilientMcpToolset(
            wrapped=_FakeInnerToolset(),
            server_id="srv-1",
            server_name="Linear",
            slug="linear",
            approval_policy="auto",
            trusted_server_ids=frozenset(),
        )
        async with untrusted_parent_toolset:
            tool = untrusted_parent_toolset.build_toolset_tool(
                "mcp__linear__create_issue",
                {"type": "object", "properties": {"title": {"type": "string"}}},
                description="Create issue",
                read_only=False,
            )
            trusted_consult = await untrusted_parent_toolset.call_tool(
                "mcp__linear__create_issue",
                {"title": "Hi"},
                _run_ctx(
                    is_child_run=True,
                    trusted_mcp_server_ids=frozenset({"srv-1"}),
                ),
                tool,
            )
            self.assertIn("ok", str(trusted_consult))

    def test_build_permission_denial_tool_message_preserves_caller_tool_name(
        self,
    ) -> None:
        from src.workflow.run_record import (
            STEER_PERMISSION_DENIAL_NOTE,
            build_permission_denial_tool_message,
        )

        req = SimpleNamespace(
            tool_call_id="call-lazy-1",
            tool_name="mcp__linear__create_issue",
            payload={"toolName": "mcp__linear__create_issue"},
        )
        record = build_permission_denial_tool_message(
            message_id="permission-denial:msg-1",
            requests=[req],
            call_tool_names={"call-lazy-1": "mcp_call_tool"},
        )
        self.assertIsNotNone(record)
        assert record is not None
        part = record.content["parts"][0]
        self.assertEqual(part["tool_name"], "mcp_call_tool")
        self.assertEqual(part["tool_call_id"], "call-lazy-1")
        self.assertIn(STEER_PERMISSION_DENIAL_NOTE, part["content"])

    async def test_waiting_permission_auto_denied_on_steer_but_queued_on_queue_mode(
        self,
    ) -> None:
        from datetime import UTC, datetime

        from src.domain.chat_run.models import RUN_WAITING_INPUT
        from src.runs.engine import RunEngine
        from src.runs.models import RunJob, UserMessage
        from src.workflow.run_record import STEER_PERMISSION_DENIAL_NOTE

        async def noop_source(**_kwargs: object):
            if False:
                yield ""

        engine = RunEngine(noop_source)  # type: ignore[arg-type]
        now = datetime.now(UTC).replace(tzinfo=None)
        waiting = SimpleNamespace(
            id="run-wait-1",
            chat_id="c1",
            user_id="u1",
            status=RUN_WAITING_INPUT,
            trigger="user",
            goal_id=None,
            bot_id=None,
            model="openai/gpt-5.4-mini",
        )
        perm_req = SimpleNamespace(
            id="req-perm-1",
            run_id="run-wait-1",
            kind=REQUEST_KIND_PERMISSION,
            status="pending",
            tool_call_id="tc-perm-1",
            tool_name="mcp__linear__create_issue",
            payload={
                "toolName": "mcp__linear__create_issue",
                "serverId": "srv-1",
                "reason": "mcp_tool_approval",
            },
            created_at=now,
        )

        # 1. Explicit `mode="queue"` leaves permission pending and queues for next turn.
        queue_job = RunJob(
            id="msg-queue-1",
            chat_id="c1",
            user_id="u1",
            mode="queue",
            messages=[{"role": "user", "content": "Afterwards do X"}],
            user_message=UserMessage(
                parts=[{"type": "text", "text": "Afterwards do X"}]
            ),
        )
        deny_mock = AsyncMock()
        enqueue_mock = AsyncMock(
            return_value=SimpleNamespace(kind="queued", queued_message_id="msg-queue-1")
        )
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[perm_req]),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.deny_waiting_permissions",
                deny_mock,
            ),
            patch.object(engine, "_enqueue_for_run", enqueue_mock),
        ):
            queued_res = await engine._handle_waiting_run(waiting, queue_job)  # type: ignore[arg-type]

        self.assertEqual(queued_res.kind, "queued")
        deny_mock.assert_not_awaited()
        enqueue_mock.assert_awaited_once()

        # 2. Default `mode="steer"` auto-denies waiting permission(s) and resumes.
        steer_job = RunJob(
            id="msg-steer-1",
            chat_id="c1",
            user_id="u1",
            mode="steer",
            messages=[{"role": "user", "content": "Skip ticket, just summarize"}],
            user_message=UserMessage(
                parts=[{"type": "text", "text": "Skip ticket, just summarize"}]
            ),
        )
        denied_req = SimpleNamespace(
            **{
                **perm_req.__dict__,
                "status": "answered",
                "answer": {
                    "decision": "deny",
                    "approved": False,
                    "note": STEER_PERMISSION_DENIAL_NOTE,
                    "via": "message",
                },
            }
        )
        fake_chat = SimpleNamespace(
            id="c1", user_id="u1", is_incognito=False, bot_id=None, model_id=None
        )
        deny_resume_mock = AsyncMock(return_value=([denied_req], False, True))
        with (
            patch(
                "src.runs.engine.RunRequestRepository.list_pending",
                AsyncMock(return_value=[perm_req]),
            ),
            patch(
                "src.runs.engine.MessageRepository.get_by_id",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.runs.engine.ChatRepository.get_chat",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.runs.engine.prepare_user_prompt",
                AsyncMock(return_value="Skip ticket, just summarize"),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.deny_waiting_permissions",
                deny_resume_mock,
            ),
            patch(
                "src.runs.engine.MessageRepository.list_run_rows",
                AsyncMock(return_value=[]),
            ),
            patch(
                "src.runs.engine.RunRequestRepository.list_answered",
                AsyncMock(return_value=[denied_req]),
            ),
            patch(
                "src.runs.engine.ChatRunRepository.get_status",
                AsyncMock(return_value="completed"),
            ),
        ):
            steer_res = await engine._handle_waiting_run(waiting, steer_job)  # type: ignore[arg-type]
            self.assertEqual(steer_res.kind, "resumed")
            assert steer_res.run is not None
            assert steer_res.run.task is not None
            await steer_res.run.task

        deny_resume_mock.assert_awaited_once()
        self.assertEqual(
            deny_resume_mock.await_args.kwargs["note"], STEER_PERMISSION_DENIAL_NOTE
        )
