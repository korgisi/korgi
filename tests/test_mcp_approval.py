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


class TestResilientToolsetAndSchedulingGuards(unittest.IsolatedAsyncioTestCase):
    async def test_child_run_receives_structured_error_instead_of_pausing(self) -> None:
        class DummyWrapped:
            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def call_tool(self, *args: object) -> dict[str, bool]:
                return {"ok": True}

        toolset = ResilientMcpToolset(
            wrapped=DummyWrapped(),  # type: ignore[arg-type]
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

            child_res = await toolset.call_tool(
                "mcp__linear__create_issue",
                {"title": "Hi"},
                _run_ctx(is_child_run=True),
                tool,
            )
            self.assertTrue(child_res["error"])
            self.assertTrue(child_res["approval_required"])

            # Goal run executes immediately without ApprovalRequired.
            goal_res = await toolset.call_tool(
                "mcp__linear__create_issue",
                {"title": "Hi"},
                _run_ctx(trigger=TRIGGER_GOAL),
                tool,
            )
            self.assertIn("ok", str(goal_res))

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
