"""Unit tests for Goal Mode limits, progress/stagnation detection, verifier
usage accounting, and push notification titles."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.usage import RequestUsage, RunUsage
from secret_fakes import SECRET_SETTINGS
from storage_fakes import S3_SETTINGS

from src.core.run_limits import (
    DEFAULT_GOAL_MAX_COST_USD,
    DEFAULT_GOAL_MAX_DURATION_SECONDS,
    DEFAULT_GOAL_MAX_STEPS,
    RunLimits,
)
from src.core.settings import Settings
from src.db.models import Goal, Notification
from src.domain.goal.models import (
    GOAL_ACTIVE,
    GOAL_COMPLETED,
    GOAL_PAUSE_BUDGET,
    GOAL_PAUSE_ERROR,
    GOAL_PAUSE_STAGNANT,
    GOAL_PAUSE_USER,
    GOAL_PAUSED,
)
from src.workflow import push_notifications as pn
from src.workflow.goal_progress import (
    compute_segment_limits,
    extract_verified_completion,
    goal_notification_content,
    is_goal_budget_reached,
    segment_made_progress,
)
from src.workflow.goal_verifier import (
    GoalVerification,
    build_verification_evidence,
    verify_goal_completion,
)


def _make_goal(**overrides) -> Goal:
    now = datetime.now(UTC).replace(tzinfo=None)
    defaults = {
        "id": "g1",
        "user_id": "u1",
        "bot_id": None,
        "chat_id": "c1",
        "objective": "Research and summarize the topic",
        "status": GOAL_ACTIVE,
        "pause_reason": None,
        "max_cost_usd": Decimal("5.00"),
        "max_steps": 200,
        "max_duration_seconds": 3600,
        "cost_usd": Decimal(0),
        "total_steps": 0,
        "total_tokens": 0,
        "runs_count": 0,
        "stagnant_runs": 0,
        "elapsed_seconds": 0,
        "summary": None,
        "last_error": None,
        "started_at": now,
        "completed_at": None,
        "created_at": now,
        "updated_at": now,
    }
    defaults.update(overrides)
    return Goal(**defaults)


class TestGoalSettingsDefaults(unittest.TestCase):
    def test_settings_goal_defaults_and_blank_fallback(self) -> None:
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url="postgres://db/app",
            goal_max_cost_usd="",  # type: ignore[arg-type]
            goal_max_steps="",  # type: ignore[arg-type]
            goal_max_duration_seconds="",  # type: ignore[arg-type]
            **S3_SETTINGS,
            **OPENROUTER_SETTINGS,
            **SECRET_SETTINGS,
            **ADMIN_SETTINGS,
        )
        self.assertEqual(settings.goal_max_cost_usd, DEFAULT_GOAL_MAX_COST_USD)
        self.assertEqual(settings.goal_max_steps, DEFAULT_GOAL_MAX_STEPS)
        self.assertEqual(
            settings.goal_max_duration_seconds, DEFAULT_GOAL_MAX_DURATION_SECONDS
        )
        self.assertEqual(settings.goal_limits.max_cost_usd, Decimal("5.00"))
        self.assertEqual(settings.goal_limits.max_steps, 200)
        self.assertEqual(settings.goal_limits.max_duration_seconds, 3600)


class TestGoalProgressHelpers(unittest.TestCase):
    def test_compute_segment_limits_clamps_to_remaining_budget(self) -> None:
        base = RunLimits(
            max_steps=25,
            max_tokens=100_000,
            max_cost_usd=Decimal("2.00"),
            timeout_seconds=300.0,
        )
        goal = _make_goal(
            max_cost_usd=Decimal("5.00"),
            cost_usd=Decimal("4.50"),
            max_steps=30,
            total_steps=20,
            max_duration_seconds=1000,
            elapsed_seconds=900,
        )
        seg = compute_segment_limits(goal, base)
        self.assertIsNotNone(seg)
        assert seg is not None
        self.assertEqual(seg.max_steps, 10)
        self.assertEqual(seg.max_cost_usd, Decimal("0.50"))
        self.assertEqual(seg.timeout_seconds, 100.0)

    def test_compute_segment_limits_returns_none_when_exhausted(self) -> None:
        self.assertIsNone(
            compute_segment_limits(
                _make_goal(max_cost_usd=Decimal("1.00"), cost_usd=Decimal("1.00"))
            )
        )
        self.assertIsNone(
            compute_segment_limits(_make_goal(max_steps=10, total_steps=10))
        )
        self.assertIsNone(
            compute_segment_limits(
                _make_goal(max_duration_seconds=60, elapsed_seconds=60)
            )
        )
        self.assertTrue(
            is_goal_budget_reached(_make_goal(max_steps=5, total_steps=5))
        )

    def test_segment_made_progress_rules(self) -> None:
        # Plain text only -> stagnant
        plain = [ModelResponse(parts=[TextPart(content="Still thinking")])]
        self.assertFalse(segment_made_progress(plain))

        # Rejected goal_complete only -> stagnant
        rejected_complete = [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="goal_complete",
                        tool_call_id="c1",
                        content={"completed": False, "reason": "open_todos"},
                    )
                ]
            )
        ]
        self.assertFalse(segment_made_progress(rejected_complete))

        # todo_read only -> stagnant
        read_only = [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="todo_read",
                        tool_call_id="c2",
                        content={"success": True, "todos": []},
                    )
                ]
            )
        ]
        self.assertFalse(segment_made_progress(read_only))

        # Failed tool call -> stagnant
        failed_tool = [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="generic_http_fetch",
                        tool_call_id="c3",
                        content={"success": False, "error": "timeout"},
                    )
                ]
            )
        ]
        self.assertFalse(segment_made_progress(failed_tool))

        # Successful tool call -> progress
        ok_tool = [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="calculate",
                        tool_call_id="c4",
                        content="42",
                    )
                ]
            )
        ]
        self.assertTrue(segment_made_progress(ok_tool))

        # Todo completion -> progress
        self.assertTrue(
            segment_made_progress(
                plain,
                todos_before=[("t1", "Step 1", "in_progress")],
                todos_after=[("t1", "Step 1", "completed")],
            )
        )
        # Unchanged todos -> stagnant
        self.assertFalse(
            segment_made_progress(
                plain,
                todos_before=[("t1", "Step 1", "in_progress")],
                todos_after=[("t1", "Step 1", "in_progress")],
            )
        )
        # New generated file -> progress
        self.assertTrue(segment_made_progress(plain, files_before=0, files_after=1))

    def test_extract_verified_completion(self) -> None:
        msgs = [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="goal_complete",
                        tool_call_id="c1",
                        content={"completed": False, "reason": "open_todos"},
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="goal_complete",
                        tool_call_id="c2",
                        content={
                            "completed": True,
                            "reason": "verified",
                            "summary": "All tasks completed.",
                        },
                    )
                ]
            ),
        ]
        self.assertEqual(extract_verified_completion(msgs), "All tasks completed.")

    def test_goal_notification_content(self) -> None:
        completed = goal_notification_content(
            _make_goal(status=GOAL_COMPLETED, summary="Done!")
        )
        self.assertIsNotNone(completed)
        assert completed is not None
        self.assertEqual(completed[0], "goal_completed")

        for reason in (GOAL_PAUSE_BUDGET, GOAL_PAUSE_STAGNANT, GOAL_PAUSE_ERROR):
            paused = goal_notification_content(
                _make_goal(status=GOAL_PAUSED, pause_reason=reason, last_error="boom")
            )
            self.assertIsNotNone(paused)
            assert paused is not None
            self.assertEqual(paused[0], "goal_paused")

        self.assertIsNone(
            goal_notification_content(
                _make_goal(status=GOAL_PAUSED, pause_reason=GOAL_PAUSE_USER)
            )
        )


class TestGoalVerifierAndPush(unittest.IsolatedAsyncioTestCase):
    async def test_verify_goal_completion_accumulates_usage(self) -> None:
        fake_response = ModelResponse(
            parts=[TextPart(content='{"verified": true, "missing": []}')],
            usage=RequestUsage(input_tokens=40, output_tokens=15),
            provider_details={"cost": 0.0002},
        )
        fake_result = SimpleNamespace(
            output=GoalVerification(verified=True, missing=[]),
            usage=lambda: RunUsage(
                requests=1,
                tool_calls=0,
                input_tokens=40,
                output_tokens=15,
            ),
            all_messages=lambda: [fake_response],
            new_messages=lambda: [fake_response],
        )
        fake_agent = SimpleNamespace(run=AsyncMock(return_value=fake_result))
        collector: list[dict] = []

        with patch("src.workflow.agents.goal_verifier_agent", return_value=fake_agent):
            verification = await verify_goal_completion(
                objective="Compute 6 * 7",
                summary="Computed 42",
                evidence=build_verification_evidence(
                    [
                        ModelResponse(
                            parts=[ToolCallPart(tool_name="calculate", args={"expression": "6*7"}, tool_call_id="c1")]
                        ),
                        ModelRequest(
                            parts=[ToolReturnPart(tool_name="calculate", tool_call_id="c1", content="42")]
                        ),
                    ]
                ),
                usage_collector=collector,
            )

        self.assertTrue(verification.verified)
        self.assertEqual(verification.missing, [])
        self.assertEqual(len(collector), 1)
        self.assertEqual(collector[0]["agent"], "goal_verifier")
        self.assertEqual(collector[0]["tokens"]["input"], 40)

    async def test_push_notification_supports_goal_kinds(self) -> None:
        captured: list = []

        async def fake_push_to_user(user_id, build):
            captured.append(build(None))
            return 1

        with patch.object(pn, "push_to_user", side_effect=fake_push_to_user):
            for kind, expected_fallback in (
                ("goal_completed", pn.GOAL_COMPLETED_TITLE),
                ("goal_paused", pn.GOAL_PAUSED_TITLE),
            ):
                row = Notification(
                    id=f"n-{kind}",
                    user_id="u1",
                    chat_id="c1",
                    job_id=f"job-{kind}",
                    kind=kind,
                    title="Goal update",
                    body="Summary",
                )
                await pn.push_notification(row)
                self.assertEqual(captured[-1].fallback_title, expected_fallback)
                self.assertEqual(captured[-1].data["kind"], kind)

    async def test_goal_complete_rejects_when_sibling_tool_call_present(self) -> None:
        from src.deps import RunDeps
        from src.tools.goal_complete import goal_complete

        sibling_response = ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="todo_write",
                    args={"todos": [{"content": "Later", "status": "pending"}]},
                    tool_call_id="tc-todo",
                ),
                ToolCallPart(
                    tool_name="goal_complete",
                    args={"summary": "Done"},
                    tool_call_id="tc-complete",
                ),
            ]
        )
        ctx = SimpleNamespace(
            deps=RunDeps(
                thread_id="c1",
                goal_id="g1",
                goal_objective="Finish all work",
            ),
            messages=[sibling_response],
            tool_call_id="tc-complete",
        )
        result = await goal_complete(ctx, summary="Done")  # type: ignore[arg-type]
        self.assertFalse(result.completed)
        self.assertEqual(result.reason, "sibling_tool_calls")


if __name__ == "__main__":
    unittest.main()
