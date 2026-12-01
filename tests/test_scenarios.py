"""Runs every YAML agent scenario under evals/scenarios through the production
step loop with a scripted model. A failing scenario is reported with its id,
version and run id, and its JSON trace is written to SCENARIO_TRACE_DIR.

Set SCENARIO_TAG=critical to run only scenarios carrying that tag.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from evals.harness.scenario import (
    DEFAULT_LIMITS,
    SCENARIOS_DIR,
    Scenario,
    check_expectations,
    load_scenarios,
    run_scenario,
    trace_for,
)


def _trace_dir() -> Path:
    configured = os.environ.get("SCENARIO_TRACE_DIR")
    path = Path(configured) if configured else Path(tempfile.gettempdir()) / "agent-scenario-traces"
    path.mkdir(parents=True, exist_ok=True)
    return path


class TestAgentScenarios(unittest.TestCase):
    def test_scenarios_match_expected_outcomes(self) -> None:
        scenarios = load_scenarios(SCENARIOS_DIR)
        self.assertTrue(scenarios, f"no scenarios discovered under {SCENARIOS_DIR}")

        tag = os.environ.get("SCENARIO_TAG")
        if tag:
            scenarios = [scenario for scenario in scenarios if tag in scenario.tags]
            self.assertTrue(scenarios, f"no scenarios carry the tag {tag!r}")

        for scenario in scenarios:
            with self.subTest(scenario=scenario.label):
                run = asyncio.run(run_scenario(scenario))
                failures = check_expectations(scenario, run)
                if failures:
                    trace_path = _trace_dir() / f"{scenario.id}.v{scenario.version}.{run.run_id}.json"
                    trace_path.write_text(
                        json.dumps(trace_for(scenario, run, failures), indent=2, default=str)
                    )
                    self.fail(
                        f"scenario {scenario.label} run {run.run_id} failed: "
                        + "; ".join(failures)
                        + f" (trace: {trace_path})"
                    )

    def test_two_pass_resume_records_deduplicated_interrupted_returns(self) -> None:
        scenario = Scenario(
            id="harness.two-pass-interrupted-returns",
            version=1,
            description="",
            tags=[],
            prompt="Calculate then check time.",
            limits=dict(DEFAULT_LIMITS),
            abort_after_calls=2,
            resume=True,
            turns=[
                {"tool_calls": [{"name": "calculate", "args": {"expression": "1 + 1"}}]},
                {"tool_calls": [{"name": "get_current_datetime", "args": {}}]},
                {"tool_calls": [{"name": "calculate", "args": {"expression": "2 + 2"}}]},
                {"text": "All done."},
            ],
            expect={
                "status": "completed",
                "stop_reason": "end_turn",
                "interrupted_tool_returns": ["get_current_datetime"],
            },
            path=Path("memory.yaml"),
        )
        run = asyncio.run(run_scenario(scenario))
        self.assertEqual(check_expectations(scenario, run), [])

    def test_uncompacted_direct_resume_preserves_mcp_permission_and_repairs_prior_history(
        self,
    ) -> None:
        scenario = Scenario(
            id="harness.uncompacted-resume-mcp",
            version=1,
            description="",
            tags=[],
            prompt="Post update.",
            limits=dict(DEFAULT_LIMITS),
            resume=True,
            run_compacted=False,
            history=[
                {"role": "user", "text": "Earlier turn"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "tc-prior", "name": "calculate", "args": {"expression": "1 + 1"}}
                    ],
                },
            ],
            resume_messages=[
                {"role": "user", "text": "Post update"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "tc-mcp",
                            "name": "mcp__slack__post_message",
                            "args": {"channel": "#ops", "text": "hi"},
                        }
                    ],
                },
            ],
            turns=[{"text": "Should not run."}],
            expect={
                "status": "waiting_input",
                "model_calls": 0,
                "pending_request_kinds": ["permission"],
                "pending_request_tools": ["mcp__slack__post_message"],
            },
            path=Path("memory.yaml"),
        )
        run = asyncio.run(run_scenario(scenario))
        self.assertEqual(check_expectations(scenario, run), [])

    def test_uncompacted_direct_resume_does_not_double_close_prior_orphaned_call(
        self,
    ) -> None:
        scenario = Scenario(
            id="harness.uncompacted-resume-prior-orphan",
            version=1,
            description="",
            tags=[],
            prompt="Continue.",
            limits=dict(DEFAULT_LIMITS),
            resume=True,
            run_compacted=False,
            history=[
                {"role": "user", "text": "Earlier turn"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "tc-prior", "name": "calculate", "args": {"expression": "1 + 1"}}
                    ],
                },
            ],
            resume_messages=[
                {"role": "user", "text": "Check time"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "tc-cur", "name": "get_current_datetime", "args": {}}
                    ],
                },
            ],
            turns=[{"text": "Continued."}],
            expect={
                "status": "completed",
                "stop_reason": "end_turn",
                "model_calls": 1,
                "interrupted_tool_returns": ["calculate", "get_current_datetime"],
            },
            path=Path("memory.yaml"),
        )
        run = asyncio.run(run_scenario(scenario))
        self.assertEqual(check_expectations(scenario, run), [])

    def test_direct_resume_already_completed_sets_completed_outcome(self) -> None:
        scenario = Scenario(
            id="harness.already-completed-resume",
            version=1,
            description="",
            tags=[],
            prompt="Hi.",
            limits=dict(DEFAULT_LIMITS),
            resume=True,
            history=[
                {"role": "user", "text": "Hi"},
                {"role": "assistant", "text": "Already answered."},
            ],
            turns=[{"text": "Should not run."}],
            expect={
                "status": "completed",
                "stop_reason": "end_turn",
                "model_calls": 0,
            },
            path=Path("memory.yaml"),
        )
        run = asyncio.run(run_scenario(scenario))
        self.assertEqual(check_expectations(scenario, run), [])
