"""Unit tests for sub-agent lifecycle persistence, retry/recovery, setup errors,
and cancellation status emission."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.tools import RunContext

from evals.harness.scripted import ScriptedModel, ScriptedTurn
from src.deps import RunDeps
from src.tools.task import SubagentType
from src.workflow import subagent_lifecycle
from src.workflow.subagents import (
    SUBAGENT_SPECS,
    is_child_run_active,
    run_subagent,
)
from src.workflow.tool_errors import ToolErrorRepair


def _fake_ctx(deps: RunDeps) -> RunContext[RunDeps]:
    return SimpleNamespace(deps=deps)  # type: ignore[return-value]


def _scripted_child_agent_factory(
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


class TestSubagentLifecycleUnit(unittest.IsolatedAsyncioTestCase):
    async def test_setup_failure_after_db_start_finalizes_child_and_cleans_active(
        self,
    ) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        start_mock = AsyncMock()
        finish_mock = AsyncMock(return_value=True)
        deps = RunDeps(
            thread_id="c1",
            resource_id="u1",
            run_id="p1",
            event_queue=queue,
            persist_child_runs=True,
        )

        def broken_factory(_agent_type: SubagentType) -> Any:
            raise RuntimeError("agent setup boom")

        with (
            patch.object(subagent_lifecycle.ChatRunRepository, "start", start_mock),
            patch.object(
                subagent_lifecycle.ChatRunRepository, "finish_child", finish_mock
            ),
        ):
            result = await run_subagent(
                _fake_ctx(deps),
                description="Setup fail",
                prompt="Do work",
                agent_type="analyst",
                agent_factory=broken_factory,
            )

        self.assertFalse(result.success)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.stop_reason, "error")
        self.assertIn("agent setup boom", result.error or "")
        self.assertFalse(is_child_run_active(result.run_id))
        start_mock.assert_awaited_once()
        finish_mock.assert_awaited_once()
        self.assertEqual(finish_mock.await_args.kwargs["status"], "failed")

        events = [json.loads(queue.get_nowait()) for _ in range(queue.qsize())]
        self.assertEqual([e["type"] for e in events], ["data-subagent"])
        self.assertEqual(events[0]["data"]["status"], "failed")

    async def test_transient_finish_child_error_retries_and_succeeds(self) -> None:
        start_mock = AsyncMock()
        finish_mock = AsyncMock(side_effect=[RuntimeError("transient db"), True])
        deps = RunDeps(
            thread_id="c1",
            resource_id="u1",
            run_id="p1",
            persist_child_runs=True,
        )
        model = ScriptedModel([ScriptedTurn(text="All done.")])

        with (
            patch.object(subagent_lifecycle.ChatRunRepository, "start", start_mock),
            patch.object(
                subagent_lifecycle.ChatRunRepository, "save_child_usage", AsyncMock()
            ),
            patch.object(
                subagent_lifecycle.ChatRunRepository, "finish_child", finish_mock
            ),
            patch.object(subagent_lifecycle, "_FINISH_INLINE_BACKOFF_SECONDS", 0.0),
        ):
            result = await run_subagent(
                _fake_ctx(deps),
                description="Transient retry",
                prompt="Say done",
                agent_type="analyst",
                agent_factory=_scripted_child_agent_factory,
                model_override=model,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "All done.")
        self.assertEqual(finish_mock.await_count, 2)
        self.assertFalse(is_child_run_active(result.run_id))

    async def test_persistent_finish_child_error_schedules_recovery_and_reports_failure(
        self,
    ) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        start_mock = AsyncMock()
        # 3 inline failures, then succeeds on 1st background recovery attempt.
        finish_mock = AsyncMock(
            side_effect=[
                RuntimeError("db down 1"),
                RuntimeError("db down 2"),
                RuntimeError("db down 3"),
                True,
            ]
        )
        deps = RunDeps(
            thread_id="c1",
            resource_id="u1",
            run_id="p1",
            event_queue=queue,
            persist_child_runs=True,
        )
        model = ScriptedModel([ScriptedTurn(text="Computed 42.")])

        with (
            patch.object(subagent_lifecycle.ChatRunRepository, "start", start_mock),
            patch.object(
                subagent_lifecycle.ChatRunRepository, "save_child_usage", AsyncMock()
            ),
            patch.object(
                subagent_lifecycle.ChatRunRepository, "finish_child", finish_mock
            ),
            patch.object(subagent_lifecycle, "_FINISH_INLINE_BACKOFF_SECONDS", 0.0),
            patch.object(subagent_lifecycle, "_FINISH_RECOVERY_BACKOFF_SECONDS", 0.01),
        ):
            result = await run_subagent(
                _fake_ctx(deps),
                description="Persistent db fail",
                prompt="Compute 42",
                agent_type="analyst",
                agent_factory=_scripted_child_agent_factory,
                model_override=model,
            )
            self.assertFalse(result.success)
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.stop_reason, "error")
            self.assertEqual(result.answer, "Computed 42.")
            # Remains marked active while background recovery task finishes.
            self.assertTrue(is_child_run_active(result.run_id))
            pending = list(subagent_lifecycle._pending_finalizations)
            self.assertEqual(len(pending), 1)
            await asyncio.gather(*pending)

        self.assertEqual(finish_mock.await_count, 4)
        self.assertEqual(finish_mock.await_args_list[-1].kwargs["status"], "failed")
        self.assertEqual(finish_mock.await_args_list[-1].kwargs["stop_reason"], "error")
        self.assertFalse(is_child_run_active(result.run_id))
        events = [json.loads(queue.get_nowait()) for _ in range(queue.qsize())]
        self.assertEqual(
            [e["data"]["status"] for e in events],
            ["running", "failed"],
        )

    async def test_cancellation_during_failure_retry_sleep_schedules_recovery(
        self,
    ) -> None:
        first_attempt_failed = asyncio.Event()
        start_mock = AsyncMock()
        finish_calls = 0

        async def _flaky_finish(*args: Any, **kwargs: Any) -> bool:
            nonlocal finish_calls
            finish_calls += 1
            if finish_calls == 1:
                first_attempt_failed.set()
                raise RuntimeError("db temporarily down")
            return True

        deps = RunDeps(
            thread_id="c1",
            resource_id="u1",
            run_id="p1",
            persist_child_runs=True,
        )
        model = ScriptedModel([ScriptedTurn(fault="provider 503")])

        with (
            patch.object(subagent_lifecycle.ChatRunRepository, "start", start_mock),
            patch.object(
                subagent_lifecycle.ChatRunRepository,
                "finish_child",
                side_effect=_flaky_finish,
            ),
            patch.object(subagent_lifecycle, "_FINISH_INLINE_BACKOFF_SECONDS", 5.0),
            patch.object(subagent_lifecycle, "_FINISH_RECOVERY_BACKOFF_SECONDS", 0.01),
        ):
            child_task = asyncio.create_task(
                run_subagent(
                    _fake_ctx(deps),
                    description="Cancel during retry sleep",
                    prompt="Trigger fault",
                    agent_type="analyst",
                    agent_factory=_scripted_child_agent_factory,
                    model_override=model,
                )
            )
            await asyncio.wait_for(first_attempt_failed.wait(), timeout=2)
            # Yield once so finish() enters its retry sleep, then cancel.
            await asyncio.sleep(0)
            child_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await child_task

            pending = list(subagent_lifecycle._pending_finalizations)
            self.assertEqual(len(pending), 1)
            await asyncio.gather(*pending)

        self.assertEqual(finish_calls, 2)
        self.assertEqual(subagent_lifecycle._active_child_run_ids, set())

    async def test_cancelled_child_emits_terminal_subagent_status_event(self) -> None:
        for with_abort, expected_status, expected_reason in (
            (True, "aborted", "user_abort"),
            (False, "interrupted", None),
        ):
            with self.subTest(with_abort=with_abort):
                started = asyncio.Event()
                blocker = asyncio.Event()
                queue: asyncio.Queue[str | None] = asyncio.Queue()
                abort = asyncio.Event()

                class _BlockingModel(ScriptedModel):
                    def __init__(
                        self,
                        turns: list[ScriptedTurn],
                        on_start: asyncio.Event,
                        gate: asyncio.Event,
                    ) -> None:
                        super().__init__(turns)
                        self._on_start = on_start
                        self._gate = gate

                    async def request(
                        self, messages, model_settings, model_request_parameters
                    ):
                        self._on_start.set()
                        await self._gate.wait()
                        return await super().request(
                            messages, model_settings, model_request_parameters
                        )

                deps = RunDeps(
                    thread_id="c1",
                    run_id="p1",
                    abort_event=abort,
                    event_queue=queue,
                )
                task = asyncio.create_task(
                    run_subagent(
                        _fake_ctx(deps),
                        description="Cancel me",
                        prompt="Wait",
                        agent_type="analyst",
                        agent_factory=_scripted_child_agent_factory,
                        model_override=_BlockingModel(
                            [ScriptedTurn(text="nope")], started, blocker
                        ),
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=2)
                if with_abort:
                    abort.set()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

                events = [json.loads(queue.get_nowait()) for _ in range(queue.qsize())]
                self.assertEqual(
                    [e["type"] for e in events], ["data-subagent", "data-subagent"]
                )
                self.assertEqual(events[0]["data"]["status"], "running")
                self.assertEqual(events[1]["data"]["status"], expected_status)
                self.assertEqual(events[1]["data"].get("stopReason"), expected_reason)


if __name__ == "__main__":
    unittest.main()
