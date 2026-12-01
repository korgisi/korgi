"""Named points in the run loop where a fault injector can stop a run.

Production passes `NO_FAULTS`, whose checkpoints do nothing. Tests inject an
implementation that pauses or stops the run at one point, so crash and resume
scenarios hit the real loop at a known boundary instead of racing a timer.
"""

from __future__ import annotations

from typing import Protocol

MID_MODEL_STREAM = "mid_model_stream"
"""After the first text delta of a model response has been streamed."""

AFTER_TOOL_BEFORE_STORE = "after_tool_before_store"
"""After a tool call has executed, before its return is stored."""

AFTER_RESUME_COMMIT = "after_resume_commit"
"""After `ChatRunRepository.resume` committed `running`, before the resumed task starts."""

AFTER_ANSWER_COMMIT = "after_answer_commit"
"""After `ChatRunRepository.answer_waiting_request` committed `running`, before the resumed task starts."""


class FaultInjector(Protocol):
    async def checkpoint(self, point: str, run_id: str | None) -> None: ...


class NoFaults:
    async def checkpoint(self, point: str, run_id: str | None) -> None:
        return None


NO_FAULTS: FaultInjector = NoFaults()
