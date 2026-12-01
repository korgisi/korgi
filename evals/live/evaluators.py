"""Hard outcome checks and the rubric judge of the live eval cases.

Checks assert required outcomes (which tools ran, what the answer says, what was
stored), never one exact tool sequence. Each is a typed evaluator, so the dataset
file names them and their arguments are validated when it loads."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic_ai.settings import ModelSettings
from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    LLMJudge,
)
from pydantic_evals.evaluators.common import OutputConfig

JUDGE_SCORE = "judge_score"
JUDGE_PASS = "judge_pass"
JUDGE_EVALUATOR = "Rubric"  # `EvaluatorFailure.name` of a judge that raised
# The judge is a reasoning model, and its hidden reasoning counts against
# `max_tokens`. A rubric that invites re-checking a calculation used up to ~3,100
# tokens, and a 512 cap failed half of those calls, so the cap is generous. A
# call is still bounded to well under a cent.
JUDGE_SETTINGS = ModelSettings(temperature=0.0, max_tokens=8192, timeout=90.0)

Ctx = EvaluatorContext  # inputs: LiveInput, output: LiveOutput, metadata: LiveMeta


def _now() -> datetime:
    return datetime.now(UTC)


def _missing(wanted: list[str], seen: list[str]) -> list[str]:
    return [item for item in wanted if item not in seen]


@dataclass
class RunEnded(Evaluator):
    """The run finished the way the case expects, without raising."""

    status: str = "completed"
    stop_reason: str = "end_turn"

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        out = ctx.output
        if out.error is not None:
            return EvaluationReason(False, f"run raised: {out.error}")
        ok = (out.status, out.stop_reason) == (self.status, self.stop_reason)
        return EvaluationReason(
            ok,
            f"status={out.status!r} stop_reason={out.stop_reason!r}, "
            f"expected {self.status!r}/{self.stop_reason!r}",
        )


@dataclass
class UsedTools(Evaluator):
    tools: list[str]

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        missing = _missing(self.tools, ctx.output.tool_calls)
        return EvaluationReason(
            not missing, f"not called: {missing}" if missing else ""
        )


@dataclass
class AvoidedTools(Evaluator):
    tools: list[str]

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        used = [tool for tool in self.tools if tool in ctx.output.tool_calls]
        return EvaluationReason(not used, f"called: {used}" if used else "")


@dataclass
class ToolCalledAtLeast(Evaluator):
    tool: str
    times: int

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        count = ctx.output.tool_calls.count(self.tool)
        return EvaluationReason(
            count >= self.times,
            f"{self.tool} called {count} time(s), expected at least {self.times}",
        )


@dataclass
class AnswerContains(Evaluator):
    values: list[str]

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        text = ctx.output.final_text.lower()
        # "140,238" counts as "140238", so formatting never fails a correct answer.
        plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        missing = [
            value
            for value in self.values
            if value.lower() not in text and value.lower() not in plain
        ]
        return EvaluationReason(not missing, f"missing: {missing}" if missing else "")


@dataclass
class AnswerAvoids(Evaluator):
    values: list[str]

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        text = ctx.output.final_text.lower()
        found = [value for value in self.values if value.lower() in text]
        return EvaluationReason(not found, f"found: {found}" if found else "")


@dataclass
class AnswerMatches(Evaluator):
    pattern: str

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        ok = re.search(self.pattern, ctx.output.final_text, re.IGNORECASE) is not None
        return EvaluationReason(ok, f"no match for /{self.pattern}/" if not ok else "")


@dataclass
class FollowUpScheduled(Evaluator):
    """`count` follow-ups were stored, and at least one runs `days_from_now` days
    after today at `hour:minute` on the case's local clock."""

    count: int = 1
    days_from_now: int | None = None
    hour: int | None = None
    minute: int = 0

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        jobs = ctx.output.scheduled_jobs
        if len(jobs) != self.count:
            return EvaluationReason(False, f"{len(jobs)} job(s), expected {self.count}")
        if self.hour is None:
            return EvaluationReason(True)
        zone = ZoneInfo(ctx.inputs.timezone)
        day = (_now().astimezone(zone) + timedelta(days=self.days_from_now or 0)).date()
        for job in jobs:
            when = datetime.fromisoformat(job["scheduled_for"]).astimezone(zone)
            if when.date() == day and (when.hour, when.minute) == (
                self.hour,
                self.minute,
            ):
                return EvaluationReason(True)
        return EvaluationReason(
            False, f"no job at {day} {self.hour:02d}:{self.minute:02d} {zone}"
        )


@dataclass
class AttachmentRead(Evaluator):
    path: str

    def evaluate(self, ctx: Ctx) -> EvaluationReason:
        return EvaluationReason(
            self.path in ctx.output.attachment_reads, f"{self.path} was not read"
        )


@dataclass(repr=False)
class Rubric(LLMJudge):
    """`LLMJudge` with the suite's fixed judge settings: it sees the input and the
    run's output, returns a 0-1 score and a pass/fail, and is capped in output
    tokens and time per call."""

    include_input: bool = True
    model_settings: ModelSettings | None = field(
        default_factory=lambda: ModelSettings(**JUDGE_SETTINGS)
    )
    score: OutputConfig | Literal[False] = field(
        default_factory=lambda: {"evaluation_name": JUDGE_SCORE, "include_reason": True}
    )
    assertion: OutputConfig | Literal[False] = field(
        default_factory=lambda: {"evaluation_name": JUDGE_PASS, "include_reason": True}
    )


CUSTOM_EVALUATORS = [
    RunEnded,
    UsedTools,
    AvoidedTools,
    ToolCalledAtLeast,
    AnswerContains,
    AnswerAvoids,
    AnswerMatches,
    FollowUpScheduled,
    AttachmentRead,
    Rubric,
]
