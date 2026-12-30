"""Runs the live dataset against real models through the production step loop.

The agent is built from the production pieces (chat prompt, date instructions,
tool-error repair, the eval tools) without the skills capability, which no eval
case uses. The model is the only thing that differs from production, and it is
passed in per run so offline tests can use a scripted one. Pydantic Evals does
the repetitions, the evaluators and the reports; this module adds the task, the
spend cap and the metering of the judge."""

from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_evals import increment_eval_metric
from pydantic_evals.evaluators import LLMJudge
from pydantic_evals.reporting import EvaluationReport
from tenacity import stop_after_attempt, wait_fixed

from evals.live.config import LIVE_LIMITS, SuiteBudget
from evals.live.fakes import LiveFakes
from evals.live.models import LiveDataset, LiveInput, LiveOutput
from src.core.chat_model import openrouter_model
from src.core.run_limits import RunLimits
from src.deps import RunDeps
from src.tools.calculator import calculate
from src.tools.clock import get_current_datetime
from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.memory import memory
from src.tools.retrieve_attachment import retrieve_attachment
from src.tools.routines import routine
from src.tools.schedule_follow_up import schedule_follow_up
from src.workflow import prompts
from src.workflow.agents import (
    _context_instructions,
    _current_datetime_with_timezone_prompt,
)
from src.workflow.context import build_chat_instructions
from src.workflow.loop import run_step_loop
from src.workflow.payloads import total_tokens, usage_totals
from src.workflow.run_record import run_cost_usd
from src.workflow.state import WorkflowDeps
from src.workflow.tool_errors import ToolErrorRepair

EVAL_TOOLS = [
    calculate,
    get_current_datetime,
    schedule_follow_up,
    retrieve_attachment,
    memory,
    routine,
    generic_http_fetch,
]

ModelFactory = Callable[[str], Any]
Task = Callable[[LiveInput], Awaitable[LiveOutput]]

# A judge call can fail on a malformed structured answer, so evaluators are tried
# up to three times. The task is never retried: that would double-count its spend
# and distort its latency. Retried judge calls are metered like any other.
EVALUATOR_RETRY = {
    "stop": stop_after_attempt(3),
    "wait": wait_fixed(1),
    "reraise": True,
}


class BudgetExhausted(Exception):
    """Raised instead of starting a run once the suite budget is spent."""


class MeteredModel(WrapperModel):
    """Counts every response's tokens and provider cost against the suite
    budget. The judge goes through it, because `LLMJudge` does not report usage."""

    def __init__(self, wrapped: Any, budget: SuiteBudget) -> None:
        super().__init__(wrapped)
        self.budget = budget

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await super().request(
            messages, model_settings, model_request_parameters
        )
        cost = (response.provider_details or {}).get("cost") or 0
        self.budget.record(
            tokens=response.usage.total_tokens, cost_usd=Decimal(str(cost))
        )
        return response


@dataclass
class AttemptUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float


def build_agent() -> Agent[RunDeps]:
    agent: Agent[RunDeps] = Agent(
        name="chat",
        retries=3,
        output_retries=3,
        deps_type=RunDeps,
        tools=EVAL_TOOLS,
        capabilities=[ToolErrorRepair()],
        instructions=prompts.CHAT,
        model_settings=ModelSettings(parallel_tool_calls=True),
    )
    agent.instructions(_current_datetime_with_timezone_prompt)
    agent.instructions(_context_instructions)
    return agent


async def _noop_text(*_: Any) -> None:
    return None


def _output(result: Any, fakes: LiveFakes, error: str | None) -> LiveOutput:
    tool_calls: list[str] = []
    if result is not None:
        for message in result.messages:
            if isinstance(message, ModelResponse):
                tool_calls.extend(
                    part.tool_name
                    for part in message.parts
                    if isinstance(part, ToolCallPart)
                )
    return LiveOutput(
        status=result.status if result is not None else None,
        stop_reason=result.stop_reason if result is not None else None,
        final_text=result.output if result is not None else "",
        tool_calls=tool_calls,
        error=error,
        scheduled_jobs=list(fakes.state.scheduled_jobs),
        attachment_reads=list(fakes.state.attachment_reads),
    )


async def run_attempt(
    inputs: LiveInput,
    agent: Agent[RunDeps],
    model: Any,
    *,
    model_name: str,
    limits: RunLimits = LIVE_LIMITS,
) -> tuple[LiveOutput, AttemptUsage]:
    """One run of the step loop on `model`. A run that raises is returned with
    `error` set, so it is scored and counted instead of dropped."""
    run_id = f"eval-{uuid.uuid4().hex[:8]}"
    context_instructions = (
        build_chat_instructions(memories=inputs.fixtures.memories)
        if inputs.fixtures.memories
        else ""
    )
    result = None
    error: str | None = None
    with LiveFakes(inputs.fixtures) as fakes, agent.override(model=model):
        deps = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id=run_id,
            resource_id="eval-user",
            bot_id=inputs.fixtures.bot_id,
            prompt=inputs.prompt,
            context_instructions=context_instructions,
            final_text_collector=[],
            tool_calls_collector={},
            timezone=inputs.timezone,
            run_id=run_id,
            limits=limits,
            toolsets=fakes.mcp_toolsets,
        )
        try:
            result = await run_step_loop(
                deps,
                agent_factory=lambda: agent,
                prompt=deps.prompt,
                usage_agent_name="chat",
                usage_model_name=model_name,
                on_text_start=_noop_text,
                on_text_delta=_noop_text,
                on_text_end=_noop_text,
            )
        except Exception as exc:  # noqa: BLE001 - one failing run is scored, the suite goes on
            error = f"{type(exc).__name__}: {exc}"
        output = _output(result, fakes, error)

    input_tokens, output_tokens, _, _ = usage_totals(deps.usage_collector)
    usage = AttemptUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens(deps.usage_collector),
        cost_usd=float(run_cost_usd(deps.usage_collector)),
    )
    return output, usage


def make_task(
    agent: Agent[RunDeps],
    model_factory: ModelFactory,
    *,
    model_name: str,
    budget: SuiteBudget,
    started: float,
    limits: RunLimits = LIVE_LIMITS,
    clock: Callable[[], float] = time.perf_counter,
) -> Task:
    """The task Pydantic Evals runs for each case repetition. It refuses to start
    once the budget is spent and records the run's usage as case metrics."""

    async def task(inputs: LiveInput) -> LiveOutput:
        reason = budget.exhausted_reason(clock() - started)
        if reason is not None:
            raise BudgetExhausted(reason)
        output, usage = await run_attempt(
            inputs,
            agent,
            model_factory(model_name),
            model_name=model_name,
            limits=limits,
        )
        budget.record(tokens=usage.total_tokens, cost_usd=Decimal(str(usage.cost_usd)))
        increment_eval_metric("input_tokens", usage.input_tokens)
        increment_eval_metric("output_tokens", usage.output_tokens)
        increment_eval_metric("total_tokens", usage.total_tokens)
        increment_eval_metric("cost_usd", usage.cost_usd)
        return output

    return task


def with_judge_model(dataset: LiveDataset, judge_model: Any) -> LiveDataset:
    """A copy of `dataset` whose `LLMJudge` evaluators use `judge_model`."""

    def bind(evaluators: Any) -> tuple[Any, ...]:
        return tuple(
            dataclasses.replace(ev, model=judge_model)
            if isinstance(ev, LLMJudge)
            else ev
            for ev in evaluators
        )

    return LiveDataset(
        name=dataset.name,
        cases=[
            dataclasses.replace(case, evaluators=bind(case.evaluators))
            for case in dataset.cases
        ],
        evaluators=list(bind(dataset.evaluators)),
    )


@dataclass
class SuiteResult:
    reports: dict[str, EvaluationReport]
    planned_attempts: int
    elapsed_seconds: float
    spent_tokens: int
    spent_cost_usd: float
    budget_stop_reason: str | None


async def run_suite(
    dataset: LiveDataset,
    *,
    models: list[str],
    repetitions: int,
    budget: SuiteBudget,
    judge_model: Any | None = None,
    model_factory: ModelFactory = openrouter_model,
    limits: RunLimits = LIVE_LIMITS,
    clock: Callable[[], float] = time.perf_counter,
) -> SuiteResult:
    """Run every case on every model `repetitions` times, one run at a time. The
    judge is metered against the same budget. Runs stop starting once a cap is
    reached, and the attempts that finished are kept.

    Runs are never concurrent: the fakes patch module attributes, so overlapping
    runs would see each other's fixtures or restore the real services mid-run.
    Serial runs also keep latency clean and the spend cap exact."""
    if judge_model is not None:
        dataset = with_judge_model(dataset, MeteredModel(judge_model, budget))
    agent = build_agent()
    started = clock()
    reports: dict[str, EvaluationReport] = {}
    for model_id in models:
        task = make_task(
            agent,
            model_factory,
            model_name=model_id,
            budget=budget,
            started=started,
            limits=limits,
            clock=clock,
        )
        reports[model_id] = await dataset.evaluate(
            task,
            name=model_id,
            repeat=repetitions,
            max_concurrency=1,
            retry_evaluators=EVALUATOR_RETRY,
            progress=False,
            metadata={"model": model_id, "repetitions": repetitions},
        )
    elapsed = clock() - started
    return SuiteResult(
        reports=reports,
        planned_attempts=len(models) * len(dataset.cases) * repetitions,
        elapsed_seconds=round(elapsed, 3),
        spent_tokens=budget.spent_tokens,
        spent_cost_usd=float(budget.spent_cost_usd),
        budget_stop_reason=budget.exhausted_reason(elapsed),
    )
