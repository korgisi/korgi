"""Pinned models, per-run limits, suite budget and regression thresholds of the
real-model eval suite. Everything here is a deliberate, reviewed choice: change
a model id or a threshold and the baseline has to be re-recorded. The judge's
own limits (output tokens, timeout) are in `evals/live/evaluators.py`."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from src.core.run_limits import RunLimits

EVAL_MODELS: tuple[str, ...] = ("deepseek/deepseek-v4.1-flash",)
# The judge shares the agent's model because the key available for evals only
# serves DeepSeek Flash. A judge that is the same model as the agent is a known
# bias; a separate judge should be used once a second model is allowed.
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash"
RETRIEVAL_EVAL_MODEL = EVAL_MODELS[0]
DEFAULT_REPETITIONS = 3

LIVE_LIMITS = RunLimits(
    max_steps=8,
    max_tokens=25_000,
    max_cost_usd=Decimal("0.05"),
    timeout_seconds=90.0,
    max_tool_failures=3,
)

DEFAULT_BUDGET_TOKENS = 500_000
DEFAULT_BUDGET_COST_USD = Decimal("1.00")
DEFAULT_BUDGET_SECONDS = 900.0


def validate_models(models: list[str], judge_model: str) -> None:
    """Reject any agent or judge model outside the pinned config, and any model
    listed twice (it would run every case twice and overwrite its own traces)."""
    duplicates = sorted({model for model in models if models.count(model) > 1})
    if duplicates:
        raise ValueError(f"duplicate eval model(s): {', '.join(duplicates)}")
    allowed_models = set(EVAL_MODELS)
    unknown = [model for model in models if model not in allowed_models]
    if unknown:
        raise ValueError(
            f"unconfigured eval model(s): {', '.join(unknown)} "
            f"(pinned: {', '.join(EVAL_MODELS)})"
        )
    if judge_model != JUDGE_MODEL:
        raise ValueError(
            f"unconfigured judge model: {judge_model!r} (pinned: {JUDGE_MODEL!r})"
        )


class SuiteBudget:
    """Spend caps for one suite run, counting the agent's and the judge's calls.
    Checked before every attempt, so the suite stops cleanly once a cap is
    reached and reports what it finished."""

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_BUDGET_TOKENS,
        max_cost_usd: Decimal = DEFAULT_BUDGET_COST_USD,
        max_seconds: float = DEFAULT_BUDGET_SECONDS,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.max_seconds = max_seconds
        self.spent_tokens = 0
        self.spent_cost_usd = Decimal(0)

    def record(self, *, tokens: int, cost_usd: Decimal) -> None:
        self.spent_tokens += tokens
        self.spent_cost_usd += cost_usd

    def exhausted_reason(self, elapsed_seconds: float) -> str | None:
        if elapsed_seconds >= self.max_seconds:
            return f"time budget of {self.max_seconds:g}s reached"
        if self.spent_tokens >= self.max_tokens:
            return f"token budget of {self.max_tokens} reached"
        if self.spent_cost_usd >= self.max_cost_usd:
            return f"cost budget of ${self.max_cost_usd} reached"
        return None


@dataclass(frozen=True)
class RegressionThresholds:
    """A change is reported as a warning only when it crosses the relative
    threshold and the absolute minimum, so noise on tiny numbers stays quiet."""

    assertion_pass_rate_drop: float = 0.05
    judge_score_drop: float = 0.1
    latency_p95_ratio: float = 1.5
    latency_p95_min_delta_ms: float = 500.0
    cost_ratio: float = 1.3
    cost_min_delta_usd: float = 0.001

    def to_json(self) -> dict[str, float]:
        return {
            "assertion_pass_rate_drop": self.assertion_pass_rate_drop,
            "judge_score_drop": self.judge_score_drop,
            "latency_p95_ratio": self.latency_p95_ratio,
            "latency_p95_min_delta_ms": self.latency_p95_min_delta_ms,
            "cost_ratio": self.cost_ratio,
            "cost_min_delta_usd": self.cost_min_delta_usd,
        }
