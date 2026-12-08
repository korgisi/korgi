"""
Usage records and generated files of a workflow run.

Each workflow step emits its own tool-call events and contributes one
per-call entry to `WorkflowDeps.usage_collector` via
`build_agent_call_usage`. We deliberately do NOT roll those entries up
into a single workflow-level total — aggregation was brittle across
multi-model runs (main workflow on one provider + the retrieval
sub-agent on another) and kept ending up wrong or stale. The UI and
any Grafana dashboard can sum the per-call list themselves if they
want a total.

Public helpers:

- `build_agent_call_usage` — JSON-safe record of one agent.run /
  agent.iter / agent.run_stream call (agent name, model, tokens,
   requests, tool calls, OpenRouter costUsd). Tools that only produce
   `costUsd` (no tokens) are fine.
- `extract_generated_files` — the `file` parts stored with the assistant
  message for the objects the run's tools wrote.

Usage and cost are stored on `chat_run` (`run_record.py`), never on
`message` rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.usage import RunUsage


def _sum_openrouter_cost_usd(messages: Sequence[ModelMessage] | None) -> float:
    """
    Sum OpenRouter USD costs from every ModelResponse in an agent call.

    OpenRouter surfaces per-completion cost on
    `ModelResponse.provider_details['cost']` (parsed by pydantic-ai's
    OpenRouterModel). Missing/None details or non-numeric values are
    treated as 0 so callers stay backward compatible when a provider
    does not report cost.
    """
    total = 0.0
    if not messages:
        return total
    for message in messages:
        if not isinstance(message, ModelResponse):
            continue
        details = message.provider_details
        if not details:
            continue
        cost = details.get("cost")
        if cost is None:
            continue
        try:
            total += float(cost)
        except (TypeError, ValueError):
            continue
    return total


def usage_totals(usage_entries: Sequence[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Sum `(input_tokens, output_tokens, cache_read, cache_write)` across calls."""
    input_t = 0
    output_t = 0
    cache_r = 0
    cache_w = 0
    for entry in usage_entries:
        tokens = entry.get("tokens") or {}
        input_t += int(tokens.get("input") or 0)
        output_t += int(tokens.get("output") or 0)
        cache_r += int(tokens.get("cacheRead") or 0)
        cache_w += int(tokens.get("cacheWrite") or 0)
    return input_t, output_t, cache_r, cache_w


def total_tokens(usage_entries: Sequence[dict[str, Any]]) -> int:
    """Total input + output tokens across a run's usage records."""
    input_t, output_t, _, _ = usage_totals(usage_entries)
    return input_t + output_t


@dataclass
class TurnTokenBudget:
    """Tracks in-flight turn tokens for `max_tokens` enforcement without mutating
    `usage_collector`.

    Because the provider re-bills prior conversation history on every step of a
    turn, counting raw `input_tokens` across multi-step runs would exhaust a
    per-turn `max_tokens` cap on historical context alone. We calibrate the
    prior-history baseline from the first main-loop model call's `input_tokens`
    (using the estimated share of prior history vs. current turn) and subtract
    up to that baseline from each main-loop call's `input_tokens`.
    """

    has_prior_history: bool = False
    history_share: float = 0.0
    history_baseline: int | None = None
    excluded_tokens: int = 0

    @classmethod
    def from_token_estimates(
        cls, prior_history_tokens: int, current_turn_tokens: int
    ) -> TurnTokenBudget:
        hist_est = max(0, prior_history_tokens)
        turn_est = max(0, current_turn_tokens)
        has_prior = hist_est > 0
        total_est = hist_est + turn_est
        share = (hist_est / total_est) if (has_prior and total_est > 0) else 0.0
        return cls(has_prior_history=has_prior, history_share=share)

    def seed_resumed_usage(
        self, usage_entries: Sequence[dict[str, Any]], usage_agent_name: str
    ) -> None:
        if not self.has_prior_history:
            return
        for entry in usage_entries:
            if entry.get("agent") != usage_agent_name:
                continue
            tokens = entry.get("tokens") or {}
            call_input = max(0, int(tokens.get("input") or 0))
            self.excluded_tokens += min(call_input, int(call_input * self.history_share))

    def record_step_response(self, input_tokens: int) -> None:
        if not self.has_prior_history:
            return
        clamped_in = max(0, input_tokens)
        if self.history_baseline is None:
            self.history_baseline = min(clamped_in, int(clamped_in * self.history_share))
        self.excluded_tokens += min(clamped_in, self.history_baseline)

    def reset_after_compaction(self) -> None:
        self.has_prior_history = False
        self.history_share = 0.0
        self.history_baseline = 0

    def recompute_preflight(
        self, prior_history_tokens: int, current_turn_tokens: int
    ) -> None:
        hist_est = max(0, prior_history_tokens)
        turn_est = max(0, current_turn_tokens)
        self.has_prior_history = hist_est > 0
        total_est = hist_est + turn_est
        self.history_share = (
            (hist_est / total_est) if (self.has_prior_history and total_est > 0) else 0.0
        )
        self.history_baseline = None

    def in_flight_tokens(self, usage_entries: Sequence[dict[str, Any]]) -> int:
        return max(0, total_tokens(usage_entries) - self.excluded_tokens)


def build_usage_delta_record(
    *,
    agent_name: str,
    model_name: str,
    before: tuple[int, int, int, int],
    after: RunUsage,
) -> dict[str, Any] | None:
    """Usage record for a step interrupted mid-stream (e.g. `UsageLimitExceeded`)."""
    delta_in = max(0, after.input_tokens - before[0])
    delta_out = max(0, after.output_tokens - before[1])
    if not (delta_in or delta_out):
        return None
    return {
        "agent": agent_name,
        "model": model_name,
        "tokens": {
            "input": delta_in,
            "output": delta_out,
            "total": delta_in + delta_out,
            "cacheRead": max(0, after.cache_read_tokens - before[2]),
            "cacheWrite": max(0, after.cache_write_tokens - before[3]),
        },
        "requests": 1,
        "toolCalls": 0,
        "costUsd": 0.0,
    }


def build_step_call_usage(
    *,
    agent_name: str,
    model_name: str,
    response: ModelResponse,
) -> dict:
    """JSON-safe usage record for a single model step (`ModelResponse`)."""
    usage = response.usage
    return {
        "agent": agent_name,
        "model": model_name,
        "tokens": {
            "input": usage.input_tokens,
            "output": usage.output_tokens,
            "total": usage.total_tokens,
            "cacheRead": usage.cache_read_tokens,
            "cacheWrite": usage.cache_write_tokens,
        },
        "requests": 1,
        "toolCalls": len(response.tool_calls),
        "costUsd": _sum_openrouter_cost_usd([response]),
    }


def build_agent_call_usage(
    *,
    agent_name: str,
    model_name: str,
    result: Any | None = None,
) -> dict:
    """
    JSON-safe record of one agent call, appended to
    `WorkflowDeps.usage_collector` after every `agent.run` /
    `agent.iter` / `agent.run_stream`.

    Keys are camelCase because the frontend consumes this directly; every
    value is a primitive so it survives `json.dumps` and Postgres JSONB
    round-trips unchanged. `model_name` is captured per call (not per
    workflow) so sub-agent runs using a different model — e.g. the
    retrieval sub-agent — are attributed correctly instead of being
    bucketed under the main workflow's model.

    When `result` (an AgentRunResult-like object with `new_messages()`)
    is provided, `costUsd` is the sum of OpenRouter
    `provider_details['cost']` across every ModelResponse in that call.
    Defaults to 0 when result/cost is absent; `run_record.run_cost_usd` sums
    it for the whole run.
    """
    messages = result.new_messages() if result is not None else None
    usage = result.usage() if result is not None else RunUsage()
    cost_usd = _sum_openrouter_cost_usd(messages)

    return {
        "agent": agent_name,
        "model": model_name,
        "tokens": {
            "input": usage.input_tokens,
            "output": usage.output_tokens,
            "total": usage.total_tokens,
            "cacheRead": usage.cache_read_tokens,
            "cacheWrite": usage.cache_write_tokens,
        },
        "requests": usage.requests,
        "toolCalls": usage.tool_calls,
        "costUsd": cost_usd,
    }


def extract_generated_files(tool_calls: list[dict]) -> list[dict]:
    """
    Derive the files a run produced: every successful tool output with an
    `s3_path`. Each becomes a UI `file` part whose `url` is the bare key
    (the app signs keys when rendering), stored with the assistant message.
    """
    files: list[dict] = []
    for tc in tool_calls or []:
        out = tc.get("output") or {}
        if not isinstance(out, dict) or not out.get("success") or not out.get("s3_path"):
            continue
        media = (
            out.get("mime_type")
            or out.get("content_type")
            or out.get("mediaType")
            or "application/octet-stream"
        )
        fname = out.get("filename") or "file"
        entry = {"url": out["s3_path"], "mediaType": media, "filename": fname}
        files.append(entry)
    return files
