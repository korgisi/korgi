"""Summarizes Pydantic Evals reports for the baseline: per-case and per-model
pass rate, judge score, latency percentiles, tokens and cost, then compares them
with the committed baseline and renders the job summary. Pure functions, so the
comparison rules are unit-tested without any model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from pydantic_evals.reporting import EvaluationReport, ReportCase, ReportCaseFailure

from evals.live.config import RegressionThresholds
from evals.live.evaluators import JUDGE_EVALUATOR, JUDGE_PASS, JUDGE_SCORE
from evals.live.models import LiveDataset
from evals.live.runner import SuiteResult

BASELINE_SCHEMA_VERSION = 1


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Linear-interpolated percentile (0-100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _hard_pass(run: ReportCase) -> bool:
    """All hard assertions held. An evaluator that raised adds no assertion, so
    it counts as a failure here, except the judge, which is scored separately."""
    if any(f.name != JUDGE_EVALUATOR for f in run.evaluator_failures):
        return False
    return all(
        result.value for name, result in run.assertions.items() if name != JUDGE_PASS
    )


def _metrics(
    runs: list[ReportCase],
    failures: list[ReportCaseFailure],
    version: int | None = None,
) -> dict[str, Any]:
    """Metrics of one set of attempts. A run that crashed before it was scored
    counts as a failed attempt."""
    attempts = len(runs) + len(failures)
    scores = [r.scores[JUDGE_SCORE].value for r in runs if JUDGE_SCORE in r.scores]
    judged = [
        r.assertions[JUDGE_PASS].value for r in runs if JUDGE_PASS in r.assertions
    ]
    latencies = [r.task_duration * 1000 for r in runs]
    tokens = [r.metrics.get("total_tokens", 0) for r in runs]
    costs = [r.metrics.get("cost_usd", 0.0) for r in runs]
    metrics: dict[str, Any] = {
        "repetitions_run": attempts,
        "assertion_pass_rate": _round(
            sum(_hard_pass(r) for r in runs) / attempts if attempts else None
        ),
        "judge_mean_score": _round(mean(scores)) if scores else None,
        "judge_pass_rate": _round(sum(judged) / len(judged)) if judged else None,
        "latency_p50_ms": _round(percentile(latencies, 50), 1),
        "latency_p95_ms": _round(percentile(latencies, 95), 1),
        "mean_tokens": _round(mean(tokens), 1) if tokens else None,
        "total_tokens": int(sum(tokens)),
        "mean_cost_usd": _round(mean(costs), 6) if costs else None,
        "total_cost_usd": _round(sum(costs), 6),
        "failed_attempts": len(failures),
        "evaluator_failures": sum(len(r.evaluator_failures) for r in runs),
    }
    if version is not None:
        metrics = {"version": version, **metrics}
    return metrics


def _group(
    report: EvaluationReport,
) -> dict[str, tuple[list[ReportCase], list[ReportCaseFailure]]]:
    """Runs and failures per case, repetitions together."""
    groups: dict[str, tuple[list[ReportCase], list[ReportCaseFailure]]] = {}
    for run in report.cases:
        groups.setdefault(run.source_case_name or run.name, ([], []))[0].append(run)
    for failure in report.failures:
        key = failure.source_case_name or failure.name
        groups.setdefault(key, ([], []))[1].append(failure)
    return groups


def summarize(result: SuiteResult, dataset: LiveDataset) -> dict[str, Any]:
    """Per-model and per-case metrics for one suite run."""
    versions = {case.name: case.metadata.version for case in dataset.cases}
    models: dict[str, Any] = {}
    completed = failed = evaluator_failures = 0
    for model, report in result.reports.items():
        groups = _group(report)
        cases = {
            name: _metrics(*groups[name], version)
            for name, version in versions.items()
            if name in groups
        }
        models[model] = {
            "summary": _metrics(report.cases, report.failures)
            if report.cases or report.failures
            else {},
            "cases": cases,
        }
        completed += len(report.cases)
        failed += len(report.failures)
        evaluator_failures += sum(len(r.evaluator_failures) for r in report.cases)
    return {
        "models": models,
        "totals": {
            "planned_attempts": result.planned_attempts,
            "completed_attempts": completed,
            "failed_attempts": failed,
            "evaluator_failures": evaluator_failures,
            "elapsed_seconds": result.elapsed_seconds,
            "spent_tokens": result.spent_tokens,
            "spent_cost_usd": round(result.spent_cost_usd, 6),
            "budget_stop_reason": result.budget_stop_reason,
        },
    }


def is_complete(summary: dict[str, Any]) -> bool:
    """True when every planned attempt ran and was scored: nothing stopped by the
    budget, crashed or lost an evaluator. Only such a run may become the baseline."""
    totals = summary["totals"]
    return (
        totals["budget_stop_reason"] is None
        and totals["failed_attempts"] == 0
        and totals["evaluator_failures"] == 0
        and totals["completed_attempts"] == totals["planned_attempts"]
    )


def build_baseline(
    summary: dict[str, Any],
    *,
    git_sha: str,
    recorded_at: str,
    judge_model: str,
    repetitions: int,
    thresholds: RegressionThresholds,
) -> dict[str, Any]:
    keys = (
        "version",
        "assertion_pass_rate",
        "judge_mean_score",
        "latency_p50_ms",
        "latency_p95_ms",
        "mean_tokens",
        "mean_cost_usd",
    )
    models = {
        model: {
            "summary": data["summary"],
            "cases": {
                name: {key: metrics[key] for key in keys}
                for name, metrics in data["cases"].items()
            },
        }
        for model, data in summary["models"].items()
    }
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "recorded_at": recorded_at,
        "git_sha": git_sha,
        "judge_model": judge_model,
        "repetitions": repetitions,
        "thresholds": thresholds.to_json(),
        "models": models,
    }


@dataclass
class Comparison:
    baseline_found: bool
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _compare_metrics(
    label: str,
    current: dict[str, Any],
    recorded: dict[str, Any],
    thresholds: RegressionThresholds,
    warnings: list[str],
) -> None:
    now_rate, base_rate = (
        current.get("assertion_pass_rate"),
        recorded.get("assertion_pass_rate"),
    )
    if (
        now_rate is not None
        and base_rate is not None
        and base_rate - now_rate > thresholds.assertion_pass_rate_drop
    ):
        warnings.append(
            f"{label}: assertion pass rate fell from {base_rate:.0%} to {now_rate:.0%}"
        )
    now_score, base_score = (
        current.get("judge_mean_score"),
        recorded.get("judge_mean_score"),
    )
    if (
        now_score is not None
        and base_score is not None
        and base_score - now_score > thresholds.judge_score_drop
    ):
        warnings.append(f"{label}: judge score fell from {base_score} to {now_score}")
    now_p95, base_p95 = current.get("latency_p95_ms"), recorded.get("latency_p95_ms")
    if now_p95 and base_p95:
        slower = now_p95 - base_p95 > thresholds.latency_p95_min_delta_ms
        if slower and now_p95 / base_p95 > thresholds.latency_p95_ratio:
            warnings.append(
                f"{label}: p95 latency rose from {base_p95:.0f} ms to {now_p95:.0f} ms"
            )
    now_cost, base_cost = current.get("mean_cost_usd"), recorded.get("mean_cost_usd")
    if now_cost and base_cost:
        dearer = now_cost - base_cost > thresholds.cost_min_delta_usd
        if dearer and now_cost / base_cost > thresholds.cost_ratio:
            warnings.append(f"{label}: mean cost rose from ${base_cost} to ${now_cost}")


def compare_to_baseline(
    summary: dict[str, Any], baseline: dict[str, Any] | None, *, judge_model: str
) -> Comparison:
    if baseline is None:
        return Comparison(
            baseline_found=False,
            notes=["No committed baseline; nothing to compare against."],
        )
    thresholds = RegressionThresholds(**baseline["thresholds"])
    result = Comparison(baseline_found=True)
    if baseline.get("judge_model") != judge_model:
        result.warnings.append(
            f"judge model changed from {baseline.get('judge_model')} to {judge_model}; "
            "scores are not comparable"
        )
    for model, data in summary["models"].items():
        recorded_model = baseline["models"].get(model)
        if recorded_model is None:
            result.notes.append(f"{model} has no baseline yet")
            continue
        current_cases = data["cases"]
        recorded_cases = recorded_model["cases"]
        same_population = set(current_cases) == set(recorded_cases) and all(
            current_cases[cid]["version"] == recorded_cases[cid]["version"]
            for cid in current_cases
        )
        if data["summary"] and same_population:
            _compare_metrics(
                f"{model} (all cases)",
                data["summary"],
                recorded_model["summary"],
                thresholds,
                result.warnings,
            )
        elif data["summary"] and recorded_cases:
            result.notes.append(
                f"{model} (all cases): skipped summary comparison "
                "(case set or versions differ from baseline)"
            )
        for case_id, metrics in current_cases.items():
            recorded = recorded_cases.get(case_id)
            label = f"{model} / {case_id}"
            if recorded is None:
                result.notes.append(f"{label} has no baseline yet")
                continue
            if recorded["version"] != metrics["version"]:
                result.warnings.append(
                    f"{label}: case version changed from v{recorded['version']} "
                    f"to v{metrics['version']}; re-record the baseline"
                )
                continue
            _compare_metrics(label, metrics, recorded, thresholds, result.warnings)
    return result


def render_markdown(
    summary: dict[str, Any],
    comparison: Comparison,
    *,
    models: list[str],
    judge_model: str,
    reports: dict[str, EvaluationReport] | None = None,
) -> str:
    totals = summary["totals"]
    lines = [
        "## Agent evals (real models)",
        "",
        f"Judge: `{judge_model}`. Models: {', '.join(f'`{m}`' for m in models)}.",
        (
            f"Attempts: {totals['completed_attempts']} of {totals['planned_attempts']} planned"
            f" ({totals['failed_attempts']} crashed, {totals['evaluator_failures']} evaluator failures). "
            f"Spend: {totals['spent_tokens']} tokens, ${totals['spent_cost_usd']:.4f}. "
            f"Wall time: {totals['elapsed_seconds']:.0f}s."
        ),
    ]
    if totals["budget_stop_reason"]:
        lines.append(f"**Stopped early: {totals['budget_stop_reason']}.**")
    lines += ["", "### Baseline comparison"]
    if comparison.warnings:
        lines += [f"- ⚠️ {warning}" for warning in comparison.warnings]
    elif comparison.baseline_found:
        lines.append("No regressions against the baseline.")
    lines += [f"- {note}" for note in comparison.notes]
    lines += [
        "",
        "### Per model",
        "",
        "| Model | Assert pass | Judge avg | p50 ms | p95 ms | Tokens | Cost USD |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, data in summary["models"].items():
        s = data["summary"]
        if not s:
            lines.append(f"| `{model}` | not run | | | | | |")
            continue
        lines.append(
            f"| `{model}` | {_pct(s['assertion_pass_rate'])} | {_fmt(s['judge_mean_score'])} "
            f"| {_fmt(s['latency_p50_ms'], 0)} | {_fmt(s['latency_p95_ms'], 0)} "
            f"| {s['total_tokens']} | {_fmt(s['total_cost_usd'], 4)} |"
        )
    lines += [
        "",
        "### Per case",
        "",
        "| Model | Case | Ver | Assert pass | Judge avg | p50 ms | p95 ms | Mean cost USD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, data in summary["models"].items():
        for case_id, m in data["cases"].items():
            lines.append(
                f"| `{model}` | `{case_id}` | {m['version']} | {_pct(m['assertion_pass_rate'])} "
                f"| {_fmt(m['judge_mean_score'])} | {_fmt(m['latency_p50_ms'], 0)} "
                f"| {_fmt(m['latency_p95_ms'], 0)} | {_fmt(m['mean_cost_usd'], 6)} |"
            )
    for model, report in (reports or {}).items():
        lines += [
            "",
            f"<details><summary>Pydantic Evals report: {model}</summary>",
            "",
            "```",
            report.render(include_reasons=True, width=140),
            "```",
            "",
            "</details>",
        ]
    return "\n".join(lines) + "\n"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"
