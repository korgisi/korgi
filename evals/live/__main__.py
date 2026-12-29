"""Command line for the real-model eval suite (Pydantic Evals under the hood).

    PYTHONPATH=. uv run python -m evals.live --output-dir DIR [--write-baseline]

Exit codes: 0 when the suite ran (baseline regressions are warnings only), 1
when the setup is wrong (no key, bad case files, unknown model arguments)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from pydantic_evals.reporting import EvaluationReportAdapter

from evals.live.config import (
    DEFAULT_BUDGET_COST_USD,
    DEFAULT_BUDGET_SECONDS,
    DEFAULT_BUDGET_TOKENS,
    DEFAULT_REPETITIONS,
    EVAL_MODELS,
    JUDGE_MODEL,
    RegressionThresholds,
    SuiteBudget,
    validate_models,
)
from evals.live.models import LiveDataset, load_dataset
from evals.live.report import (
    build_baseline,
    compare_to_baseline,
    is_complete,
    render_markdown,
    summarize,
)
from evals.live.runner import run_suite
from src.core.chat_model import openrouter_model
from src.core.openrouter import (
    OpenRouterClient,
    configure_openrouter,
    configure_openrouter_provider,
)

PACKAGE_DIR = Path(__file__).resolve().parents[2]
BASELINE_PATH = PACKAGE_DIR / "evals" / "baselines" / "real-model.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals.live", description=__doc__)
    parser.add_argument("--models", default=",".join(EVAL_MODELS))
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--case", default="", help="only cases whose id contains this")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_BUDGET_TOKENS)
    parser.add_argument("--max-cost-usd", type=Decimal, default=DEFAULT_BUDGET_COST_USD)
    parser.add_argument("--max-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=os.environ.get("GITHUB_STEP_SUMMARY"),
        help="where the Markdown report is appended (defaults to $GITHUB_STEP_SUMMARY)",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="record this run as the committed baseline (review the diff before committing)",
    )
    args = parser.parse_args(argv)
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    return args


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_text(path: Path, text: str) -> None:
    with path.open("a") as handle:
        handle.write(text)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_json(path: Path, data: object) -> None:
    write_text(path, json.dumps(data, indent="\t", ensure_ascii=False) + "\n")


async def main_async(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    full_suite = len(dataset.cases)
    if args.case:
        cases = [case for case in dataset.cases if args.case in case.name]
        if not cases:
            print(f"no live case matches {args.case!r}", file=sys.stderr)
            return 1
        dataset = LiveDataset(
            name=dataset.name, cases=cases, evaluators=dataset.evaluators
        )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print("no models given", file=sys.stderr)
        return 1
    validate_models(models, args.judge_model)
    if args.write_baseline:
        if len(dataset.cases) != full_suite:
            print(
                "refusing to record a baseline with --case filter; "
                "run the full suite to update the baseline",
                file=sys.stderr,
            )
            return 1
        if set(models) != set(EVAL_MODELS):
            print(
                "refusing to record a baseline with narrowed --models; "
                "run all pinned models to update the baseline",
                file=sys.stderr,
            )
            return 1

    budget = SuiteBudget(
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        max_seconds=args.max_seconds,
    )
    openrouter = OpenRouterClient(os.environ["OPENROUTER_API_KEY"])
    configure_openrouter(openrouter)
    configure_openrouter_provider(openrouter.provider)
    try:
        result = await run_suite(
            dataset,
            models=models,
            repetitions=args.repetitions,
            budget=budget,
            judge_model=openrouter_model(args.judge_model),
        )
    finally:
        configure_openrouter_provider(None)
        configure_openrouter(None)
        await openrouter.aclose()
    summary = summarize(result, dataset)
    baseline = None
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text())
    comparison = compare_to_baseline(summary, baseline, judge_model=args.judge_model)
    markdown = render_markdown(
        summary,
        comparison,
        models=models,
        judge_model=args.judge_model,
        reports=result.reports,
    )

    out = args.output_dir
    write_json(out / "results.json", summary)
    (out / "summary.md").write_text(markdown)
    for model, report in result.reports.items():
        raw = EvaluationReportAdapter.dump_json(report, indent=2).decode()
        name = model.replace("/", "_")
        await asyncio.to_thread(write_text, out / "reports" / f"{name}.json", raw)

    if args.summary_file:
        await asyncio.to_thread(append_text, Path(args.summary_file), markdown)
    print(markdown)
    for warning in comparison.warnings:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning title=Agent eval regression::{warning}")

    if args.write_baseline:
        if not is_complete(summary):
            print(
                "refusing to record a baseline from an incomplete or errored run",
                file=sys.stderr,
            )
            return 1
        recorded = build_baseline(
            summary,
            git_sha=git_sha(),
            recorded_at=datetime.now(UTC).isoformat(timespec="seconds"),
            judge_model=args.judge_model,
            repetitions=args.repetitions,
            thresholds=RegressionThresholds(),
        )
        write_json(args.baseline, recorded)
        print(f"baseline written to {args.baseline}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set; the live suite needs it", file=sys.stderr)
        return 1
    try:
        return asyncio.run(main_async(args))
    except ValueError as error:
        print(f"invalid eval setup: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
