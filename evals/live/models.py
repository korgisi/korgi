"""Typed inputs, outputs and fixtures of the live eval cases.

Every model forbids unknown keys, so a typo in the dataset file fails when the
dataset loads instead of silently checking nothing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_evals import Dataset

from evals.live import evaluators

DATASET_PATH = Path(__file__).resolve().parent / "dataset.yaml"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class McpToolFixture(Strict):
    name: str
    description: str = ""
    read_only: bool = True
    result: Any = ""


class McpServerFixture(Strict):
    slug: str
    instructions: str | None = None
    tools: list[McpToolFixture] = Field(default_factory=list)


class Fixtures(Strict):
    attachments: dict[str, str] = Field(default_factory=dict)
    attachment_fail_calls: list[int] = Field(
        default_factory=list, description="1-based attachment storage reads that raise"
    )
    memories: list[dict[str, str]] = Field(default_factory=list)
    mcp_servers: list[McpServerFixture] = Field(default_factory=list)
    bot_id: str | None = None
    http_responses: dict[str, str] = Field(default_factory=dict)


class LiveInput(Strict):
    prompt: str
    timezone: str = "UTC"
    fixtures: Fixtures = Field(default_factory=Fixtures)


class LiveMeta(Strict):
    version: int
    description: str = ""


@dataclass
class LiveOutput:
    """What one run did, as seen from outside the step loop."""

    status: str | None
    stop_reason: str | None
    final_text: str
    tool_calls: list[str] = field(default_factory=list)
    error: str | None = None
    scheduled_jobs: list[dict[str, Any]] = field(default_factory=list)
    attachment_reads: list[str] = field(default_factory=list)


LiveDataset = Dataset[LiveInput, LiveOutput, LiveMeta]


def load_dataset(path: Path = DATASET_PATH) -> LiveDataset:
    """Load and validate the dataset; any problem is one `ValueError`."""
    try:
        dataset = LiveDataset.from_file(
            path, custom_evaluator_types=evaluators.CUSTOM_EVALUATORS
        )
    except ExceptionGroup as group:
        problems = "; ".join(str(error) for error in group.exceptions)
        raise ValueError(f"invalid live dataset {path.name}: {problems}") from group
    names = [case.name for case in dataset.cases]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate live case names: {duplicates}")
    return dataset
