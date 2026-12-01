"""Human-in-the-loop `question` tool.

Calling this tool pauses the run in `waiting_input` via pydantic-ai's
`CallDeferred` mechanism, stores a pending `question` `run_request`, streams
`data-question`, and notifies the user. When the user answers (through the
answers endpoint or by sending a normal chat message), the run resumes with
the user's answer as the tool result.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field
from pydantic_ai import CallDeferred

from src.tools.json_args import json_list_arg


class QuestionOption(BaseModel):
    """One selectable choice for a question."""

    label: str = Field(
        min_length=1,
        max_length=120,
        description="Concise display text for this choice (1-5 words).",
    )
    description: str | None = Field(
        default=None,
        max_length=300,
        description="Optional short explanation of this choice.",
    )


class QuestionItem(BaseModel):
    """One question in a `question` tool call."""

    question: str = Field(
        min_length=1,
        max_length=1000,
        description="The complete question to ask the user.",
    )
    header: str | None = Field(
        default=None,
        max_length=60,
        description="Optional short label or heading for the question.",
    )
    options: Annotated[list[QuestionOption], json_list_arg("options")] = Field(
        default_factory=list,
        description=(
            "Optional choices for the user to pick from. Omit or pass an empty "
            "list for an open-ended question. The user can always type a custom answer."
        ),
    )
    multiple: bool = Field(
        default=False,
        description="Set to true when the user may select more than one choice.",
    )


def question(
    questions: Annotated[
        list[QuestionItem],
        json_list_arg("questions"),
        Field(
            min_length=1,
            max_length=10,
            description=(
                "One or more questions to ask the user. All questions in a single "
                "call are shown and answered together."
            ),
        ),
    ],
) -> str:
    """Ask the user one or more clarifying questions and pause until they answer.

    Use this tool when key requirements, preferences, or decisions are ambiguous
    and you need input from the user before continuing. Each question may include
    optional choices (single or multi-select), and the user can always provide a
    free-text reply instead.
    """
    payload = {
        "questions": [item.model_dump(exclude_none=True) for item in questions]
    }
    raise CallDeferred(metadata={"kind": "question", "payload": payload})
