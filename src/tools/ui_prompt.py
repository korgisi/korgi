"""Interactive `openui-lang` prompt tool (`ui_prompt`).

Pauses the run in `waiting_input` via `CallDeferred` with an `openui-lang` form
or decision block (`Choice`, `Input`, `DateInput`, `Slider`, `Button`), storing
a `question` `run_request` whose payload carries `ui`. Hidden automatically when
the client has not advertised `openui-v1`.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field
from pydantic_ai import CallDeferred, ModelRetry

from src.core.openui import OpenUIParseError, validate_openui_program


def ui_prompt(
    prompt: Annotated[
        str,
        Field(
            min_length=1,
            max_length=500,
            description=(
                "Short plain-text title or question summarizing what you need from "
                "the user (also used as the push notification preview)."
            ),
        ),
    ],
    ui: Annotated[
        str,
        Field(
            min_length=1,
            max_length=20_000,
            description=(
                "Valid `openui-lang` v1 program rooted at `root = Stack([...])` (no "
                "markdown fences) containing at least one interactive component "
                "(`Choice`, `Input`, `DateInput`, `Slider`, or `Button`)."
            ),
        ),
    ],
) -> str:
    """Present a rich interactive `openui-lang` form or decision card and pause until the user submits it.

    Prefer `ui_prompt` over `question` when the user benefits from structured
    controls such as sliders, date pickers, multi-field forms, or contextual
    visual cards paired with inputs/buttons. For a quick single choice or free-text
    clarification, `question` remains simpler.
    """
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ModelRetry("`prompt` must be a non-empty summary string.")
    try:
        program = validate_openui_program(ui, require_interactive=True)
    except OpenUIParseError as exc:
        raise ModelRetry(f"Invalid `openui-lang` in `ui_prompt`: {exc}") from exc

    raise CallDeferred(
        metadata={
            "kind": "question",
            "payload": {
                "prompt": cleaned_prompt,
                "ui": program.source,
            },
        }
    )
