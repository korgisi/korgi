"""Turns tool exceptions into retry prompts the model can read, so a raising
tool never ends the run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition

MAX_ERROR_MESSAGE_CHARS = 500


@dataclass
class ToolErrorRepair(AbstractCapability[Any]):
    async def on_tool_execute_error(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        detail = str(error).strip()[:MAX_ERROR_MESSAGE_CHARS] or "no details"
        raise ModelRetry(
            f"Tool {call.tool_name!r} failed with {type(error).__name__}: {detail}. "
            "Fix the arguments and try again, use a different tool, "
            "or tell the user what went wrong."
        ) from error
