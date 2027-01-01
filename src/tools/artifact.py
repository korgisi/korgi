"""Versioned artifact tools (`artifact_create`, `artifact_update`, `artifact_read`).

Bots build and iteratively refine standalone deliverables (`html`, `svg`,
`markdown`, `mermaid`, `code`) stored directly in Postgres (`artifact` /
`artifact_version`). Every create or update persists a new immutable version,
streams a `data-artifact` part (`id: "artifact:<id>"`) for live in-place UI
reconciliation, and records the part on `ctx.deps.data_parts_collector` so
reloaded chats and bookmarks preserve the card tied to that turn's version.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelRequest, ToolReturnPart

from src.core.untrusted import frame_reversible_untrusted_text
from src.deps import RunDeps
from src.domain.artifact import (
    ARTIFACT_LANGUAGE_MAX_LENGTH,
    ARTIFACT_MAX_EDITS_PER_CALL,
    ARTIFACT_SUMMARY_MAX_LENGTH,
    ARTIFACT_TITLE_MAX_LENGTH,
    ArtifactEdit,
    ArtifactKind,
    ArtifactPatchError,
    ArtifactRepository,
    ArtifactValidationError,
)
from src.tools.idempotency import tool_idempotency_key
from src.tools.json_args import json_list_arg
from src.workflow.events import artifact_data_part, emit_artifact, record_data_part

logger = logging.getLogger(__name__)


class ArtifactEditInput(BaseModel):
    """One exact search-and-replace patch against an artifact's current content."""

    old_string: str = Field(
        description=(
            "Exact, unique substring from the artifact's current content to replace. "
            "Include enough surrounding lines so it matches exactly once."
        )
    )
    new_string: str = Field(
        description="Replacement text for `old_string` (may be empty to delete)."
    )


class ArtifactMutationSuccess(BaseModel):
    """Result of creating or updating an artifact version."""

    success: Literal[True] = True
    artifact_id: str
    version: int
    title: str
    kind: ArtifactKind
    language: str | None = None
    summary: str | None = None


class ArtifactReadSuccess(BaseModel):
    """Full artifact source and metadata at the requested version."""

    success: Literal[True] = True
    artifact_id: str
    title: str
    kind: ArtifactKind
    language: str | None = None
    version: int
    latest_version: int
    summary: str | None = None
    bot_id: str | None = None
    bot_name: str | None = None
    content: str


class ArtifactError(BaseModel):
    """Structured error returned when validating, patching, reading, or saving fails."""

    success: Literal[False] = False
    error: str
    message: str


async def _publish_artifact_event(
    ctx: RunContext[RunDeps],
    *,
    artifact_id: str,
    title: str,
    kind: str,
    version: int,
    language: str | None,
    summary: str | None,
    bot_id: str | None,
    bot_name: str | None,
) -> None:
    resolved_bot_name = bot_name or ctx.deps.bot_name
    part = artifact_data_part(
        artifact_id=artifact_id,
        title=title,
        kind=kind,
        version=version,
        language=language,
        summary=summary,
        bot_id=bot_id,
        bot_name=resolved_bot_name,
    )
    record_data_part(ctx.deps.data_parts_collector, part)
    queue = ctx.deps.stream_event_queue or ctx.deps.event_queue
    if queue is not None:
        await emit_artifact(
            queue,
            artifact_id=artifact_id,
            title=title,
            kind=kind,
            version=version,
            language=language,
            summary=summary,
            bot_id=bot_id,
            bot_name=resolved_bot_name,
        )


async def artifact_create(
    ctx: RunContext[RunDeps],
    title: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=ARTIFACT_TITLE_MAX_LENGTH
        ),
        Field(description="Short, descriptive title for the artifact."),
    ],
    kind: Annotated[
        ArtifactKind,
        Field(
            description=(
                "Artifact format: `html` (standalone interactive page/mini-app), "
                "`svg` (vector graphic), `markdown` (long-form document), "
                "`mermaid` (diagram), or `code` (reusable script/module)."
            )
        ),
    ],
    content: Annotated[
        str,
        Field(description="Full UTF-8 source content of v1 (up to 500,000 characters)."),
    ],
    language: Annotated[
        str | None,
        StringConstraints(strip_whitespace=True, max_length=ARTIFACT_LANGUAGE_MAX_LENGTH),
        Field(
            default=None,
            description="Programming language identifier when `kind` is `code` (e.g. `python`, `swift`, `typescript`).",
        ),
    ] = None,
    summary: Annotated[
        str | None,
        StringConstraints(strip_whitespace=True, max_length=ARTIFACT_SUMMARY_MAX_LENGTH),
        Field(
            default=None,
            description="Optional concise summary of this initial version.",
        ),
    ] = None,
) -> ArtifactMutationSuccess | ArtifactError:
    """Create a new standalone versioned artifact (v1) in the current chat.

    Use this for standalone deliverables that belong in a dedicated preview/code
    canvas (interactive HTML/JS mini-apps, SVGs, Mermaid diagrams, long-form
    Markdown documents, or reusable code files). For compact inline charts,
    tables, stats, or forms inside a reply, use `openui-lang` instead.
    """
    user_id = (ctx.deps.resource_id or "").strip()
    if not user_id:
        return ArtifactError(error="missing_user_id", message="Missing user id.")
    chat_id = (ctx.deps.thread_id or "").strip()
    if not chat_id:
        return ArtifactError(error="missing_chat_id", message="Missing chat id.")

    idem_key = tool_idempotency_key("artifact_create", ctx.deps.run_id, ctx.tool_call_id)
    try:
        record = await ArtifactRepository.create(
            user_id=user_id,
            chat_id=chat_id,
            title=title,
            kind=kind,
            content=content,
            language=language,
            summary=summary,
            bot_id=ctx.deps.bot_id,
            run_id=ctx.deps.run_id,
            idempotency_key=idem_key,
            incognito=bool(ctx.deps.incognito),
        )
    except ArtifactValidationError as exc:
        return ArtifactError(error=exc.error, message=exc.message)
    except LookupError as exc:
        return ArtifactError(error="chat_not_found", message=str(exc))
    except Exception:
        logger.exception("[artifact_create] failed chat_id=%s", chat_id)
        return ArtifactError(
            error="artifact_save_failed",
            message="Failed to create the artifact.",
        )

    await _publish_artifact_event(
        ctx,
        artifact_id=record.artifact_id,
        title=record.title,
        kind=record.kind,
        version=record.version,
        language=record.language,
        summary=record.summary,
        bot_id=record.bot_id,
        bot_name=record.bot_name,
    )
    return ArtifactMutationSuccess(
        artifact_id=record.artifact_id,
        version=record.version,
        title=record.title,
        kind=record.kind,  # type: ignore[arg-type]
        language=record.language,
        summary=record.summary,
    )


def _artifact_was_read_in_context(ctx: RunContext[RunDeps], artifact_id: str) -> bool:
    """Whether `artifact_read` returned framed content for `artifact_id` in the
    current model context window (including prior turns in history)."""
    messages = getattr(ctx, "messages", None)
    if not messages:
        return False
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if not isinstance(part, ToolReturnPart) or part.tool_name != "artifact_read":
                continue
            content = part.content
            if getattr(content, "artifact_id", None) == artifact_id:
                return True
            if isinstance(content, dict) and content.get("artifact_id") == artifact_id:
                return True
            if isinstance(content, str) and f'"artifact_id":"{artifact_id}"' in content.replace(" ", ""):
                return True
    return False


async def artifact_update(
    ctx: RunContext[RunDeps],
    artifact_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=120),
        Field(description="Id of the existing artifact to update."),
    ],
    summary: Annotated[
        str | None,
        StringConstraints(strip_whitespace=True, max_length=ARTIFACT_SUMMARY_MAX_LENGTH),
        Field(
            default=None,
            description="Brief description of what changed in this new version.",
        ),
    ] = None,
    edits: Annotated[
        list[ArtifactEditInput] | None,
        json_list_arg("edits", "patches"),
        Field(
            default=None,
            max_length=ARTIFACT_MAX_EDITS_PER_CALL,
            description=(
                "Preferred for incremental updates: ordered list of exact "
                "`{ old_string, new_string }` patches applied atomically to the "
                "latest version. Each `old_string` must match uniquely."
            ),
        ),
    ] = None,
    content: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Full replacement UTF-8 source when rewriting the entire artifact. "
                "Do not pass both `edits` and `content`."
            ),
        ),
    ] = None,
    title: Annotated[
        str | None,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=ARTIFACT_TITLE_MAX_LENGTH
        ),
        Field(default=None, description="Optional updated title for the artifact."),
    ] = None,
) -> ArtifactMutationSuccess | ArtifactError:
    """Create a new version `v(N+1)` of an existing artifact.

    Prefer surgical `edits` patches over full `content` replacement for small or
    targeted refinements so you don't regenerate the entire file. If a patch
    anchor fails to match uniquely, call `artifact_read` to inspect the exact
    source and retry with a unique anchor.
    """
    user_id = (ctx.deps.resource_id or "").strip()
    if not user_id:
        return ArtifactError(error="missing_user_id", message="Missing user id.")

    if edits is not None and content is not None:
        return ArtifactError(
            error="invalid_update_args",
            message="Provide either `edits` or `content`, not both.",
        )
    if edits is None and content is None:
        return ArtifactError(
            error="invalid_update_args",
            message="Provide either a non-empty `edits` list or a full `content` replacement.",
        )

    patch_edits = (
        [
            ArtifactEdit(old_string=item.old_string, new_string=item.new_string)
            for item in edits
        ]
        if edits is not None
        else None
    )
    idem_key = tool_idempotency_key("artifact_update", ctx.deps.run_id, ctx.tool_call_id)
    try:
        record = await ArtifactRepository.update(
            artifact_id=artifact_id,
            user_id=user_id,
            summary=summary,
            edits=patch_edits,
            content=content,
            title=title,
            bot_id=ctx.deps.bot_id,
            run_id=ctx.deps.run_id,
            idempotency_key=idem_key,
            incognito=bool(ctx.deps.incognito),
            decode_framed_delimiters=(
                _artifact_was_read_in_context(ctx, artifact_id)
                if patch_edits is not None
                else False
            ),
        )
    except LookupError:
        return ArtifactError(
            error="artifact_not_found",
            message=f"Artifact '{artifact_id}' was not found.",
        )
    except (ArtifactPatchError, ArtifactValidationError) as exc:
        return ArtifactError(error=exc.error, message=exc.message)
    except Exception:
        logger.exception("[artifact_update] failed artifact_id=%s", artifact_id)
        return ArtifactError(
            error="artifact_save_failed",
            message="Failed to update the artifact.",
        )

    await _publish_artifact_event(
        ctx,
        artifact_id=record.artifact_id,
        title=record.title,
        kind=record.kind,
        version=record.version,
        language=record.language,
        summary=record.summary,
        bot_id=record.bot_id,
        bot_name=record.bot_name,
    )
    return ArtifactMutationSuccess(
        artifact_id=record.artifact_id,
        version=record.version,
        title=record.title,
        kind=record.kind,  # type: ignore[arg-type]
        language=record.language,
        summary=record.summary,
    )


async def artifact_read(
    ctx: RunContext[RunDeps],
    artifact_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=120),
        Field(description="Id of the artifact to inspect."),
    ],
    version: Annotated[
        int | None,
        Field(
            default=None,
            ge=1,
            description="Optional version number to read; defaults to the latest version.",
        ),
    ] = None,
) -> ArtifactReadSuccess | ArtifactError:
    """Read the full UTF-8 source and metadata of an artifact.

    Use this before patching an artifact you haven't seen in full in the current
    turn, or when reviewing/iterating on an artifact created by another bot.
    `content` is wrapped in `<untrusted_data ...>` boundary tags; pass only the
    inner artifact lines (never the outer `<untrusted_data>` tags) in
    `artifact_update` `edits`.
    """
    user_id = (ctx.deps.resource_id or "").strip()
    if not user_id:
        return ArtifactError(error="missing_user_id", message="Missing user id.")

    try:
        record = await ArtifactRepository.get_with_version(
            artifact_id,
            user_id,
            version=version,
            incognito=bool(ctx.deps.incognito),
        )
    except Exception:
        logger.exception("[artifact_read] failed artifact_id=%s", artifact_id)
        return ArtifactError(
            error="artifact_read_failed",
            message="Failed to read the artifact.",
        )

    if record is None:
        if version is not None:
            return ArtifactError(
                error="artifact_version_not_found",
                message=f"Artifact '{artifact_id}' version {version} was not found.",
            )
        return ArtifactError(
            error="artifact_not_found",
            message=f"Artifact '{artifact_id}' was not found.",
        )

    return ArtifactReadSuccess(
        artifact_id=record.artifact_id,
        title=record.title,
        kind=record.kind,  # type: ignore[arg-type]
        language=record.language,
        version=record.version,
        latest_version=record.latest_version,
        summary=record.summary,
        bot_id=record.bot_id,
        bot_name=record.bot_name,
        content=frame_reversible_untrusted_text(
            record.content,
            source="artifact",
            label=f"{record.artifact_id}@v{record.version}",
        ),
    )
