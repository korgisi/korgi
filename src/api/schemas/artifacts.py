from typing import Literal

from pydantic import Field

from src.api.schemas.base import ApiModel
from src.api.serialization import UtcDateTime

ArtifactKind = Literal["html", "svg", "markdown", "mermaid", "code"]


class ArtifactVersionSummary(ApiModel):
    """Summary of one artifact version without its source content."""

    version: int
    summary: str | None = None
    bot_id: str | None = Field(
        default=None,
        description="Korgi bot that authored this version; null for regular chats.",
    )
    bot_name: str | None = None
    created_at: UtcDateTime


class ArtifactVersionDetail(ArtifactVersionSummary):
    """Full detail of one artifact version including its UTF-8 source."""

    artifact_id: str
    content: str


class ArtifactSummary(ApiModel):
    """Artifact metadata without its full source content."""

    id: str
    chat_id: str
    bot_id: str | None = Field(
        default=None,
        description="Korgi bot that originally created the artifact; null for regular chats.",
    )
    bot_name: str | None = None
    title: str
    kind: ArtifactKind
    language: str | None = Field(
        default=None,
        description="Programming language identifier when `kind` is `code`.",
    )
    latest_version: int
    created_at: UtcDateTime
    updated_at: UtcDateTime


class ArtifactDetail(ArtifactSummary):
    """Full artifact detail: metadata, latest `content`, and ordered version summaries."""

    content: str
    versions: list[ArtifactVersionSummary] = Field(default_factory=list)
