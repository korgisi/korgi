"""Domain records and constants for versioned artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from src.db.models import ARTIFACT_KINDS, ARTIFACT_MAX_CONTENT_CHARS

ArtifactKind = Literal["html", "svg", "markdown", "mermaid", "code"]

ARTIFACT_TITLE_MAX_LENGTH = 200
ARTIFACT_LANGUAGE_MAX_LENGTH = 60
ARTIFACT_SUMMARY_MAX_LENGTH = 300
ARTIFACT_MAX_EDITS_PER_CALL = 50


@dataclass(frozen=True)
class ArtifactEdit:
    """One exact search-and-replace patch against an artifact's current source."""

    old_string: str
    new_string: str


@dataclass(frozen=True)
class ArtifactVersionSummaryRecord:
    """Metadata of one artifact version without its full source content."""

    version: int
    summary: str | None
    bot_id: str | None
    bot_name: str | None
    created_at: datetime


@dataclass(frozen=True)
class ArtifactVersionDetailRecord:
    """Full detail of one artifact version including its UTF-8 source."""

    artifact_id: str
    version: int
    summary: str | None
    bot_id: str | None
    bot_name: str | None
    content: str
    created_at: datetime


@dataclass(frozen=True)
class ArtifactSummaryRecord:
    """Artifact metadata without full source content or version history."""

    id: str
    chat_id: str
    bot_id: str | None
    bot_name: str | None
    title: str
    kind: str
    language: str | None
    latest_version: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ArtifactDetailRecord:
    """Full artifact metadata, latest source content, and ordered version summaries."""

    id: str
    chat_id: str
    bot_id: str | None
    bot_name: str | None
    title: str
    kind: str
    language: str | None
    latest_version: int
    content: str
    versions: tuple[ArtifactVersionSummaryRecord, ...]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ArtifactMutationRecord:
    """Result of creating or updating an artifact version."""

    artifact_id: str
    chat_id: str
    title: str
    kind: str
    language: str | None
    version: int
    summary: str | None
    bot_id: str | None
    bot_name: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ArtifactReadRecord:
    """Full artifact content at a requested version, returned to agent tools."""

    artifact_id: str
    chat_id: str
    title: str
    kind: str
    language: str | None
    version: int
    latest_version: int
    summary: str | None
    bot_id: str | None
    bot_name: str | None
    content: str
    created_at: datetime


__all__ = [
    "ARTIFACT_KINDS",
    "ARTIFACT_LANGUAGE_MAX_LENGTH",
    "ARTIFACT_MAX_CONTENT_CHARS",
    "ARTIFACT_MAX_EDITS_PER_CALL",
    "ARTIFACT_SUMMARY_MAX_LENGTH",
    "ARTIFACT_TITLE_MAX_LENGTH",
    "ArtifactDetailRecord",
    "ArtifactEdit",
    "ArtifactKind",
    "ArtifactMutationRecord",
    "ArtifactReadRecord",
    "ArtifactSummaryRecord",
    "ArtifactVersionDetailRecord",
    "ArtifactVersionSummaryRecord",
]
