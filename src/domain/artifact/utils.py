"""Validation and surgical exact-match patching helpers for artifacts."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.domain.artifact.models import (
    ARTIFACT_KINDS,
    ARTIFACT_LANGUAGE_MAX_LENGTH,
    ARTIFACT_MAX_CONTENT_CHARS,
    ArtifactEdit,
)

_HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
_SVG_OPEN_RE = re.compile(r"<svg\b", re.IGNORECASE)
_SVG_CLOSE_RE = re.compile(r"</svg\s*>", re.IGNORECASE)


class ArtifactValidationError(ValueError):
    """Raised when artifact content or metadata fails kind-specific validation."""

    def __init__(self, error: str, message: str) -> None:
        super().__init__(message)
        self.error = error
        self.message = message


class ArtifactPatchError(ValueError):
    """Raised when a surgical `edits` patch cannot be applied cleanly."""

    def __init__(self, error: str, message: str) -> None:
        super().__init__(message)
        self.error = error
        self.message = message


def normalize_artifact_language(kind: str, language: str | None) -> str | None:
    """Normalize `language` for `code` artifacts; return None for other kinds."""
    if kind != "code" or language is None:
        return None
    cleaned = language.strip().lower()
    if not cleaned:
        return None
    if len(cleaned) > ARTIFACT_LANGUAGE_MAX_LENGTH:
        raise ArtifactValidationError(
            "invalid_language",
            f"Code language must be at most {ARTIFACT_LANGUAGE_MAX_LENGTH} characters.",
        )
    return cleaned


def validate_artifact_content(
    kind: str,
    content: str,
    language: str | None = None,
) -> tuple[str, str | None]:
    """Validate non-empty content, size cap, and kind-specific basics.

    Returns `(content, normalized_language)` or raises `ArtifactValidationError`.
    """
    if kind not in ARTIFACT_KINDS:
        allowed = ", ".join(ARTIFACT_KINDS)
        raise ArtifactValidationError(
            "invalid_kind",
            f"Unsupported artifact kind '{kind}'. Allowed kinds: {allowed}.",
        )
    if not isinstance(content, str) or not content.strip():
        raise ArtifactValidationError(
            "empty_content",
            "Artifact content must be non-empty.",
        )
    if len(content) > ARTIFACT_MAX_CONTENT_CHARS:
        raise ArtifactValidationError(
            "content_too_large",
            f"Artifact content exceeds the {ARTIFACT_MAX_CONTENT_CHARS:,} character limit "
            f"(got {len(content):,} characters).",
        )

    if kind == "html" and not _HTML_TAG_RE.search(content):
        raise ArtifactValidationError(
            "invalid_html",
            "HTML artifact content must contain valid HTML markup (at least one HTML tag).",
        )
    if kind == "svg" and not (
        _SVG_OPEN_RE.search(content) and _SVG_CLOSE_RE.search(content)
    ):
        raise ArtifactValidationError(
            "invalid_svg",
            "SVG artifact content must contain a root <svg>...</svg> element.",
        )

    normalized_language = normalize_artifact_language(kind, language)
    return content, normalized_language


def apply_artifact_edits(content: str, edits: Sequence[ArtifactEdit]) -> str:
    """Apply an ordered list of exact search-and-replace edits atomically.

    Every `old_string` must be non-empty and match exactly once in the running
    source; otherwise raises `ArtifactPatchError` with a repair-friendly reason.
    """
    if not edits:
        raise ArtifactPatchError(
            "empty_edits",
            "Provide at least one edit in `edits` or pass full `content` instead.",
        )

    current = content
    for index, edit in enumerate(edits, start=1):
        if not edit.old_string:
            raise ArtifactPatchError(
                "empty_anchor",
                f"Edit #{index} failed: `old_string` must be non-empty.",
            )
        occurrences = current.count(edit.old_string)
        if occurrences == 0:
            raise ArtifactPatchError(
                "patch_anchor_not_found",
                f"Edit #{index} failed: `old_string` was not found in the current artifact. "
                "Call `artifact_read` to inspect the exact source and retry with an exact anchor.",
            )
        if occurrences > 1:
            raise ArtifactPatchError(
                "patch_anchor_ambiguous",
                f"Edit #{index} failed: `old_string` matched {occurrences} times. "
                "Include more surrounding lines so `old_string` matches uniquely.",
            )
        current = current.replace(edit.old_string, edit.new_string, 1)

    if not current.strip():
        raise ArtifactPatchError(
            "empty_content",
            "Applying the edits produced empty artifact content.",
        )
    if len(current) > ARTIFACT_MAX_CONTENT_CHARS:
        raise ArtifactPatchError(
            "content_too_large",
            f"Applying the edits exceeded the {ARTIFACT_MAX_CONTENT_CHARS:,} character limit "
            f"(got {len(current):,} characters).",
        )
    return current
