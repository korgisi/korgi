"""MIME type utilities, primarily for guessing from URLs returned by external providers.

Also provides ``multimodal_wrapper_for`` which picks the right pydantic_ai multi-modal
content wrapper (``ImageUrl`` / ``AudioUrl`` / ``VideoUrl`` / ``DocumentUrl``) based on
the resolved MIME type, used by ``retrieve_attachment`` and similar tools that feed files
to a sub-agent.

``is_text_mime`` marks the types that should NOT go through those wrappers
at all: every ``*Url`` wrapper sends the model provider a URL to fetch
server-side, and plain text is both readable by us and cheaper handled
inline.
"""

from __future__ import annotations

import mimetypes

from pydantic_ai import AudioUrl, DocumentUrl, ImageUrl, VideoUrl

OCTET_STREAM = "application/octet-stream"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
XLSX_MIME = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)
PPTX_MIME = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
)

# Binary / document / archive extensions that slim Linux containers may lack in
# `/etc/mime.types`. Checked after `mimetypes.guess_type` as a portable fallback.
_EXTRA_BINARY_EXTENSIONS = {
    ".docx": DOCX_MIME,
    ".xlsx": XLSX_MIME,
    ".pptx": PPTX_MIME,
    ".pdf": "application/pdf",
    ".zip": "application/zip",
    ".rtf": "application/rtf",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}

# Extensions Python's `mimetypes` doesn't know but that are plainly text.
# Without these they resolve to `application/octet-stream`, which
# `DocumentUrl` rejects outright with "Unknown document media type".
#
# Several of these ARE known to `mimetypes` on some platforms — its table is
# seeded from the OS (`/etc/mime.types`, the Windows registry), so what
# resolves on a developer's Mac may not resolve on the Fly.io container.
# The overlap is deliberate: this is a fallback, so a redundant entry costs
# nothing and a missing one breaks an upload in production only.
_EXTRA_TEXT_EXTENSIONS = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".mdx": "text/markdown",
    ".rst": "text/x-rst",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".ini": "text/plain",
    ".cfg": "text/plain",
    ".conf": "text/plain",
    ".env": "text/plain",
    ".tsv": "text/tab-separated-values",
    ".ndjson": "application/x-ndjson",
    ".jsonl": "application/x-ndjson",
    ".sql": "application/sql",
    ".srt": "text/plain",
    ".vtt": "text/vtt",
}

# Media types that are text even though they aren't under `text/`.
_TEXT_APPLICATION_TYPES = frozenset(
    {
        "application/json",
        "application/ld+json",
        "application/x-ndjson",
        "application/xml",
        "application/xhtml+xml",
        "application/yaml",
        "application/x-yaml",
        "application/toml",
        "application/sql",
        "application/x-sql",
        "application/x-sh",
        "application/x-subrip",
        "application/javascript",
        "application/ecmascript",
        "application/graphql",
        "application/csv",
    }
)


def is_text_mime(mime_type: str) -> bool:
    """True if the media type is plain text we can read and decode ourselves.

    Callers use this to avoid handing a *URL* to a model provider for
    content that needs no vision model at all — see
    `src/tools/retrieve_attachment.py`.
    """
    if not mime_type:
        return False
    base = mime_type.split(";")[0].strip().lower()
    if base.startswith("text/"):
        return True
    # `image/svg+xml` is technically text, but a user who uploads an SVG
    # wants it described, not dumped as markup — leave it to the vision model.
    if base.startswith(("image/", "audio/", "video/")):
        return False
    if base in _TEXT_APPLICATION_TYPES:
        return True
    # e.g. application/vnd.api+json
    return base.endswith(("+json", "+xml", "+yaml"))


def guess_mime_from_url(url: str, fallback: str = OCTET_STREAM) -> str:
    """Guess a reasonable MIME type from the file extension in a URL.

    Case-insensitive on the extension. Falls back gracefully.
    """
    if not url:
        return fallback
    lower = url.lower().split("?")[0]  # strip query string
    if lower.endswith((".png",)):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith((".webp",)):
        return "image/webp"
    if lower.endswith((".gif",)):
        return "image/gif"
    if lower.endswith((".mp4",)):
        return "video/mp4"
    if lower.endswith((".mov",)):
        return "video/quicktime"
    if lower.endswith((".webm",)):
        return "video/webm"
    if lower.endswith((".mp3",)):
        return "audio/mpeg"
    if lower.endswith((".wav",)):
        return "audio/wav"
    if lower.endswith((".ogg",)):
        return "audio/ogg"
    if lower.endswith((".m4a",)):
        return "audio/mp4"
    if lower.endswith((".flac",)):
        return "audio/flac"
    if lower.endswith((".docx",)):
        return DOCX_MIME
    return fallback


def resolve_mime_type(path_or_url: str, llm_mime: str) -> str:
    """Resolve the authoritative media type for a file.

    Prefers the LLM-supplied value when it's concrete (not empty and not
    the generic ``application/octet-stream``), otherwise falls back to
    guessing from the file path/URL extension via ``mimetypes``.  The final
    fallback is ``application/octet-stream``.

    This prevents crashes when a model omits the ``mime_type`` parameter
    (or passes ``application/octet-stream``) for image/audio/video files,
    which would otherwise cause pydantic_ai's ``DocumentUrl`` to re-infer a
    type that conflicts with its internal format lookup tables.
    """
    concrete = llm_mime and llm_mime != OCTET_STREAM
    if concrete:
        return llm_mime
    guessed, _ = mimetypes.guess_type(path_or_url)
    if guessed:
        return guessed
    path = path_or_url.lower().split("?")[0]
    for extension, mime_type in _EXTRA_TEXT_EXTENSIONS.items():
        if path.endswith(extension):
            return mime_type
    for extension, mime_type in _EXTRA_BINARY_EXTENSIONS.items():
        if path.endswith(extension):
            return mime_type
    return OCTET_STREAM


def multimodal_wrapper_for(
    url: str, mime_type: str
) -> ImageUrl | AudioUrl | VideoUrl | DocumentUrl:
    """Pick the right multi-modal content wrapper based on a resolved MIME type.

    Passes ``media_type=`` explicitly to every wrapper so pydantic_ai never
    re-infers a conflicting type from the URL on its own.
    """
    if mime_type.startswith("image/"):
        return ImageUrl(url=url, media_type=mime_type)
    if mime_type.startswith("audio/"):
        return AudioUrl(url=url, media_type=mime_type)
    if mime_type.startswith("video/"):
        return VideoUrl(url=url, media_type=mime_type)
    return DocumentUrl(url=url, media_type=mime_type)
