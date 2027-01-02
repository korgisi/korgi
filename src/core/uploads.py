"""What the app may upload as a chat attachment."""

from src.core.mime import DOCX_MIME

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024

ACCEPTED_FILE_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/heic",
        "image/heif",
        "application/pdf",
        DOCX_MIME,
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "text/csv",
        "text/tab-separated-values",
        "text/html",
        "text/xml",
        "application/csv",
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "video/x-flv",
        "video/quicktime",
        "video/mpeg",
        "video/mp4",
        "video/webm",
        "video/wmv",
        "video/3gpp",
        "audio/x-aac",
        "audio/flac",
        "audio/mp3",
        "audio/m4a",
        "audio/mpeg",
        "audio/mpga",
        "audio/mp4",
        "audio/ogg",
        "audio/pcm",
        "audio/wav",
        "audio/webm",
    }
)
