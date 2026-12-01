"""What the app may upload as a chat attachment."""

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024

ACCEPTED_FILE_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/heic",
        "image/heif",
        "application/pdf",
        "text/plain",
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
