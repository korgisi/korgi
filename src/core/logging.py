"""Structured JSON logging to stdout (and an optional rotating log file for
`korgi doctor`)."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from collections import deque
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, TextIO

from opentelemetry import trace

DEFAULT_LOG_FILE_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_FILE_BACKUP_COUNT = 2
_DISABLED_LOG_FILE_VALUES = frozenset({"none", "off", "false", "disabled"})
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")

# Standard LogRecord attributes excluded when copying caller-supplied `extra` fields.
_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "color_message",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonFormatter(logging.Formatter):
    """Formats every stdlib log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = (
            datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            payload["trace_id"] = format(span_context.trace_id, "032x")
            payload["span_id"] = format(span_context.span_id, "016x")

        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            if key not in payload:
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


def default_log_file_path() -> Path:
    """Default location for the rolling log file read by `korgi doctor`."""
    uid = os.getuid() if hasattr(os, "getuid") else None
    folder = f"korgi-{uid}" if uid is not None else "korgi"
    return Path(tempfile.gettempdir()) / folder / "server.log"


def resolve_log_file(configured: str | None) -> Path | None:
    """Resolve `LOG_FILE`: unset uses the default rolling path; `none`/`off` disables it."""
    if configured is None or not configured.strip():
        return default_log_file_path()
    cleaned = configured.strip()
    if cleaned.lower() in _DISABLED_LOG_FILE_VALUES:
        return None
    return Path(cleaned).expanduser()


def _prepare_private_log_dir(directory: Path) -> None:
    if directory.is_symlink():
        raise OSError(f"Refusing symlink log directory: {directory}")
    created = False
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        created = True
    except FileExistsError:
        if not directory.is_dir():
            raise OSError(
                f"Log directory path is not a directory: {directory}"
            ) from None
    if directory.is_symlink():
        raise OSError(f"Refusing symlink log directory: {directory}")
    if hasattr(os, "getuid"):
        dir_stat = directory.stat()
        if dir_stat.st_uid != os.getuid():
            raise OSError(
                f"Refusing log directory not owned by current user: {directory}"
            )
        # Only chmod a directory we just created or our dedicated default log dir;
        # never alter permissions on an existing shared directory such as /var/log.
        if created or directory == default_log_file_path().parent:
            os.chmod(directory, 0o700)


class _PrivateRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that refuses symlinks and enforces 0o600 permissions."""

    def _open(self) -> Any:
        flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.baseFilename, flags, 0o600)
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        return os.fdopen(fd, self.mode, encoding=self.encoding, errors=self.errors)


def _is_otel_log_handler(handler: logging.Handler) -> bool:
    return type(handler).__module__.startswith("opentelemetry.")


def configure_logging(
    level: str = "info",
    *,
    log_file: Path | None = None,
    stream: TextIO | None = None,
) -> Path | None:
    """Configure root and uvicorn loggers for structured JSON output to stdout.

    Returns the active rotating log file path if file logging was attached,
    otherwise `None`.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Preserve any OpenTelemetry LoggingHandler already attached to root.
    preserved = [h for h in root.handlers if _is_otel_log_handler(h)]
    for handler in list(root.handlers):
        if handler not in preserved:
            root.removeHandler(handler)
            handler.close()

    formatter = JsonFormatter()
    stdout_handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    stdout_handler.setFormatter(formatter)
    root.addHandler(stdout_handler)

    active_log_file: Path | None = None
    if log_file is not None:
        try:
            _prepare_private_log_dir(log_file.parent)
            if log_file.is_symlink():
                raise OSError(f"Refusing symlink log file: {log_file}")
            file_handler = _PrivateRotatingFileHandler(
                log_file,
                maxBytes=DEFAULT_LOG_FILE_MAX_BYTES,
                backupCount=DEFAULT_LOG_FILE_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
            active_log_file = log_file
        except OSError as exc:
            logging.getLogger(__name__).warning(
                "Could not open log file %s (%s); logging to stdout only",
                log_file,
                exc,
            )

    for name in _UVICORN_LOGGERS:
        uv_logger = logging.getLogger(name)
        for handler in list(uv_logger.handlers):
            uv_logger.removeHandler(handler)
            handler.close()
        uv_logger.setLevel(numeric_level)
        uv_logger.propagate = True

    return active_log_file


def read_recent_logs(log_file: Path | None, *, limit: int = 50) -> list[str]:
    """Read up to the last `limit` lines from `log_file` (empty list if missing)."""
    if log_file is None or limit <= 0:
        return []
    try:
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            return [line.rstrip("\r\n") for line in deque(handle, maxlen=limit)]
    except OSError:
        return []
