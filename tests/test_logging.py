"""Tests for structured JSON logging and rolling log file helpers."""

from __future__ import annotations

import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider

from src.core.logging import (
    JsonFormatter,
    configure_logging,
    default_log_file_path,
    read_recent_logs,
    resolve_log_file,
)


class JsonFormatterTests(unittest.TestCase):
    def test_formats_single_line_json_with_standard_fields(self) -> None:
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="korgi.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        line = formatter.format(record)
        self.assertNotIn("\n", line)
        parsed = json.loads(line)
        self.assertEqual(parsed["level"], "INFO")
        self.assertEqual(parsed["logger"], "korgi.test")
        self.assertEqual(parsed["message"], "hello world")
        self.assertTrue(parsed["timestamp"].endswith("Z"))
        self.assertNotIn("trace_id", parsed)
        self.assertNotIn("span_id", parsed)

    def test_includes_trace_and_span_ids_when_inside_span(self) -> None:
        formatter = JsonFormatter()
        provider = TracerProvider()
        tracer = provider.get_tracer("test")
        with tracer.start_as_current_span("work") as span:
            record = logging.LogRecord(
                name="korgi.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="traced",
                args=(),
                exc_info=None,
            )
            parsed = json.loads(formatter.format(record))
            ctx = span.get_span_context()
            self.assertEqual(parsed["trace_id"], format(ctx.trace_id, "032x"))
            self.assertEqual(parsed["span_id"], format(ctx.span_id, "016x"))

    def test_includes_exception_and_extra_fields(self) -> None:
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys

            exc_info = sys.exc_info()
        record = logging.LogRecord(
            name="korgi.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="failed",
            args=(),
            exc_info=exc_info,
        )
        record.run_id = "run-42"
        record.color_message = "\x1b[32mfailed %d\x1b[0m"
        record._private = "ignored"
        parsed = json.loads(formatter.format(record))
        self.assertEqual(parsed["run_id"], "run-42")
        self.assertNotIn("color_message", parsed)
        self.assertNotIn("_private", parsed)
        self.assertIn("ValueError: boom", parsed["exception"])


class ConfigureLoggingTests(unittest.TestCase):
    def setUp(self) -> None:
        root = logging.getLogger()
        self._orig_level = root.level
        self._orig_handlers = list(root.handlers)

    def tearDown(self) -> None:
        root = logging.getLogger()
        for handler in list(root.handlers):
            if handler not in self._orig_handlers:
                root.removeHandler(handler)
                handler.close()
        root.handlers = self._orig_handlers
        root.setLevel(self._orig_level)

    def test_writes_json_to_stream_and_rotating_log_file_respecting_level(self) -> None:
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "logs" / "server.log"
            active = configure_logging("warning", log_file=log_path, stream=stream)
            self.assertEqual(active, log_path)

            log = logging.getLogger("test.json.logging")
            log.info("filtered out")
            log.warning("kept warning")
            logging.getLogger("uvicorn.access").warning("uv access line")

            stdout_lines = [
                json.loads(line) for line in stream.getvalue().splitlines() if line
            ]
            messages = [entry["message"] for entry in stdout_lines]
            self.assertEqual(messages, ["kept warning", "uv access line"])

            recent = read_recent_logs(log_path, limit=10)
            self.assertEqual(len(recent), 2)
            self.assertEqual(json.loads(recent[-1])["message"], "uv access line")
            self.assertEqual(log_path.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(log_path.stat().st_mode & 0o777, 0o600)

    def test_preserves_permissions_on_existing_shared_directory(self) -> None:
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            shared_dir = Path(tmpdir) / "shared"
            shared_dir.mkdir(mode=0o755)
            shared_dir.chmod(0o755)
            log_path = shared_dir / "wk.log"

            active = configure_logging("info", log_file=log_path, stream=stream)
            self.assertEqual(active, log_path)
            self.assertEqual(shared_dir.stat().st_mode & 0o777, 0o755)
            self.assertEqual(log_path.stat().st_mode & 0o777, 0o600)

    def test_refuses_symlink_log_dir_or_file(self) -> None:
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            real_dir = Path(tmpdir) / "real"
            real_dir.mkdir()
            link_dir = Path(tmpdir) / "link"
            link_dir.symlink_to(real_dir)
            active = configure_logging(
                "info", log_file=link_dir / "server.log", stream=stream
            )
            self.assertIsNone(active)

            real_file = real_dir / "target.log"
            real_file.write_text("", encoding="utf-8")
            link_file = real_dir / "server.log"
            link_file.symlink_to(real_file)
            active_file = configure_logging("info", log_file=link_file, stream=stream)
            self.assertIsNone(active_file)

    def test_resolve_log_file_handles_defaults_and_disable_values(self) -> None:
        self.assertEqual(resolve_log_file(None), default_log_file_path())
        self.assertEqual(resolve_log_file("   "), default_log_file_path())
        for disabled in ("none", "OFF", "false", "disabled"):
            self.assertIsNone(resolve_log_file(disabled))
        self.assertEqual(resolve_log_file("/var/log/wk.log"), Path("/var/log/wk.log"))

    def test_read_recent_logs_limits_and_handles_missing_file(self) -> None:
        self.assertEqual(read_recent_logs(None), [])
        self.assertEqual(read_recent_logs(Path("/no/such/korgi.log")), [])
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "server.log"
            log_path.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            self.assertEqual(read_recent_logs(log_path, limit=2), ["line3", "line4"])
            self.assertEqual(read_recent_logs(log_path, limit=0), [])


if __name__ == "__main__":
    unittest.main()
