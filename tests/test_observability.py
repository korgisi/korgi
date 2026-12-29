"""Tests for opt-in OpenTelemetry configuration, spans, FastAPI instrumentation,
and OTLP log export backoff."""

from __future__ import annotations

import logging
import os
import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk._logs.export import LogRecordExportResult
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from src.core import observability
from src.domain.chat_run.models import RunRecord

_OTEL_ENV_KEYS = (
    "OTEL_SDK_DISABLED",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
    "OTEL_TRACES_EXPORTER",
    "OTEL_LOGS_EXPORTER",
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_PYTHON_FASTAPI_EXCLUDED_URLS",
    "DEPLOYMENT_ENVIRONMENT",
)


def _clean_otel_env(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _OTEL_ENV_KEYS}
    env.update(overrides)
    return env


class RunSpanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = observability.tracer
        observability.tracer = provider.get_tracer("test")

    def tearDown(self) -> None:
        observability.tracer = self._tracer

    def test_run_span_carries_run_usage(self) -> None:
        record = RunRecord(
            id="run-1",
            chat_id="chat-1",
            user_id="user-1",
            status="completed",
            model="openrouter:deepseek/deepseek-v4-flash",
            usage=[
                {"tokens": {"input": 10, "output": 5, "total": 15, "cacheRead": 4}},
                {"tokens": {"input": 3, "output": 2, "total": 5, "cacheRead": 8}},
            ],
            provider_cost_usd=Decimal("0.0125"),
        )
        with observability.run_span("run-1", "chat"):
            observability.record_run_usage(record)

        (span,) = self.exporter.get_finished_spans()
        self.assertEqual(span.name, "run")
        self.assertEqual(span.attributes["korgi.run.id"], "run-1")
        self.assertEqual(span.attributes["korgi.run.kind"], "chat")
        self.assertEqual(span.attributes["korgi.run.status"], "completed")
        self.assertEqual(span.attributes["korgi.run.cost_usd"], 0.0125)
        self.assertNotIn("korgi.run.charge_cents", span.attributes)
        self.assertEqual(span.attributes["korgi.run.input_tokens"], 13)
        self.assertEqual(span.attributes["korgi.run.total_tokens"], 20)
        self.assertEqual(span.attributes["korgi.run.cache_read_tokens"], 12)

    def test_llm_step_span_records_ttft_and_cache_read_tokens(self) -> None:
        with observability.run_span("run-2", "chat"):
            with observability.llm_step_span(
                step=2, model="openrouter:anthropic/claude-sonnet-4.5"
            ) as step_span:
                observability.record_llm_ttft(123.456, span=step_span)
                observability.record_llm_cache_read(4096, span=step_span)

        step_span_out, run_span_out = self.exporter.get_finished_spans()
        self.assertEqual(step_span_out.name, "llm.step")
        self.assertEqual(step_span_out.attributes["korgi.llm.step"], 2)
        self.assertEqual(
            step_span_out.attributes["korgi.llm.model"],
            "openrouter:anthropic/claude-sonnet-4.5",
        )
        self.assertEqual(step_span_out.attributes["korgi.llm.ttft_ms"], 123.46)
        self.assertEqual(step_span_out.attributes["korgi.run.cache_read_tokens"], 4096)
        self.assertEqual(run_span_out.name, "run")

    def test_record_run_usage_without_span_is_noop(self) -> None:
        record = RunRecord(id="r", chat_id="c", user_id="u", status="failed")
        observability.record_run_usage(record)
        self.assertEqual(self.exporter.get_finished_spans(), ())


class TelemetryConfigTests(unittest.TestCase):
    def tearDown(self) -> None:
        observability.shutdown_telemetry()

    def test_disabled_by_default_when_endpoint_unset(self) -> None:
        with patch.dict(os.environ, _clean_otel_env(), clear=True):
            status = observability.resolve_telemetry_status()
            self.assertFalse(status.enabled)
            self.assertFalse(status.traces_enabled)
            self.assertFalse(status.logs_enabled)
            self.assertEqual(status.service_name, observability.DEFAULT_SERVICE_NAME)
            self.assertIsNone(observability.setup_telemetry())

    def test_sdk_disabled_overrides_endpoint(self) -> None:
        env = _clean_otel_env(
            OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:4318",
            OTEL_SDK_DISABLED="true",
        )
        with patch.dict(os.environ, env, clear=True):
            status = observability.resolve_telemetry_status()
            self.assertTrue(status.sdk_disabled)
            self.assertFalse(status.enabled)
            self.assertIsNone(observability.setup_telemetry())

    def test_single_endpoint_enables_traces_and_logs_with_default_service_name(
        self,
    ) -> None:
        env = _clean_otel_env(OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:4318")
        with patch.dict(os.environ, env, clear=True):
            status = observability.resolve_telemetry_status()
            self.assertTrue(status.enabled)
            self.assertTrue(status.traces_enabled)
            self.assertTrue(status.logs_enabled)
            self.assertEqual(status.service_name, "korgi")
            self.assertEqual(status.traces_endpoint, "http://localhost:4318")
            self.assertEqual(status.logs_endpoint, "http://localhost:4318")
            self.assertFalse(status.headers_configured)

    def test_grafana_cloud_env_vars_and_resource_attributes(self) -> None:
        env = _clean_otel_env(
            OTEL_SERVICE_NAME="korgi-api",
            OTEL_EXPORTER_OTLP_ENDPOINT="https://user:pass@otlp-gateway-prod-eu-west-2.grafana.net/otlp",
            OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20c2VjcmV0",
            DEPLOYMENT_ENVIRONMENT="production",
        )
        with patch.dict(os.environ, env, clear=True):
            status = observability.resolve_telemetry_status()
            resource = observability._build_resource()
            self.assertTrue(status.enabled)
            self.assertTrue(status.headers_configured)
            self.assertEqual(status.service_name, "korgi-api")
            # Credentials in endpoint URL are stripped from status output.
            self.assertEqual(
                status.traces_endpoint,
                "https://otlp-gateway-prod-eu-west-2.grafana.net/otlp",
            )
            self.assertEqual(resource.attributes["service.name"], "korgi-api")
            self.assertEqual(
                resource.attributes["deployment.environment.name"], "production"
            )
            self.assertIn("service.version", resource.attributes)

    def test_otel_resource_attributes_win_over_deployment_environment(self) -> None:
        env = _clean_otel_env(
            OTEL_RESOURCE_ATTRIBUTES="deployment.environment.name=staging,service.name=custom-svc",
            DEPLOYMENT_ENVIRONMENT="production",
        )
        with patch.dict(os.environ, env, clear=True):
            resource = observability._build_resource()
            self.assertEqual(resource.attributes["service.name"], "custom-svc")
            self.assertEqual(
                resource.attributes["deployment.environment.name"], "staging"
            )

    def test_signal_exporters_can_be_disabled_individually(self) -> None:
        env = _clean_otel_env(
            OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:4318",
            OTEL_LOGS_EXPORTER="none",
        )
        with patch.dict(os.environ, env, clear=True):
            status = observability.resolve_telemetry_status()
            self.assertTrue(status.traces_enabled)
            self.assertFalse(status.logs_enabled)
            self.assertIsNone(status.logs_endpoint)

    def test_invalid_endpoint_is_replaced_with_placeholder(self) -> None:
        env = _clean_otel_env(
            OTEL_EXPORTER_OTLP_ENDPOINT="user:supersecret@collector:4318"
        )
        with patch.dict(os.environ, env, clear=True):
            status = observability.resolve_telemetry_status()
            self.assertEqual(status.traces_endpoint, "[invalid endpoint]")
            self.assertNotIn("supersecret", str(status))


class FastAPIInstrumentationTests(unittest.TestCase):
    def test_instruments_routes_and_excludes_healthz_and_asgi_send_spans(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        app = FastAPI()

        @app.get("/healthz")
        async def healthz() -> dict[str, bool]:
            return {"ok": True}

        @app.get("/api/v1/server")
        async def server() -> dict[str, str]:
            return {"name": "Korgi"}

        with patch.dict(os.environ, _clean_otel_env(), clear=True):
            observability.instrument_fastapi_app(app, tracer_provider=provider)
            try:
                with TestClient(app) as client:
                    self.assertEqual(client.get("/healthz").status_code, 200)
                    self.assertEqual(client.get("/api/v1/server").status_code, 200)
            finally:
                observability.shutdown_telemetry(app)

        names = [span.name for span in exporter.get_finished_spans()]
        self.assertEqual(names, ["GET /api/v1/server"])


class QuietUnsupportedOTLPLogExporterTests(unittest.TestCase):
    def test_disables_log_export_quietly_after_404(self) -> None:
        exporter = observability._QuietUnsupportedOTLPLogExporter(
            endpoint="http://localhost:4318/v1/logs"
        )
        mock_response = MagicMock(status_code=404, ok=False, reason="Not Found")

        with (
            patch.object(
                observability.OTLPLogExporter,
                "_export",
                return_value=mock_response,
            ) as mocked_export,
            self.assertLogs("src.core.observability", level="INFO") as logs,
        ):
            first = exporter.export([])
            second = exporter.export([])

        self.assertEqual(first, LogRecordExportResult.SUCCESS)
        self.assertEqual(second, LogRecordExportResult.SUCCESS)
        self.assertEqual(mocked_export.call_count, 1)
        self.assertTrue(
            any("does not accept logs (HTTP 404)" in msg for msg in logs.output)
        )

    def test_internal_log_filter_ignores_otel_and_urllib3_loggers(self) -> None:
        log_filter = observability._IgnoreInternalLogsFilter()
        for name, expected in (
            ("opentelemetry", False),
            ("opentelemetry.exporter.otlp", False),
            ("urllib3.connectionpool", False),
            ("src.api.app", True),
            ("uvicorn.access", True),
        ):
            record = logging.LogRecord(name, logging.INFO, __file__, 1, "msg", (), None)
            self.assertEqual(log_filter.filter(record), expected, name)


if __name__ == "__main__":
    unittest.main()
