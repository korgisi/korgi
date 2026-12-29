"""Opt-in OpenTelemetry instrumentation using standard `OTEL_*` env vars.

Telemetry is off by default and never phones home. Set
`OTEL_EXPORTER_OTLP_ENDPOINT` (or signal-specific
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`) to
export OTLP/HTTP data to any compatible backend — Jaeger, Grafana Cloud
(Tempo/Loki), Logfire, Langfuse, Phoenix, or an OpenTelemetry Collector.

Standard env vars honored automatically by the OpenTelemetry SDK and exporters:
- `OTEL_EXPORTER_OTLP_ENDPOINT` — base OTLP/HTTP URL (e.g. `http://localhost:4318`)
- `OTEL_EXPORTER_OTLP_HEADERS` — optional auth headers (e.g. `Authorization=Basic%20...`)
- `OTEL_SERVICE_NAME` — defaults to `korgi`
- `OTEL_RESOURCE_ATTRIBUTES` — extra resource attributes
- `OTEL_TRACES_EXPORTER` / `OTEL_LOGS_EXPORTER` — set to `none` to disable a signal
- `OTEL_SDK_DISABLED` — set to `true` to disable telemetry completely

What gets instrumented when enabled:
- Pydantic AI agents, tools, and model requests (GenAI semantic conventions:
  `gen_ai.usage.*`, `operation.cost`, input/output messages)
- FastAPI HTTP requests (`/healthz` excluded by default)
- Outbound `httpx`, `requests`, and `urllib3` (boto3/S3) traffic
- `asyncpg` Postgres queries
- One root span per agent run (`run_span`), stamped with `record_run_usage()`
- Stdlib `logging` records correlated with active trace/span IDs (skipped
  automatically if the collector does not accept `/v1/logs`, such as Jaeger)
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from opentelemetry import trace
from opentelemetry._logs import set_logger_provider
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.instrumentation.urllib3 import URLLib3Instrumentor
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler, ReadableLogRecord
from opentelemetry.sdk._logs.export import (
    BatchLogRecordProcessor,
    LogRecordExportResult,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import SpanKind
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings

from src.core.version import server_version

if TYPE_CHECKING:
    from fastapi import FastAPI

    from src.domain.chat_run.models import RunRecord

DEFAULT_SERVICE_NAME = "korgi"
DEFAULT_FASTAPI_EXCLUDED_URLS = "/healthz"

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("korgi")

_initialized = False
_tracer_provider: TracerProvider | None = None
_logger_provider: LoggerProvider | None = None
_log_handler: logging.Handler | None = None
_instrumented_clients = False


@dataclass(frozen=True)
class TelemetryStatus:
    enabled: bool
    sdk_disabled: bool
    traces_enabled: bool
    logs_enabled: bool
    service_name: str
    traces_endpoint: str | None
    logs_endpoint: str | None
    headers_configured: bool


class _IgnoreInternalLogsFilter(logging.Filter):
    """Prevents OpenTelemetry exporter / transport logs from recursing into OTLP log export."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.name == "opentelemetry"
            or record.name.startswith("opentelemetry.")
            or record.name.startswith("urllib3.")
        )


class _AcceptedNoopResponse:
    ok = True
    status_code = 200
    reason = "OK"


class _QuietUnsupportedOTLPLogExporter(OTLPLogExporter):
    """OTLP log exporter that backs off quietly when the endpoint is traces-only
    (e.g. Jaeger returning HTTP 404/405 for `/v1/logs`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._unsupported = False

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        if self._unsupported:
            return LogRecordExportResult.SUCCESS
        return super().export(batch)

    def _export(self, serialized_data: bytes, timeout_sec: float | None = None) -> Any:
        resp = super()._export(serialized_data, timeout_sec)
        if resp.status_code in (404, 405):
            if not self._unsupported:
                self._unsupported = True
                logger.info(
                    "OTLP endpoint does not accept logs (HTTP %s); disabling OTLP log export",
                    resp.status_code,
                )
            return _AcceptedNoopResponse()
        return resp


def _env_value(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _sanitize_endpoint(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        return "[invalid endpoint]"
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _build_resource() -> Resource:
    env_resource = Resource.create()
    defaults: dict[str, str] = {}
    if env_resource.attributes.get("service.name") in (None, "", "unknown_service"):
        defaults["service.name"] = DEFAULT_SERVICE_NAME
    if "service.version" not in env_resource.attributes:
        defaults["service.version"] = server_version()
    if "deployment.environment.name" not in env_resource.attributes:
        deployment_env = _env_value("DEPLOYMENT_ENVIRONMENT")
        if deployment_env:
            defaults["deployment.environment.name"] = deployment_env
    return env_resource.merge(Resource(defaults)) if defaults else env_resource


def resolve_telemetry_status() -> TelemetryStatus:
    """Inspect current `OTEL_*` environment variables without mutating global SDK state."""
    sdk_disabled = (_env_value("OTEL_SDK_DISABLED") or "").lower() in {"true", "1"}
    base_endpoint = _env_value("OTEL_EXPORTER_OTLP_ENDPOINT")
    traces_endpoint = _env_value("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or base_endpoint
    logs_endpoint = _env_value("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT") or base_endpoint

    traces_exporter = (_env_value("OTEL_TRACES_EXPORTER") or "").lower()
    logs_exporter = (_env_value("OTEL_LOGS_EXPORTER") or "").lower()

    traces_enabled = (
        not sdk_disabled and bool(traces_endpoint) and traces_exporter != "none"
    )
    logs_enabled = not sdk_disabled and bool(logs_endpoint) and logs_exporter != "none"
    headers_configured = any(
        _env_value(name) is not None
        for name in (
            "OTEL_EXPORTER_OTLP_HEADERS",
            "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
            "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
        )
    )
    resource = _build_resource()
    service_name = str(resource.attributes.get("service.name") or DEFAULT_SERVICE_NAME)
    return TelemetryStatus(
        enabled=traces_enabled or logs_enabled,
        sdk_disabled=sdk_disabled,
        traces_enabled=traces_enabled,
        logs_enabled=logs_enabled,
        service_name=service_name,
        traces_endpoint=_sanitize_endpoint(traces_endpoint) if traces_enabled else None,
        logs_endpoint=_sanitize_endpoint(logs_endpoint) if logs_enabled else None,
        headers_configured=headers_configured,
    )


def instrument_fastapi_app(
    app: FastAPI, *, tracer_provider: TracerProvider | None = None
) -> None:
    """Attach OpenTelemetry FastAPI middleware (idempotent, works during lifespan)."""
    if getattr(app, "_is_instrumented_by_opentelemetry", False):
        return
    excluded_urls = (
        None
        if _env_value("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS")
        else DEFAULT_FASTAPI_EXCLUDED_URLS
    )
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=tracer_provider,
        excluded_urls=excluded_urls,
        exclude_spans=["receive", "send"],
    )
    # Rebuild the middleware stack so instrumentation applies even when attached
    # inside FastAPI's lifespan handler (after Starlette's first ASGI call).
    app.middleware_stack = app.build_middleware_stack()


def setup_telemetry(app: FastAPI | None = None) -> TracerProvider | None:
    """Initialize OpenTelemetry providers and instrumentations when configured.

    Safe to call multiple times. Returns the `TracerProvider` when traces are
    enabled, or `None` when telemetry is disabled.
    """
    global \
        _initialized, \
        _tracer_provider, \
        _logger_provider, \
        _log_handler, \
        _instrumented_clients

    if _initialized:
        if app is not None and _tracer_provider is not None:
            instrument_fastapi_app(app, tracer_provider=_tracer_provider)
        return _tracer_provider

    status = resolve_telemetry_status()
    if not status.enabled:
        logger.debug("OpenTelemetry disabled (OTEL_EXPORTER_OTLP_ENDPOINT not set)")
        _initialized = True
        return None

    resource = _build_resource()

    provider: TracerProvider | None = None
    if status.traces_enabled:
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)

        Agent.instrument_all(InstrumentationSettings(version=3))
        HTTPXClientInstrumentor().instrument(tracer_provider=provider)
        # `requests` is used by remote_fetch.py to download remote attachments.
        RequestsInstrumentor().instrument(tracer_provider=provider)
        # `urllib3` is what botocore (boto3) uses for every S3 request.
        URLLib3Instrumentor().instrument(tracer_provider=provider)
        # `asyncpg` is the driver SQLAlchemy uses for every Postgres query.
        AsyncPGInstrumentor().instrument(tracer_provider=provider)
        _instrumented_clients = True
        if app is not None:
            instrument_fastapi_app(app, tracer_provider=provider)

    logger_provider: LoggerProvider | None = None
    if status.logs_enabled:
        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(_QuietUnsupportedOTLPLogExporter())
        )
        set_logger_provider(logger_provider)
        handler = LoggingHandler(level=logging.NOTSET, logger_provider=logger_provider)
        handler.addFilter(_IgnoreInternalLogsFilter())
        logging.getLogger().addHandler(handler)
        _log_handler = handler

    logger.info(
        "OpenTelemetry initialized: service=%s traces=%s logs=%s endpoint=%s",
        status.service_name,
        status.traces_enabled,
        status.logs_enabled,
        status.traces_endpoint or status.logs_endpoint,
    )
    _initialized = True
    _tracer_provider = provider
    _logger_provider = logger_provider
    return provider


def shutdown_telemetry(app: FastAPI | None = None) -> None:
    """Flush and shut down providers and detach instrumentations, if initialized."""
    global \
        _initialized, \
        _tracer_provider, \
        _logger_provider, \
        _log_handler, \
        _instrumented_clients

    if app is not None and getattr(app, "_is_instrumented_by_opentelemetry", False):
        FastAPIInstrumentor.uninstrument_app(app)

    if _instrumented_clients:
        Agent.instrument_all(False)
        for instrumentor in (
            HTTPXClientInstrumentor(),
            RequestsInstrumentor(),
            URLLib3Instrumentor(),
            AsyncPGInstrumentor(),
        ):
            try:
                instrumentor.uninstrument()
            except Exception:
                logger.debug("Failed to uninstrument %s", instrumentor, exc_info=True)
        _instrumented_clients = False

    if _log_handler is not None:
        logging.getLogger().removeHandler(_log_handler)
        _log_handler = None

    if _tracer_provider is not None:
        _tracer_provider.shutdown()
        _tracer_provider = None
    if _logger_provider is not None:
        _logger_provider.shutdown()
        _logger_provider = None

    _initialized = False


@contextlib.contextmanager
def run_span(run_id: str, kind: str) -> Iterator[None]:
    """Root span for one agent run, so its spans and logs share a trace."""
    with tracer.start_as_current_span(
        "run",
        kind=SpanKind.INTERNAL,
        attributes={"korgi.run.id": run_id, "korgi.run.kind": kind},
    ):
        yield


@contextlib.contextmanager
def llm_step_span(*, step: int, model: str) -> Iterator[trace.Span]:
    """Child span for one model step inside a run, carrying TTFT and cache stats."""
    with tracer.start_as_current_span(
        "llm.step",
        kind=SpanKind.INTERNAL,
        attributes={"korgi.llm.step": step, "korgi.llm.model": model},
    ) as span:
        yield span


def record_llm_ttft(ttft_ms: float, *, span: trace.Span | None = None) -> None:
    """Record time-to-first-token (ms) on the given or current OTel span."""
    target = span if span is not None else trace.get_current_span()
    if not target.is_recording():
        return
    target.set_attribute("korgi.llm.ttft_ms", round(max(0.0, float(ttft_ms)), 2))


def record_llm_cache_read(
    cache_read_tokens: int, *, span: trace.Span | None = None
) -> None:
    """Record prompt cache read tokens on the given or current OTel span."""
    target = span if span is not None else trace.get_current_span()
    if not target.is_recording():
        return
    target.set_attribute("korgi.run.cache_read_tokens", max(0, int(cache_read_tokens)))


def record_run_usage(record: RunRecord) -> None:
    """Stamp a run's outcome, tokens and cost on the current (run) span.

    `korgi.run.cost_usd` is the provider cost (OpenRouter's reported cost).
    """
    span = trace.get_current_span()
    if not span.is_recording():
        return
    tokens = {"input": 0, "output": 0, "total": 0}
    cache_read_tokens = 0
    for call in record.usage:
        call_tokens = call.get("tokens") or {}
        for key in tokens:
            tokens[key] += int(call_tokens.get(key) or 0)
        cache_read_tokens += int(call_tokens.get("cacheRead") or 0)
    span.set_attributes(
        {
            "korgi.run.id": record.id,
            "korgi.run.status": record.status,
            "korgi.run.model": record.model or "",
            "korgi.run.cost_usd": float(record.provider_cost_usd),
            "korgi.run.input_tokens": tokens["input"],
            "korgi.run.output_tokens": tokens["output"],
            "korgi.run.total_tokens": tokens["total"],
            "korgi.run.cache_read_tokens": cache_read_tokens,
        }
    )


def record_span_error(exc: BaseException, *, description: str | None = None) -> None:
    """Record exception on current OTEL span and set the span status to ERROR.

    No-op if no active recording span or telemetry is disabled.
    """
    span = trace.get_current_span()
    if not span.is_recording():
        return
    try:
        span.record_exception(exc)
        from opentelemetry.trace.status import Status, StatusCode

        span.set_status(
            Status(
                StatusCode.ERROR,
                description=(description or str(exc))[:2000],
            )
        )
    except Exception:
        # Never let span annotation break error handling paths.
        logger.debug("record_span_error failed to annotate span", exc_info=True)
