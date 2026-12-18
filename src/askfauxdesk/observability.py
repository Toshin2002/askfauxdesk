"""Structured JSON logs and OpenTelemetry tracing.

Logs: one JSON object per line on stderr, each carrying the current request's request_id,
trace_id, user and role (from a per-request context set by the API middleware).

Traces: one trace per request with a span per pipeline stage (rewrite, route, retrieve,
rerank, gate, generate). Spans go to an OTLP endpoint (e.g. Jaeger) when
OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise OpenTelemetry's no-op tracer is used and
only the logs remain.

Spans are created with an explicit parent (never "attached" as the current span) because
a streamed answer is produced across several threads, where attach/detach would break.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

SERVICE_NAME = "askfauxdesk"
logger = logging.getLogger("askfauxdesk")
tracer = trace.get_tracer(SERVICE_NAME)

# Per-request fields shared by every log line. A dict (not separate vars) so the auth
# dependency, which runs in a worker thread with a *copy* of the context, can add the
# user to the same object the middleware created.
_request: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "askfauxdesk_request", default=None
)


def new_request_context(request_id: str) -> contextvars.Token:
    return _request.set({"request_id": request_id})


def reset_request_context(token: contextvars.Token) -> None:
    _request.reset(token)


def update_request_context(**fields: Any) -> None:
    ctx = _request.get()
    if ctx is not None:
        ctx.update(fields)


def request_context() -> dict[str, Any]:
    return dict(_request.get() or {})


# --------------------------------------------------------------------------- JSON logs


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
            **request_context(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever sys.stderr is now (not the one at startup), e.g. under pytest."""

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:
        pass


def configure_logging(level: str | None = None) -> None:
    """JSON lines on stderr for the askfauxdesk logger (LOG_LEVEL, default INFO)."""
    handler = _StderrHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers[:] = [handler]
    logger.setLevel((level or os.environ.get("LOG_LEVEL") or "INFO").upper())
    logger.propagate = False


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, event, extra={"fields": fields})


# --------------------------------------------------------------------------- tracing


def configure_tracing() -> bool:
    """Export spans over OTLP/HTTP if OTEL_EXPORTER_OTLP_ENDPOINT is set; True if enabled."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # reads the env var
    trace.set_tracer_provider(provider)
    return True


def _attribute(value: Any) -> Any:
    """OpenTelemetry attributes must be primitives or lists of one primitive type."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Sequence) and all(isinstance(v, (str, int, float)) for v in value):
        return list(value)
    return json.dumps(value, default=str)


class Stage:
    """One pipeline stage: a span plus a JSON log line, sharing the same attributes."""

    def __init__(self, name: str, span: trace.Span) -> None:
        self.name = name
        self.span = span
        self.fields: dict[str, Any] = {}

    def set(self, **fields: Any) -> None:
        for key, value in fields.items():
            if value is None:
                continue
            self.fields[key] = value
            self.span.set_attribute(key, _attribute(value))


class Trace:
    """The root span of one request and its stages."""

    def __init__(self, name: str, **attributes: Any) -> None:
        self.root = tracer.start_span(name)
        self.context = trace.set_span_in_context(self.root)
        span_context = self.root.get_span_context()
        self.trace_id = f"{span_context.trace_id:032x}" if span_context.is_valid else None
        if self.trace_id:
            update_request_context(trace_id=self.trace_id)
        for key, value in attributes.items():
            if value is not None:
                self.root.set_attribute(key, _attribute(value))
        self.request_id = request_context().get("request_id")
        if self.request_id:
            self.root.set_attribute("request_id", self.request_id)

    @contextmanager
    def stage(self, name: str, **fields: Any) -> Iterator[Stage]:
        span = tracer.start_span(name, context=self.context)
        stage = Stage(name, span)
        stage.set(**fields)
        start = time.perf_counter()
        try:
            yield stage
        except Exception as err:
            span.record_exception(err)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(err)))
            stage.fields["error"] = str(err)
            raise
        finally:
            duration = round((time.perf_counter() - start) * 1000, 1)
            span.end()
            log_event("stage", stage=name, duration_ms=duration, **stage.fields)

    def end(self, **attributes: Any) -> None:
        for key, value in attributes.items():
            if value is not None:
                self.root.set_attribute(key, _attribute(value))
        self.root.end()


# --------------------------------------------------------------------------- cost


def cost_usd(input_tokens: int | None, output_tokens: int | None) -> float | None:
    """Estimated cost at list price (LLM_PRICE_*_PER_M; the main LLM's price)."""
    if input_tokens is None and output_tokens is None:
        return None
    price_in = float(os.environ.get("LLM_PRICE_INPUT_PER_M") or 0.33)
    price_out = float(os.environ.get("LLM_PRICE_OUTPUT_PER_M") or 0.71)
    return round(((input_tokens or 0) * price_in + (output_tokens or 0) * price_out) / 1e6, 8)
