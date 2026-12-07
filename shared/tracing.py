"""OpenTelemetry tracing: OTLP export to New Relic, W3C trace context in RabbitMQ headers.

Spans are created by hand (no auto-instrumentation), so every span carries
``job_id`` and ``stage`` and nothing else gets in by accident. Only allow-listed
attributes are recorded: ids, stages, statuses, queue names and timings. Never
transcript text, object keys, tokens, URLs or exception messages.

Without NEW_RELIC_LICENSE_KEY spans are still created (so trace context
propagates and is stored with each job) but nothing is exported.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Link, Span, SpanContext, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from shared import queues
from shared.config import Settings

logger = logging.getLogger(__name__)

TRACER_NAME = "sessionsense"
QUEUED_AT_HEADER = "x-queued-at"
TRACES_PATH = "/v1/traces"
UNKNOWN = "unknown"

QUEUE_STAGES = {
    queues.MEDIA_JOBS: "media",
    queues.TRANSCRIPTION_JOBS: "transcription",
    queues.ANALYSIS_JOBS: "analysis",
}
STAGES = frozenset({"media", "transcription", "roles", "analysis"})
STATUSES = frozenset({"waiting", "running", "finished", "failed"})
_JOB_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

_propagator = TraceContextTextMapPropagator()
_provider: Any = None  # set by setup_tracing / tests; falls back to the global (no-op) provider

MessageHandler = Callable[[bytes], None]


# ---- setup ------------------------------------------------------------------


def traces_endpoint(base: str) -> str:
    """OTLP/HTTP endpoint for traces: https://otlp.nr-data.net:4318 -> .../v1/traces."""
    base = base.rstrip("/")
    return base if base.endswith(TRACES_PATH) else base + TRACES_PATH


def set_tracer_provider(provider: Any) -> None:
    """Use ``provider`` for all spans (None: back to the global one). Tests use this."""
    global _provider
    _provider = provider


def tracer() -> trace.Tracer:
    provider = _provider if _provider is not None else trace.get_tracer_provider()
    return provider.get_tracer(TRACER_NAME)


def setup_tracing(service_name: str, settings: Settings, exporter: Any = None) -> Any:
    """Create this service's tracer provider; call ``shutdown()`` on it at exit to flush.

    Exports by OTLP/HTTP to ``settings.otlp_endpoint`` with the New Relic
    ``api-key`` header, or exports nothing when the license key is empty.
    """
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter is None and settings.new_relic_license_key:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(
            endpoint=traces_endpoint(settings.otlp_endpoint),
            headers={"api-key": settings.new_relic_license_key},
            timeout=10,
        )
    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))
        logger.info("Tracing: exporting spans by OTLP to %s", traces_endpoint(settings.otlp_endpoint))
    else:
        logger.info("Tracing: NEW_RELIC_LICENSE_KEY is empty, spans are not exported")
    set_tracer_provider(provider)
    return provider


# ---- helpers ----------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def safe_job_id(value: Any) -> str:
    return value if isinstance(value, str) and _JOB_ID.match(value) else UNKNOWN


def safe_stage(value: Any) -> str:
    return value if value in STAGES else UNKNOWN


def message_stage(queue: str, payload: Mapping[str, Any]) -> str:
    """Pipeline queues imply the stage; job.events messages carry it."""
    if queue in QUEUE_STAGES:
        return QUEUE_STAGES[queue]
    return safe_stage(payload.get("stage"))


def _mark_error(span: Span, exc: BaseException) -> None:
    # Only the exception type: messages may contain text, keys or URLs.
    span.set_attribute("error.type", type(exc).__name__)
    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))


def current_carrier() -> dict[str, str]:
    """W3C trace context (traceparent, tracestate) of the current span."""
    carrier: dict[str, str] = {}
    _propagator.inject(carrier)
    return carrier


def serialize_current_context() -> str | None:
    """The current trace context as JSON, to store with a job; None if there is none."""
    carrier = current_carrier()
    return json.dumps(carrier) if carrier else None


def stored_span_context(stored: str | None) -> SpanContext | None:
    """Span context from ``serialize_current_context`` output; None if missing or invalid."""
    if not stored:
        return None
    try:
        carrier = json.loads(stored)
    except ValueError:
        return None
    if not isinstance(carrier, dict):
        return None
    ctx = _propagator.extract({str(k): str(v) for k, v in carrier.items()})
    span_context = trace.get_current_span(ctx).get_span_context()
    return span_context if span_context.is_valid else None


def _wait_seconds(queued_at: str, started: datetime) -> float | None:
    try:
        queued = datetime.fromisoformat(queued_at)
    except (TypeError, ValueError):
        return None
    if queued.tzinfo is None:
        queued = queued.replace(tzinfo=UTC)
    return round((started - queued).total_seconds(), 3)


# ---- spans ------------------------------------------------------------------


@contextmanager
def job_span(
    name: str,
    job_id: str,
    stage: str,
    *,
    link_from: str | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: Mapping[str, str | int | float | bool] | None = None,
    context: Any = None,
) -> Iterator[Span]:
    """A span for one job. ``link_from`` is a stored trace context to link to
    (e.g. the job's submit span), so later requests are connected to it."""
    links = []
    linked = stored_span_context(link_from)
    if linked is not None:
        links.append(Link(linked, {"link.reason": "job.submit"}))
    attrs: dict[str, Any] = {"job_id": safe_job_id(job_id), "stage": safe_stage(stage), **(attributes or {})}
    with tracer().start_as_current_span(
        name, context=context, kind=kind, links=links, attributes=attrs,
        record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            _mark_error(span, exc)
            raise


@contextmanager
def publish_span(queue: str, payload: Mapping[str, Any], queued_at: str | None = None) -> Iterator[dict[str, str]]:
    """PRODUCER span for one message; yields the AMQP headers to send with it
    (trace context plus ``x-queued-at``)."""
    queued_at = queued_at or now_iso()
    with job_span(
        f"{queue} publish", payload.get("job_id"), message_stage(queue, payload), kind=SpanKind.PRODUCER,
        attributes={"messaging.system": "rabbitmq", "messaging.destination.name": queue,
                    "job.queued_at": queued_at},
    ):
        headers = {QUEUED_AT_HEADER: queued_at}
        _propagator.inject(headers)
        yield headers


def _header_carrier(headers: Mapping[Any, Any] | None) -> dict[str, str]:
    carrier: dict[str, str] = {}
    for key, value in (headers or {}).items():
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        if isinstance(value, str):
            carrier[str(key)] = value
    return carrier


def _describe(queue: str, body: bytes) -> tuple[str, str, dict[str, str]]:
    """job_id, stage and (job.events only) status from a message, validated so no
    free text reaches a span."""
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        payload = None
    if not isinstance(payload, dict):
        return UNKNOWN, QUEUE_STAGES.get(queue, UNKNOWN), {}
    extra = {}
    if queue == queues.JOB_EVENTS:
        status = payload.get("status")
        extra["job.status"] = status if status in STATUSES else UNKNOWN
    return safe_job_id(payload.get("job_id")), message_stage(queue, payload), extra


def run_traced(queue: str, headers: Mapping[Any, Any] | None, body: bytes, handler: MessageHandler) -> None:
    """Run ``handler(body)`` in a CONSUMER span that continues the trace from the
    message headers. Call it on the thread that runs the handler."""
    carrier = _header_carrier(headers)
    parent = _propagator.extract(carrier)
    started = datetime.now(UTC)
    job_id, stage, extra = _describe(queue, body)
    attributes: dict[str, Any] = {
        "messaging.system": "rabbitmq", "messaging.destination.name": queue,
        "worker.started_at": started.isoformat(timespec="milliseconds"), **extra,
    }
    queued_at = carrier.get(QUEUED_AT_HEADER)
    wait = _wait_seconds(queued_at, started) if queued_at else None
    if wait is not None:
        attributes["job.queued_at"] = queued_at
        attributes["job.queue_wait_seconds"] = wait
    with job_span(f"{queue} process", job_id, stage, kind=SpanKind.CONSUMER, attributes=attributes,
                  context=parent):
        handler(body)
