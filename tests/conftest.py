from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from shared import tracing


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    """Collects every span the code under test finishes."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.set_tracer_provider(provider)
    try:
        yield exporter
    finally:
        tracing.set_tracer_provider(None)
        provider.shutdown()


def span_text(span: ReadableSpan) -> str:
    """Everything a span would export as text: name, attributes, status, events, links."""
    parts = [span.name, repr(dict(span.attributes or {})), span.status.description or ""]
    parts += [event.name + repr(dict(event.attributes or {})) for event in span.events]
    parts += [repr(dict(link.attributes or {})) for link in span.links]
    return " ".join(parts)


def hex_trace_id(span: ReadableSpan) -> str:
    return format(span.context.trace_id, "032x")


def hex_span_id(span: ReadableSpan) -> str:
    return format(span.context.span_id, "016x")


def assert_traceparent(traceparent: str, trace_id: int, span_id: int) -> None:
    """Check a W3C traceparent by its ids and the sampled flag only.

    Other flag bits may vary: newer SDKs also set 0x02 (random trace-id), so
    the flags are "03" rather than "01".
    """
    version, trace_hex, span_hex, flags = traceparent.split("-")
    assert version == "00"
    assert (trace_hex, span_hex) == (format(trace_id, "032x"), format(span_id, "016x"))
    assert int(flags, 16) & 0x01, f"sampled flag not set in {traceparent!r}"
