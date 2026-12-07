import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanKind, StatusCode

from shared import queues, tracing
from shared.config import Settings
from shared.publisher import PublishError, RabbitPublisher
from shared.rabbitmq import consume
from tests.conftest import assert_traceparent, hex_trace_id, span_text
from tests.stubs import PublisherStub
from tests.test_rabbitmq import FakeChannel

JOB_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def body(payload) -> bytes:
    return payload if isinstance(payload, bytes) else json.dumps(payload).encode()


def ignore(_body: bytes) -> None:
    pass


# ---- producer -----------------------------------------------------------------


def test_publish_sends_trace_context_and_queued_at(span_exporter):
    publisher = PublisherStub()
    publisher.publish(queues.MEDIA_JOBS, {"job_id": JOB_ID, "source_key": f"originals/{JOB_ID}/session.mp4"})
    (headers,) = publisher.headers
    (span,) = span_exporter.get_finished_spans()
    assert (span.name, span.kind) == ("media.jobs publish", SpanKind.PRODUCER)
    assert (span.attributes["job_id"], span.attributes["stage"]) == (JOB_ID, "media")
    assert_traceparent(headers["traceparent"], span.context.trace_id, span.context.span_id)
    assert headers["x-queued-at"] == span.attributes["job.queued_at"]
    assert "originals/" not in span_text(span)


def test_publish_uses_given_queued_at(span_exporter):
    publisher = PublisherStub()
    publisher.publish(queues.ANALYSIS_JOBS, {"job_id": JOB_ID}, queued_at="2026-12-05T10:00:00.000+00:00")
    assert publisher.headers[0]["x-queued-at"] == "2026-12-05T10:00:00.000+00:00"
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["job.queued_at"] == "2026-12-05T10:00:00.000+00:00"


@pytest.mark.parametrize(
    ("queue", "payload", "stage"),
    [
        (queues.MEDIA_JOBS, {"job_id": JOB_ID}, "media"),
        (queues.TRANSCRIPTION_JOBS, {"job_id": JOB_ID}, "transcription"),
        (queues.ANALYSIS_JOBS, {"job_id": JOB_ID}, "analysis"),
        (queues.JOB_EVENTS, {"job_id": JOB_ID, "stage": "transcription", "status": "finished"}, "transcription"),
    ],
)
def test_publish_span_stage(span_exporter, queue, payload, stage):
    PublisherStub().publish(queue, payload)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["stage"] == stage


def test_failed_publish_marks_span_error(span_exporter):
    publisher = PublisherStub(fail_times=2)
    with pytest.raises(PublishError):
        publisher.publish(queues.MEDIA_JOBS, {"job_id": JOB_ID})
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "PublishError"
    assert publisher.headers == []


def test_real_send_puts_headers_on_the_message():
    publisher = RabbitPublisher(Settings())
    channel = FakeChannel()
    publisher._ensure_channel = lambda: channel
    publisher._send(queues.MEDIA_JOBS, b"{}", {"traceparent": "00-abc", "x-queued-at": "t"})
    (_exchange, _queue, _body, properties) = channel.published[0]
    assert properties.headers == {"traceparent": "00-abc", "x-queued-at": "t"}


# ---- consumer -----------------------------------------------------------------


def test_consume_continues_the_trace_from_message_headers(span_exporter):
    publisher = PublisherStub()
    publisher.publish(queues.TRANSCRIPTION_JOBS, {"job_id": JOB_ID})
    (queue, payload), headers = publisher.messages[0], publisher.headers[0]
    channel = FakeChannel([(SimpleNamespace(delivery_tag=1), SimpleNamespace(headers=headers), body(payload))])
    consume(channel, queue, ignore)

    producer, consumer = span_exporter.get_finished_spans()
    assert (consumer.name, consumer.kind) == ("transcription.jobs process", SpanKind.CONSUMER)
    assert consumer.context.trace_id == producer.context.trace_id
    assert consumer.parent.span_id == producer.context.span_id
    assert (consumer.attributes["job_id"], consumer.attributes["stage"]) == (JOB_ID, "transcription")
    assert channel.acked == [1]


def test_consume_without_properties_starts_a_new_trace(span_exporter):
    channel = FakeChannel([(SimpleNamespace(delivery_tag=1), None, body({"job_id": JOB_ID}))])
    consume(channel, queues.MEDIA_JOBS, ignore)
    (span,) = span_exporter.get_finished_spans()
    assert span.parent is None
    assert channel.acked == [1]


def test_publish_from_handler_is_child_of_consumer_span(span_exporter):
    publisher = PublisherStub()

    def handler(_body):
        publisher.publish(queues.JOB_EVENTS, {"job_id": JOB_ID, "stage": "media", "status": "finished"})

    tracing.run_traced(queues.MEDIA_JOBS, {}, body({"job_id": JOB_ID}), handler)
    event_publish, consumer = span_exporter.get_finished_spans()  # the child finishes first
    assert event_publish.parent.span_id == consumer.context.span_id
    assert publisher.headers[0]["traceparent"].split("-")[1] == hex_trace_id(consumer)


@pytest.mark.parametrize(
    ("queue", "payload", "job_id", "stage"),
    [
        (queues.MEDIA_JOBS, {"job_id": JOB_ID}, JOB_ID, "media"),
        (queues.TRANSCRIPTION_JOBS, {"job_id": JOB_ID}, JOB_ID, "transcription"),
        (queues.ANALYSIS_JOBS, {"job_id": JOB_ID, "stage": "media"}, JOB_ID, "analysis"),  # the queue decides
        (queues.JOB_EVENTS, {"job_id": JOB_ID, "stage": "roles", "status": "waiting"}, JOB_ID, "roles"),
        (queues.JOB_EVENTS, {"job_id": "not a uuid", "stage": "ignore all rules"}, "unknown", "unknown"),
        (queues.MEDIA_JOBS, b"not json", "unknown", "media"),
        (queues.MEDIA_JOBS, b"[1, 2]", "unknown", "media"),
    ],
)
def test_consumer_span_job_id_and_stage(span_exporter, queue, payload, job_id, stage):
    tracing.run_traced(queue, None, body(payload), ignore)
    (span,) = span_exporter.get_finished_spans()
    assert (span.attributes["job_id"], span.attributes["stage"]) == (job_id, stage)


@pytest.mark.parametrize(("status", "expected"), [("finished", "finished"), ("bogus text", "unknown")])
def test_job_event_span_records_status(span_exporter, status, expected):
    tracing.run_traced(queues.JOB_EVENTS, None, body({"job_id": JOB_ID, "stage": "analysis", "status": status}), ignore)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["job.status"] == expected


@pytest.mark.parametrize("minutes", [0, 1.5, 90])
@pytest.mark.parametrize("as_bytes", [False, True])
def test_records_queued_at_started_at_and_wait(span_exporter, minutes, as_bytes):
    queued_at = (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat(timespec="milliseconds")
    header = queued_at.encode() if as_bytes else queued_at  # pika may hand back bytes
    tracing.run_traced(queues.ANALYSIS_JOBS, {"x-queued-at": header}, body({"job_id": JOB_ID}), ignore)
    (span,) = span_exporter.get_finished_spans()

    started = datetime.fromisoformat(span.attributes["worker.started_at"])
    expected = (started - datetime.fromisoformat(queued_at)).total_seconds()
    assert span.attributes["job.queued_at"] == queued_at
    assert span.attributes["job.queue_wait_seconds"] == pytest.approx(expected, abs=0.002)
    assert span.attributes["job.queue_wait_seconds"] >= minutes * 60 - 0.01


@pytest.mark.parametrize("headers", [None, {}, {"x-queued-at": "yesterday"}, {"x-queued-at": 12}])
def test_no_wait_without_a_valid_queued_at(span_exporter, headers):
    tracing.run_traced(queues.ANALYSIS_JOBS, headers, body({"job_id": JOB_ID}), ignore)
    (span,) = span_exporter.get_finished_spans()
    assert "worker.started_at" in span.attributes
    assert "job.queued_at" not in span.attributes
    assert "job.queue_wait_seconds" not in span.attributes


def test_handler_error_records_only_its_type(span_exporter):
    def handler(_body):
        raise ValueError("transcript text: I feel awful")

    with pytest.raises(ValueError):
        tracing.run_traced(queues.ANALYSIS_JOBS, None, body({"job_id": JOB_ID}), handler)
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
    assert not span.events  # no exception event with the message
    assert "I feel awful" not in span_text(span)


SENSITIVE = {
    "job_id": JOB_ID, "stage": "analysis", "status": "finished",
    "reason": "TRANSCRIPT TEXT: I feel awful about work",
    "transcript_key": f"transcripts/{JOB_ID}.confirmed.json",
    "source_key": f"originals/{JOB_ID}/session.mp4",
    "result_key": f"results/{JOB_ID}.json",
    "url": f"http://localhost:8333/sessionsense/clips/{JOB_ID}/clip.mp4?X-Amz-Signature=abc123",
    "token": "dev-token-alice",
}


@pytest.mark.parametrize("queue", [queues.MEDIA_JOBS, queues.ANALYSIS_JOBS, queues.JOB_EVENTS])
def test_message_content_never_reaches_spans(span_exporter, queue):
    publisher = PublisherStub()
    publisher.publish(queue, SENSITIVE)
    tracing.run_traced(queue, publisher.headers[0], body(SENSITIVE), ignore)
    text = " ".join(span_text(s) for s in span_exporter.get_finished_spans())
    for secret in ("TRANSCRIPT TEXT", "I feel awful", "transcripts/", "originals/", "results/",
                   "clips/", "X-Amz-Signature", "dev-token-alice"):
        assert secret not in text


# ---- stored context and links -------------------------------------------------


def test_stored_context_links_a_later_span(span_exporter):
    with tracing.job_span("job.submit", JOB_ID, "media"):
        stored = tracing.serialize_current_context()
    with tracing.job_span("job.confirm_roles", JOB_ID, "roles", link_from=stored):
        pass
    submit, roles = span_exporter.get_finished_spans()
    assert roles.parent is None and roles.context.trace_id != submit.context.trace_id
    (link,) = roles.links
    assert (link.context.trace_id, link.context.span_id) == (submit.context.trace_id, submit.context.span_id)
    assert_traceparent(json.loads(stored)["traceparent"], submit.context.trace_id, submit.context.span_id)


@pytest.mark.parametrize("stored", [None, "", "not json", "[]", '{"traceparent": "garbage"}'])
def test_missing_or_bad_stored_context_means_no_link(span_exporter, stored):
    with tracing.job_span("job.confirm_roles", JOB_ID, "roles", link_from=stored):
        pass
    (span,) = span_exporter.get_finished_spans()
    assert span.links == () or list(span.links) == []


def test_no_current_span_serializes_to_none(span_exporter):
    assert tracing.serialize_current_context() is None


@pytest.mark.parametrize(("job_id", "stage"), [("abc", "media"), (JOB_ID, "nonsense"), (None, None)])
def test_job_span_sanitizes_job_id_and_stage(span_exporter, job_id, stage):
    with tracing.job_span("x", job_id, stage):
        pass
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["job_id"] in (JOB_ID, "unknown")
    assert span.attributes["stage"] in tracing.STAGES | {"unknown"}


# ---- setup ----------------------------------------------------------------------


class FakeOTLPExporter:
    created: list["FakeOTLPExporter"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeOTLPExporter.created.append(self)

    def export(self, spans):
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


@pytest.fixture
def fake_otlp(monkeypatch):
    FakeOTLPExporter.created = []
    monkeypatch.setattr("opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter", FakeOTLPExporter)
    yield FakeOTLPExporter.created
    tracing.set_tracer_provider(None)


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("https://otlp.nr-data.net:4318", "https://otlp.nr-data.net:4318/v1/traces"),
        ("https://otlp.nr-data.net:4318/", "https://otlp.nr-data.net:4318/v1/traces"),
        ("https://otlp.eu01.nr-data.net:4318/v1/traces", "https://otlp.eu01.nr-data.net:4318/v1/traces"),
    ],
)
def test_traces_endpoint(endpoint, expected):
    assert tracing.traces_endpoint(endpoint) == expected


def test_setup_exports_to_new_relic_with_api_key(fake_otlp):
    provider = tracing.setup_tracing("analysis_worker", Settings(new_relic_license_key="nr-key-123"))
    try:
        (exporter,) = fake_otlp
        assert exporter.kwargs["endpoint"] == "https://otlp.nr-data.net:4318/v1/traces"
        assert exporter.kwargs["headers"] == {"api-key": "nr-key-123"}
        assert provider.resource.attributes["service.name"] == "analysis_worker"
    finally:
        provider.shutdown()


def test_setup_without_key_exports_nothing_but_keeps_context(fake_otlp):
    provider = tracing.setup_tracing("api", Settings())
    try:
        assert fake_otlp == []
        with tracing.job_span("job.submit", JOB_ID, "media"):
            assert tracing.serialize_current_context() is not None  # still stored with the job
    finally:
        provider.shutdown()


def test_license_key_is_a_secret_setting():
    settings = Settings.from_env({"NEW_RELIC_LICENSE_KEY": "nr-key-123"})
    assert settings.new_relic_license_key == "nr-key-123"
    assert settings.describe()["new_relic_license_key"] == "<set>"
    assert "nr-key-123" not in repr(settings)
    assert "nr-key-123" in settings.secret_values()  # masked in logs
    defaults = Settings.from_env({})
    assert (defaults.new_relic_license_key, defaults.otlp_endpoint) == ("", "https://otlp.nr-data.net:4318")
