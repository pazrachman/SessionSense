import json

import pytest

from app.events import apply_job_event
from shared import queues, tracing
from shared.storage import clip_key
from tests.api.conftest import (
    ALICE_TOKEN,
    ROLES,
    create_job,
    media_item,
    transcribed_media_job,
    transcript_item,
)
from tests.conftest import assert_traceparent, hex_trace_id, span_text

SECRET_TEXT = "SECRET TRANSCRIPT TEXT about my manager"


def named(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


def stored_traceparent(db, job_id, owner="alice"):
    return json.loads(db.get_job(job_id, owner)["trace_context"])["traceparent"]


# ---- submit ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("item", "stage"),
    [
        (media_item(), "media"),
        (transcript_item(), "analysis"),  # roles known: queued for analysis at once
        (transcript_item(speakers=("Speaker 0", "Speaker 1")), "roles"),
    ],
)
def test_submit_span_context_is_stored_with_the_job(client, alice, db, span_exporter, item, stage):
    job_id = create_job(client, alice, item)
    (submit,) = named(span_exporter, "job.submit")
    assert (submit.attributes["job_id"], submit.attributes["stage"]) == (job_id, stage)
    assert_traceparent(stored_traceparent(db, job_id), submit.context.trace_id, submit.context.span_id)


def test_one_submit_span_per_created_job(client, alice, span_exporter):
    response = client.post("/sessions", headers=alice,
                           json={"items": [media_item(), {"source_type": "nope"}, media_item()]})
    job_ids = [r["job_id"] for r in response.json()["results"] if r["job_id"]]
    spans = named(span_exporter, "job.submit")
    assert sorted(s.attributes["job_id"] for s in spans) == sorted(job_ids)
    assert len({s.context.trace_id for s in spans}) == 2


def test_known_roles_transcript_queues_analysis_in_the_submit_trace(client, alice, db, publisher, span_exporter):
    job_id = create_job(client, alice, transcript_item())
    (submit,) = named(span_exporter, "job.submit")
    (publish,) = named(span_exporter, f"{queues.ANALYSIS_JOBS} publish")
    assert publish.parent.span_id == submit.context.span_id

    queued_at = db.get_job(job_id, "alice")["analysis_queued_at"]
    assert publish.attributes["job.queued_at"] == queued_at
    headers = publisher.headers[-1]
    assert headers["x-queued-at"] == queued_at
    assert headers["traceparent"].split("-")[1] == hex_trace_id(submit)


# ---- roles ----------------------------------------------------------------------


def test_confirm_roles_span_links_to_submit_and_parents_the_analysis_message(
    client, alice, db, storage, publisher, span_exporter
):
    job_id = transcribed_media_job(client, alice, db, storage)
    submit_traceparent = stored_traceparent(db, job_id)
    span_exporter.clear()

    assert client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=alice).status_code == 200
    (roles,) = named(span_exporter, "job.confirm_roles")
    (publish,) = named(span_exporter, f"{queues.ANALYSIS_JOBS} publish")

    assert (roles.attributes["job_id"], roles.attributes["stage"]) == (job_id, "roles")
    assert roles.parent is None  # a new trace for this request...
    (link,) = roles.links  # ...linked to the job's submit span
    assert_traceparent(submit_traceparent, link.context.trace_id, link.context.span_id)
    assert publish.parent.span_id == roles.context.span_id

    queued_at = db.get_job(job_id, "alice")["analysis_queued_at"]
    assert roles.attributes["job.analysis_queued_at"] == queued_at
    assert publish.attributes["job.queued_at"] == queued_at
    assert publisher.headers[-1]["x-queued-at"] == queued_at


@pytest.mark.parametrize("stored", [None, "not json"])
def test_confirm_roles_without_usable_stored_context(client, alice, db, storage, span_exporter, stored):
    job_id = transcribed_media_job(client, alice, db, storage)
    with db.transaction() as conn:  # e.g. a job created before tracing existed
        conn.execute("UPDATE jobs SET trace_context = ? WHERE job_id = ?", (stored, job_id))
    assert client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=alice).status_code == 200
    (roles,) = named(span_exporter, "job.confirm_roles")
    assert list(roles.links) == []


def test_analysis_worker_span_records_wait_since_analysis_queued(client, alice, db, storage, publisher, span_exporter):
    job_id = transcribed_media_job(client, alice, db, storage)
    client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=alice)
    (queue, payload), headers = publisher.messages[-1], publisher.headers[-1]
    assert queue == queues.ANALYSIS_JOBS

    tracing.run_traced(queue, headers, json.dumps(payload).encode(), lambda _body: None)  # as the worker does
    (publish,) = named(span_exporter, f"{queues.ANALYSIS_JOBS} publish")
    (worker,) = named(span_exporter, f"{queues.ANALYSIS_JOBS} process")
    assert worker.parent.span_id == publish.context.span_id
    assert worker.attributes["job.queued_at"] == db.get_job(job_id, "alice")["analysis_queued_at"]
    assert "worker.started_at" in worker.attributes
    assert worker.attributes["job.queue_wait_seconds"] >= 0


# ---- media upload -----------------------------------------------------------


def test_upload_span_links_to_submit_and_parents_the_media_message(client, alice, db, span_exporter):
    job_id = create_job(client, alice, media_item())
    (submit,) = named(span_exporter, "job.submit")
    response = client.post(f"/jobs/{job_id}/media", headers=alice,
                           files={"file": ("private-name.mp4", b"data", "video/mp4")})
    assert response.status_code == 202, response.text

    (upload,) = named(span_exporter, "job.upload_media")
    (publish,) = named(span_exporter, f"{queues.MEDIA_JOBS} publish")
    assert (upload.attributes["job_id"], upload.attributes["stage"]) == (job_id, "media")
    (link,) = upload.links
    assert link.context.span_id == submit.context.span_id
    assert publish.parent.span_id == upload.context.span_id
    text = span_text(upload) + span_text(publish)
    assert "private-name" not in text and "originals/" not in text


# ---- whole flow -------------------------------------------------------------


@pytest.fixture
def full_flow(client, alice, db, storage, publisher, span_exporter):
    """Submit -> roles -> analysis worker -> job.events back to the API, all traced."""
    item = transcript_item(speakers=("Speaker 0", "Speaker 1"))
    item["turns"][1]["text"] = SECRET_TEXT
    job_id = create_job(client, alice, item)
    assert client.post(f"/jobs/{job_id}/roles", headers=alice,
                       json={"Speaker 0": "therapist", "Speaker 1": "client"}).status_code == 200

    def analysis_worker(_body):
        event = {"job_id": job_id, "stage": "analysis", "status": "running", "reason": "Analysis started."}
        publisher.publish(queues.JOB_EVENTS, event)

    (queue, payload), headers = publisher.messages[-1], publisher.headers[-1]
    tracing.run_traced(queue, headers, json.dumps(payload).encode(), analysis_worker)
    (_, event), event_headers = publisher.messages[-1], publisher.headers[-1]
    tracing.run_traced(queues.JOB_EVENTS, event_headers, json.dumps(event).encode(),
                       lambda body: apply_job_event(db, storage, body))
    return job_id


def test_flow_is_one_trace_after_roles(full_flow, span_exporter):
    roles = named(span_exporter, "job.confirm_roles")[0]
    for name in (f"{queues.ANALYSIS_JOBS} publish", f"{queues.ANALYSIS_JOBS} process",
                 f"{queues.JOB_EVENTS} publish", f"{queues.JOB_EVENTS} process"):
        (span,) = named(span_exporter, name)
        assert span.context.trace_id == roles.context.trace_id, name
    (events_consumer,) = named(span_exporter, f"{queues.JOB_EVENTS} process")
    assert events_consumer.attributes["job.status"] == "running"


def test_every_span_has_job_id_and_stage(full_flow, span_exporter):
    spans = span_exporter.get_finished_spans()
    assert len(spans) >= 6
    for span in spans:
        assert span.attributes["job_id"] == full_flow, span.name
        assert span.attributes["stage"] in tracing.STAGES, span.name


def test_no_transcript_text_keys_or_tokens_in_spans(full_flow, span_exporter):
    text = " ".join(span_text(s) for s in span_exporter.get_finished_spans())
    for secret in (SECRET_TEXT, "my manager", ALICE_TOKEN, "Bearer", "transcripts/", ".confirmed.json"):
        assert secret not in text


def test_clip_url_never_in_spans(client, alice, db, storage, span_exporter):
    job_id = transcribed_media_job(client, alice, db, storage)
    storage.upload_bytes(b"fake mp4", clip_key(job_id), "video/mp4")
    url = client.get(f"/jobs/{job_id}/clip-link", params={"turn_id": "t2"}, headers=alice).json()["url"]
    text = " ".join(span_text(s) for s in span_exporter.get_finished_spans())
    assert url not in text and "stub://" not in text and "clips/" not in text
