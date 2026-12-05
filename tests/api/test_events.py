import json
import uuid

import pytest

from app.events import InvalidJobEvent, apply_job_event
from tests.api.conftest import create_job, media_item


def event(job_id, stage="transcription", status="running", reason="Transcribing audio"):
    return json.dumps({"job_id": job_id, "stage": stage, "status": status, "reason": reason}).encode()


@pytest.mark.parametrize(
    ("stage", "status", "reason"),
    [
        ("media", "running", "Downloading"),
        ("transcription", "running", None),
        ("roles", "waiting", "Confirm speaker roles"),
        ("analysis", "running", "Analyzing"),
        ("analysis", "failed", "LLM quota exceeded"),
    ],
)
def test_event_updates_job_status(client, alice, db, storage, stage, status, reason):
    job_id = create_job(client, alice, media_item())
    assert apply_job_event(db, storage, event(job_id, stage, status, reason)) is True

    body = client.get(f"/jobs/{job_id}", headers=alice).json()
    assert (body["stage"], body["status"], body["status_reason"]) == (stage, status, reason)


def test_event_for_unknown_job_is_ignored(db, storage):
    assert apply_job_event(db, storage, event(str(uuid.uuid4()))) is False


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff\xfe",
        json.dumps({"stage": "media", "status": "running"}).encode(),
        json.dumps({"job_id": "nope", "stage": "media", "status": "running"}).encode(),
        json.dumps({"job_id": str(uuid.uuid4()), "stage": "upload", "status": "running"}).encode(),
        json.dumps({"job_id": str(uuid.uuid4()), "stage": "media", "status": "done"}).encode(),
        json.dumps(["a", "list"]).encode(),
    ],
)
def test_invalid_event_raises(db, storage, body):
    with pytest.raises(InvalidJobEvent):
        apply_job_event(db, storage, body)
