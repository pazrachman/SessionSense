import json
import uuid
from pathlib import Path

import pytest

from shared.storage import StorageStub
from tests.stubs import PublisherStub


@pytest.fixture
def storage(tmp_path) -> StorageStub:
    stub = StorageStub(tmp_path / "s3")
    stub.ensure_bucket()
    return stub


@pytest.fixture
def publisher() -> PublisherStub:
    return PublisherStub()


@pytest.fixture
def work_root(tmp_path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.fixture
def job_id() -> str:
    return str(uuid.uuid4())


def media_message(job_id, **overrides) -> bytes:
    payload = {
        "job_id": job_id,
        "media_kind": "full_video",
        "start_seconds": 325,
        "duration_seconds": 228,
        "source_key": f"originals/{job_id}/session.mp4",
    }
    payload.update(overrides)
    return json.dumps(payload).encode()


def events(publisher, job_id=None):
    return [
        (m["status"], m["reason"])
        for queue, m in publisher.messages
        if queue == "job.events" and (job_id is None or m["job_id"] == job_id)
    ]


def queued(publisher, queue):
    return [m for q, m in publisher.messages if q == queue]
