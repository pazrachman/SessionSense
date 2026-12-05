import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.events import apply_job_event
from app.main import create_app
from shared.config import Settings
from shared.storage import StorageStub
from tests.stubs import PublisherStub

ALICE_TOKEN = "alice-test-token"
BOB_TOKEN = "bob-test-token"
YOUTUBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        database_path=str(tmp_path / "test.db"),
        max_upload_bytes=1024,
        user_tokens=(("alice", ALICE_TOKEN), ("bob", BOB_TOKEN)),
    )


@pytest.fixture
def publisher(settings) -> PublisherStub:
    return PublisherStub(settings)


@pytest.fixture
def storage(tmp_path) -> StorageStub:
    return StorageStub(tmp_path / "s3")


@pytest.fixture
def client(settings, publisher, storage) -> Iterator[TestClient]:
    app = create_app(settings, publisher=publisher, storage=storage, start_consumer=False)
    with TestClient(app) as test_client:  # runs lifespan: creates the tables
        yield test_client


@pytest.fixture
def db(settings, client) -> Database:
    return client.app.state.db


@pytest.fixture
def alice() -> dict[str, str]:
    return {"Authorization": f"Bearer {ALICE_TOKEN}"}


@pytest.fixture
def bob() -> dict[str, str]:
    return {"Authorization": f"Bearer {BOB_TOKEN}"}


def media_item(**overrides):
    item = {
        "title": "Session 3, full video",
        "youtube_url": YOUTUBE_URL,
        "start_seconds": 0,
        "duration_seconds": 3000,
        "source_type": "media",
        "media_kind": "full_video",
    }
    return {**item, **overrides}


def transcript_item(speakers=("therapist", "client"), **overrides):
    turns = [
        {"speaker": speaker, "start": i * 5.0, "end": i * 5.0 + 4.0, "text": f"Turn {i}"}
        for i, speaker in enumerate(speakers)
    ]
    item = {
        "title": "Session 3, excerpt",
        "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
        "start_seconds": 120,
        "duration_seconds": 60,
        "source_type": "transcript",
        "turns": turns,
    }
    return {**item, **overrides}


def create_job(client, headers, item) -> str:
    response = client.post("/sessions", json={"items": [item]}, headers=headers)
    assert response.status_code == 200, response.text
    job_id = response.json()["results"][0]["job_id"]
    assert job_id
    return job_id


# ---- seeding finished analyses ----------------------------------------

TURNS = [
    {"turn_id": "t1", "speaker": "Speaker 0", "start": 0.0, "end": 3.0, "text": "Were you sad about the move?"},
    {"turn_id": "t2", "speaker": "Speaker 1", "start": 3.5, "end": 8.0, "text": "No, mostly frustrated with the timing."},
    {"turn_id": "t3", "speaker": "Speaker 0", "start": 8.5, "end": 10.0, "text": "And now?"},
    {"turn_id": "t4", "speaker": "Speaker 1", "start": 10.5, "end": 15.2, "text": "Relieved, actually. The new place is quiet."},
    {"turn_id": "t5", "speaker": "Speaker 1", "start": 15.5, "end": 18.0, "text": "My sister visits on Sundays."},
]
ROLES = {"Speaker 0": "therapist", "Speaker 1": "client"}


def event(job_id, **fields):
    return json.dumps({"job_id": job_id, "stage": "analysis", **fields}).encode()


def finish(db, storage, job_id, result, cache_hit=False, llm_calls=1):
    key = f"results/{job_id}.json"
    storage.put_json(key, {"analyzer": "stub", "model": "stub", "prompt_version": "v1",
                           "findings": [], "follow_up_questions": [], "rejected": [], **result})
    return apply_job_event(db, storage, event(job_id, status="finished", reason="done", result_key=key,
                                              cache_hit=cache_hit, analyzer="stub", llm_calls=llm_calls))


def transcribed_media_job(client, headers, db, storage, **overrides) -> str:
    """A media job (start 120 s) whose transcription finished: waiting for roles."""
    item = media_item(**{"start_seconds": 120, "duration_seconds": 60, **overrides})
    job_id = create_job(client, headers, item)
    storage.put_json(f"transcripts/{job_id}.json", {"turns": TURNS})
    apply_job_event(db, storage, json.dumps({
        "job_id": job_id, "stage": "transcription", "status": "finished", "reason": "ok",
        "transcript_key": f"transcripts/{job_id}.json", "cache_hit": False, "transcriber": "stub"}).encode())
    return job_id


def media_job_with_roles(client, headers, db, storage, **overrides) -> str:
    """A transcribed media job with confirmed roles, waiting for analysis."""
    job_id = transcribed_media_job(client, headers, db, storage, **overrides)
    assert client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=headers).status_code == 200
    return job_id
