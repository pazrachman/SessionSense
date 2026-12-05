from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.db import Database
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
