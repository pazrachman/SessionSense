import logging
import uuid

import pytest

from app.routes import media_fragment
from shared.config import Settings
from shared.storage import StorageError, StorageStub, clip_key
from tests.api.conftest import ALICE_TOKEN, BOB_TOKEN, create_job, transcribed_media_job, transcript_item, media_item


class PresignSpy(StorageStub):
    """StorageStub that records every presigned_url call."""

    def __init__(self, root, fail: bool = False) -> None:
        super().__init__(root)
        self.presign_calls: list[tuple[str, int]] = []
        self.fail = fail

    def exists(self, key: str) -> bool:
        if self.fail:
            raise StorageError("S3 head failed (stub)")
        return super().exists(key)

    def presigned_url(self, key: str, expires_seconds: int = 900) -> str:
        self.presign_calls.append((key, expires_seconds))
        return super().presigned_url(key, expires_seconds) + "&X-Amz-Signature=secret-signature"


@pytest.fixture
def ttl() -> int:
    return 600


@pytest.fixture
def settings(tmp_path, ttl) -> Settings:
    return Settings(
        database_path=str(tmp_path / "test.db"),
        max_upload_bytes=1024,
        user_tokens=(("alice", ALICE_TOKEN), ("bob", BOB_TOKEN)),
        clip_link_ttl_seconds=ttl,
    )


@pytest.fixture
def storage(tmp_path) -> PresignSpy:
    return PresignSpy(tmp_path / "s3")


@pytest.fixture
def clip_job(client, alice, db, storage):
    """A transcribed media job whose clip the media worker has stored."""
    job_id = transcribed_media_job(client, alice, db, storage)
    storage.upload_bytes(b"fake mp4", clip_key(job_id), "video/mp4")
    return job_id


def clip_link(client, headers, job_id, **params):
    return client.get(f"/jobs/{job_id}/clip-link", params=params, headers=headers)


def test_link_for_owner(client, alice, storage, clip_job):
    response = clip_link(client, alice, clip_job)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["url"].startswith(f"stub://sessionsense/clips/{clip_job}/clip.mp4?expires=600")
    assert "#t=" not in body["url"]
    assert (body["job_id"], body["expires_in_seconds"], body["turn_id"]) == (clip_job, 600, None)
    assert body["expires_at"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("ttl", [600, 90, 3600])
def test_configured_expiry_is_passed_to_presigned_url(client, alice, storage, clip_job, ttl):
    body = clip_link(client, alice, clip_job).json()
    assert storage.presign_calls == [(f"clips/{clip_job}/clip.mp4", ttl)]
    assert body["expires_in_seconds"] == ttl


def test_other_users_job_is_404_like_a_missing_one(client, bob, storage, clip_job):
    other = clip_link(client, bob, clip_job)
    missing = clip_link(client, bob, str(uuid.uuid4()))
    assert other.status_code == missing.status_code == 404
    assert other.json() == missing.json() == {"detail": "Job not found"}
    assert storage.presign_calls == []


def test_transcript_only_job_is_404_with_reason(client, alice, storage):
    job_id = create_job(client, alice, transcript_item())
    response = clip_link(client, alice, job_id, turn_id="t1")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "submitted as a transcript, so no clip is stored" in detail["message"]
    assert "YouTube" in detail["message"]
    assert detail["youtube_link"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=120s"
    assert storage.presign_calls == []


def test_media_job_not_processed_yet_is_409(client, alice, storage):
    job_id = create_job(client, alice, media_item())
    response = clip_link(client, alice, job_id)
    assert response.status_code == 409
    assert "not ready" in response.json()["detail"]
    assert storage.presign_calls == []


def test_clip_missing_from_storage_is_404(client, alice, db, storage):
    job_id = transcribed_media_job(client, alice, db, storage)
    response = clip_link(client, alice, job_id)
    assert response.status_code == 404
    assert "missing" in response.json()["detail"]


def test_storage_error_is_503(client, alice, db, storage, clip_job):
    storage.fail = True
    assert clip_link(client, alice, clip_job).status_code == 503


@pytest.mark.parametrize(
    ("turn_id", "fragment", "start", "end"),
    [("t1", "#t=0,3", 0.0, 3.0), ("t2", "#t=3.5,8", 3.5, 8.0), ("t4", "#t=10.5,15.2", 10.5, 15.2)],
)
def test_turn_fragment_plays_exactly_that_quote(client, alice, clip_job, turn_id, fragment, start, end):
    body = clip_link(client, alice, clip_job, turn_id=turn_id).json()
    assert body["url"].endswith(fragment)
    assert body["url"].count("#") == 1
    assert (body["turn_id"], body["start"], body["end"]) == (turn_id, start, end)


def test_unknown_turn_is_404(client, alice, storage, clip_job):
    response = clip_link(client, alice, clip_job, turn_id="t99")
    assert (response.status_code, response.json()["detail"]) == (404, "Turn not found")
    assert storage.presign_calls == []


@pytest.mark.parametrize("turn_id", ["x", "t0", "t1#t=0", "../t1"])
def test_malformed_turn_id_is_422(client, alice, clip_job, turn_id):
    assert clip_link(client, alice, clip_job, turn_id=turn_id).status_code == 422


@pytest.mark.parametrize("turn_id", [None, "t2"])
def test_url_never_logged(client, alice, clip_job, caplog, turn_id):
    caplog.set_level(logging.DEBUG)
    params = {"turn_id": turn_id} if turn_id else {}
    url = clip_link(client, alice, clip_job, **params).json()["url"]
    assert "Issued clip link" in caplog.text
    assert url not in caplog.text
    assert "secret-signature" not in caplog.text
    assert "stub://" not in caplog.text


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [(0, 3, "#t=0,3"), (3.5, 8.0, "#t=3.5,8"), (1.23456, 2.0004, "#t=1.235,2"), (60.10, 75.25, "#t=60.1,75.25")],
)
def test_media_fragment_format(start, end, expected):
    assert media_fragment(start, end) == expected


@pytest.mark.parametrize("value", ["0", "-5", str(7 * 24 * 3600 + 1)])
def test_ttl_setting_bounds(value):
    with pytest.raises(ValueError, match="CLIP_LINK_TTL_SECONDS"):
        Settings.from_env({"CLIP_LINK_TTL_SECONDS": value})


def test_ttl_setting_from_env():
    assert Settings.from_env({}).clip_link_ttl_seconds == 600
    assert Settings.from_env({"CLIP_LINK_TTL_SECONDS": "120"}).clip_link_ttl_seconds == 120
