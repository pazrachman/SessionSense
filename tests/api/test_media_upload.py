import pytest

from shared.storage import StorageError
from tests.api.conftest import create_job, media_item, transcript_item


def upload(client, headers, job_id, content=b"fake video bytes", name="session.mp4", ctype="video/mp4"):
    return client.post(f"/jobs/{job_id}/media", headers=headers, files={"file": (name, content, ctype)})


def originals(storage, job_id):
    folder = storage.root / storage.bucket / "originals" / job_id
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_bucket_is_ensured_on_startup(client, storage):
    assert storage.bucket_created


def test_upload_writes_to_storage_and_publishes_job(client, alice, publisher, storage, db):
    job_id = create_job(client, alice, media_item(media_kind="clip", start_seconds=325, duration_seconds=228))
    response = upload(client, alice, job_id)

    assert response.status_code == 202
    assert response.json()["status_reason"].startswith("Media file received")
    key = f"originals/{job_id}/session.mp4"
    assert storage.read_bytes(key) == b"fake video bytes"
    assert db.get_job(job_id, "alice")["media_uri"] == key
    assert publisher.messages == [
        ("media.jobs", {"job_id": job_id, "media_kind": "clip", "start_seconds": 325.0,
                        "duration_seconds": 228.0, "source_key": key})
    ]


def test_second_upload_is_conflict(client, alice, publisher, storage):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id).status_code == 202
    assert upload(client, alice, job_id, content=b"other", name="other.mp4").status_code == 409
    assert len(publisher.messages) == 1
    assert originals(storage, job_id) == ["session.mp4"]


def test_upload_to_transcript_job_is_conflict(client, alice):
    job_id = create_job(client, alice, transcript_item())
    assert upload(client, alice, job_id).status_code == 409


@pytest.mark.parametrize(
    ("content", "ctype", "expected"),
    [(b"x" * 1025, "video/mp4", 413), (b"", "video/mp4", 422), (b"data", "text/plain", 415)],
)
def test_rejected_uploads_leave_job_waiting(client, alice, publisher, storage, db, content, ctype, expected):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id, content=content, ctype=ctype).status_code == expected
    assert publisher.messages == []
    assert db.get_job(job_id, "alice")["media_uri"] is None
    assert originals(storage, job_id) == []


def test_publish_failure_rolls_back_upload(client, alice, publisher, storage, db):
    job_id = create_job(client, alice, media_item())
    original_reason = db.get_job(job_id, "alice")["status_reason"]
    publisher.fail_times = 2

    assert upload(client, alice, job_id).status_code == 503
    job = db.get_job(job_id, "alice")
    assert job["media_uri"] is None and job["status_reason"] == original_reason
    assert originals(storage, job_id) == []

    # The user can simply retry once the broker is back.
    assert upload(client, alice, job_id).status_code == 202


def test_storage_failure_rolls_back_claim(client, alice, publisher, storage, db, monkeypatch):
    job_id = create_job(client, alice, media_item())

    def broken(*args, **kwargs):
        raise StorageError("S3 upload failed (ServiceUnavailable)")

    monkeypatch.setattr(storage, "upload_fileobj", broken)
    assert upload(client, alice, job_id).status_code == 503
    assert db.get_job(job_id, "alice")["media_uri"] is None
    assert publisher.messages == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [("../../etc/passwd", "passwd"), ("my session (1).mp4", "my_session__1_.mp4"), ("...", "upload.bin")],
)
def test_filename_is_sanitized(client, alice, publisher, name, expected):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id, name=name).status_code == 202
    assert publisher.messages[0][1]["source_key"] == f"originals/{job_id}/{expected}"
