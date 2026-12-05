from pathlib import Path

import pytest

from tests.api.conftest import create_job, media_item, transcript_item


def upload(client, headers, job_id, content=b"fake video bytes", name="session.mp4", ctype="video/mp4"):
    return client.post(f"/jobs/{job_id}/media", headers=headers, files={"file": (name, content, ctype)})


def test_upload_saves_file_and_publishes_job(client, alice, publisher, db):
    job_id = create_job(client, alice, media_item(media_kind="clip"))
    response = upload(client, alice, job_id)

    assert response.status_code == 202
    assert response.json()["status_reason"].startswith("Media file received")
    queue, message = publisher.messages[0]
    assert queue == "media.jobs"
    assert message["job_id"] == job_id
    assert message["media_kind"] == "clip"
    assert Path(message["file_path"]).read_bytes() == b"fake video bytes"
    assert db.get_job(job_id, "alice")["media_uri"] == message["file_path"]


def test_second_upload_is_conflict(client, alice, publisher):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id).status_code == 202
    assert upload(client, alice, job_id).status_code == 409
    assert len(publisher.messages) == 1


def test_upload_to_transcript_job_is_conflict(client, alice):
    job_id = create_job(client, alice, transcript_item())
    assert upload(client, alice, job_id).status_code == 409


@pytest.mark.parametrize(
    ("content", "ctype", "expected"),
    [(b"x" * 1025, "video/mp4", 413), (b"", "video/mp4", 422), (b"data", "text/plain", 415)],
)
def test_rejected_uploads_leave_job_waiting(client, alice, publisher, db, settings, content, ctype, expected):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id, content=content, ctype=ctype).status_code == expected
    assert publisher.messages == []
    assert db.get_job(job_id, "alice")["media_uri"] is None
    assert not (Path(settings.upload_dir) / job_id).exists()


def test_publish_failure_rolls_back_upload(client, alice, publisher, db, settings):
    job_id = create_job(client, alice, media_item())
    original_reason = db.get_job(job_id, "alice")["status_reason"]
    publisher.fail_times = 2

    assert upload(client, alice, job_id).status_code == 503
    job = db.get_job(job_id, "alice")
    assert job["media_uri"] is None and job["status_reason"] == original_reason
    assert not (Path(settings.upload_dir) / job_id).exists()

    # The user can simply retry once the broker is back.
    assert upload(client, alice, job_id).status_code == 202


def test_filename_is_sanitized(client, alice, publisher, settings):
    job_id = create_job(client, alice, media_item())
    assert upload(client, alice, job_id, name="../../etc/passwd").status_code == 202
    path = Path(publisher.messages[0][1]["file_path"])
    assert path.parent == Path(settings.upload_dir) / job_id
