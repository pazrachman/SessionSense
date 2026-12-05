import json

import pytest

from app.events import apply_job_event
from app.youtube import youtube_link
from tests.api.conftest import create_job, media_item, transcript_item

TRANSCRIPT_TURNS = [
    {"turn_id": "t1", "speaker": "Speaker 0", "start": 0.0, "end": 4.2, "text": "How was the week?"},
    {"turn_id": "t2", "speaker": "Speaker 1", "start": 4.5, "end": 9.0, "text": "Mixed, honestly."},
    {"turn_id": "t3", "speaker": "Speaker 0", "start": 15.4, "end": 18.0, "text": "Tell me more."},
]
ROLES = {"Speaker 0": "therapist", "Speaker 1": "client"}


def finished_event(job_id, key=None, cache_hit=False):
    return json.dumps({
        "job_id": job_id, "stage": "transcription", "status": "finished", "reason": "done",
        "transcript_key": key or f"transcripts/{job_id}.json", "cache_hit": cache_hit, "transcriber": "stub",
    }).encode()


@pytest.fixture
def transcribed_job(client, alice, db, storage):
    """A media job (start 120 s) whose transcription just finished."""
    job_id = create_job(client, alice, media_item(start_seconds=120, duration_seconds=60))
    storage.put_json(f"transcripts/{job_id}.json", {"language": "en", "turns": TRANSCRIPT_TURNS})
    assert apply_job_event(db, storage, finished_event(job_id)) is True
    return job_id


def analysis_messages(publisher):
    return [m for q, m in publisher.messages if q == "analysis.jobs"]


# ---- transcription finished event --------------------------------------

def test_finished_transcription_stores_turns_and_waits_for_roles(client, alice, db, transcribed_job):
    job = client.get(f"/jobs/{transcribed_job}", headers=alice).json()
    assert (job["stage"], job["status"]) == ("roles", "waiting")
    assert f"POST /jobs/{transcribed_job}/roles" in job["status_reason"]
    assert job["transcription"] == {"transcriber": "stub", "provider_calls": 1, "cache_hits": 0}

    turns = db.list_turns(transcribed_job)
    assert [t["turn_id"] for t in turns] == ["t1", "t2", "t3"]
    assert [t["speaker_label"] for t in turns] == ["Speaker 0", "Speaker 1", "Speaker 0"]


def test_cache_hit_is_counted_on_the_job(client, alice, db, storage):
    job_id = create_job(client, alice, media_item())
    storage.put_json(f"transcripts/{job_id}.json", {"turns": TRANSCRIPT_TURNS})
    apply_job_event(db, storage, finished_event(job_id, cache_hit=True))
    stats = client.get(f"/jobs/{job_id}", headers=alice).json()["transcription"]
    assert (stats["provider_calls"], stats["cache_hits"]) == (0, 1)


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (None, "Transcript file not found in storage"),
        ({"turns": "nope"}, "Transcript file is invalid"),
        ({"turns": [t | {"speaker": "Speaker 0"} for t in TRANSCRIPT_TURNS]},
         "Only one speaker detected; a session needs a therapist and a client"),
    ],
)
def test_bad_transcript_marks_transcription_failed(client, alice, db, storage, document, reason):
    job_id = create_job(client, alice, media_item())
    if document is not None:
        storage.put_json(f"transcripts/{job_id}.json", document)
    apply_job_event(db, storage, finished_event(job_id))
    job = client.get(f"/jobs/{job_id}", headers=alice).json()
    assert (job["stage"], job["status"], job["status_reason"]) == ("transcription", "failed", reason)
    assert db.list_turns(job_id) == []


def test_late_transcription_event_does_not_overwrite_confirmed_roles(client, alice, db, storage, transcribed_job):
    assert client.post(f"/jobs/{transcribed_job}/roles", json=ROLES, headers=alice).status_code == 200
    assert apply_job_event(db, storage, finished_event(transcribed_job)) is False
    assert client.get(f"/jobs/{transcribed_job}", headers=alice).json()["stage"] == "analysis"
    assert db.list_turns(transcribed_job)[0]["speaker"] == "therapist"


# ---- GET /jobs/{id}/transcript ------------------------------------------

def test_transcript_endpoint_returns_turns_with_youtube_offsets(client, alice, transcribed_job):
    response = client.get(f"/jobs/{transcribed_job}/transcript", headers=alice)
    assert response.status_code == 200
    body = response.json()
    assert body["roles_confirmed"] is False
    t3 = body["turns"][2]
    assert (t3["turn_id"], t3["speaker"], t3["start"]) == ("t3", "Speaker 0", 15.4)
    # 120 s excerpt start + 15.4 s turn start -> 135 s
    assert t3["youtube_link"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=135s"
    assert body["turns"][0]["youtube_link"].endswith("&t=120s")


def test_transcript_items_are_available_immediately(client, alice):
    job_id = create_job(client, alice, transcript_item(speakers=["Speaker 0", "Speaker 1"]))
    body = client.get(f"/jobs/{job_id}/transcript", headers=alice).json()
    # transcript_item: start_seconds 120, second turn starts at 5.0
    assert body["turns"][1]["youtube_link"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"


def test_transcript_not_ready_is_409(client, alice):
    job_id = create_job(client, alice, media_item())
    assert client.get(f"/jobs/{job_id}/transcript", headers=alice).status_code == 409


def test_transcript_of_other_user_is_404(client, bob, transcribed_job):
    assert client.get(f"/jobs/{transcribed_job}/transcript", headers=bob).status_code == 404


@pytest.mark.parametrize(
    ("url", "offset", "expected"),
    [
        ("https://www.youtube.com/watch?v=abc123&t=99s", 135.9, "https://www.youtube.com/watch?v=abc123&t=135s"),
        ("https://youtu.be/abc123?si=x", 0.4, "https://www.youtube.com/watch?v=abc123&t=0s"),
        ("https://m.youtube.com/watch?v=abc123", 61, "https://www.youtube.com/watch?v=abc123&t=61s"),
        ("https://www.youtube.com/shorts/abc123", 7, "https://www.youtube.com/watch?v=abc123&t=7s"),
        ("https://www.youtube.com/embed/abc123?start=5", 7, "https://www.youtube.com/watch?v=abc123&t=7s"),
        ("https://www.youtube.com/live/abc123", 7, "https://www.youtube.com/watch?v=abc123&t=7s"),
    ],
)
def test_youtube_link(url, offset, expected):
    assert youtube_link(url, offset) == expected


# ---- POST /jobs/{id}/roles ----------------------------------------------

def test_confirm_roles_updates_turns_writes_s3_and_queues_analysis(client, alice, db, storage, publisher, transcribed_job):
    response = client.post(f"/jobs/{transcribed_job}/roles", json=ROLES, headers=alice)
    assert response.status_code == 200
    body = response.json()
    assert (body["stage"], body["status"]) == ("analysis", "waiting")
    assert body["roles_confirmed_at"] and body["analysis_queued_at"]

    key = f"transcripts/{transcribed_job}.confirmed.json"
    assert analysis_messages(publisher) == [{"job_id": transcribed_job, "transcript_key": key}]
    document = storage.get_json(key)
    assert [t["speaker"] for t in document["turns"]] == ["therapist", "client", "therapist"]
    assert [t["speaker_label"] for t in document["turns"]] == ["Speaker 0", "Speaker 1", "Speaker 0"]
    assert [t["turn_id"] for t in document["turns"]] == ["t1", "t2", "t3"]

    transcript = client.get(f"/jobs/{transcribed_job}/transcript", headers=alice).json()
    assert transcript["roles_confirmed"] is True
    assert transcript["turns"][1]["speaker"] == "client"


@pytest.mark.parametrize(
    ("mapping", "expected_fields"),
    [
        ({"Speaker 0": "therapist"}, ["Speaker 1", "roles"]),
        ({"Speaker 0": "client", "Speaker 1": "client"}, ["roles"]),
        ({"Speaker 0": "therapist", "Speaker 1": "client", "Speaker 7": "client"}, ["Speaker 7"]),
        ({}, ["Speaker 0", "Speaker 1", "roles", "roles"]),
    ],
)
def test_roles_validation(client, alice, publisher, transcribed_job, mapping, expected_fields):
    response = client.post(f"/jobs/{transcribed_job}/roles", json=mapping, headers=alice)
    assert response.status_code == 422
    assert sorted(e["field"] for e in response.json()["detail"]) == sorted(expected_fields)
    assert analysis_messages(publisher) == []
    assert client.get(f"/jobs/{transcribed_job}", headers=alice).json()["stage"] == "roles"


@pytest.mark.parametrize("bad_value", ["patient", "", None, 1])
def test_roles_reject_unknown_role_values(client, alice, transcribed_job, bad_value):
    response = client.post(
        f"/jobs/{transcribed_job}/roles", json={"Speaker 0": "therapist", "Speaker 1": bad_value}, headers=alice
    )
    assert response.status_code == 422


def test_roles_of_other_user_is_404(client, bob, publisher, transcribed_job):
    assert client.post(f"/jobs/{transcribed_job}/roles", json=ROLES, headers=bob).status_code == 404
    assert analysis_messages(publisher) == []


def test_roles_before_transcript_is_409(client, alice):
    job_id = create_job(client, alice, media_item())
    assert client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=alice).status_code == 409


@pytest.mark.parametrize(("status", "expected"), [("waiting", 409), ("running", 409), ("finished", 200), ("failed", 200)])
def test_reconfirm_roles_only_after_analysis_ended(client, alice, db, storage, publisher, transcribed_job, status, expected):
    assert client.post(f"/jobs/{transcribed_job}/roles", json=ROLES, headers=alice).status_code == 200
    apply_job_event(db, storage, json.dumps(
        {"job_id": transcribed_job, "stage": "analysis", "status": status, "reason": "x"}).encode())

    swapped = {"Speaker 0": "client", "Speaker 1": "therapist"}
    response = client.post(f"/jobs/{transcribed_job}/roles", json=swapped, headers=alice)
    assert response.status_code == expected
    queued = analysis_messages(publisher)
    if expected == 200:
        assert len(queued) == 2  # analysis queued again, no new transcription
        assert response.json()["status"] == "waiting"
        assert [t["speaker"] for t in db.list_turns(transcribed_job)] == ["client", "therapist", "client"]
        assert [q for q, _ in publisher.messages if q == "transcription.jobs"] == []
    else:
        assert len(queued) == 1


@pytest.mark.parametrize("failure", ["publish", "storage"])
def test_roles_queue_failure_rolls_back(client, alice, db, storage, publisher, transcribed_job, monkeypatch, failure):
    from shared.storage import StorageError

    if failure == "publish":
        publisher.fail_times = 2
    else:
        def broken(*args, **kwargs):
            raise StorageError("S3 upload failed (X)")
        monkeypatch.setattr(storage, "put_json", broken)

    assert client.post(f"/jobs/{transcribed_job}/roles", json=ROLES, headers=alice).status_code == 503
    job = client.get(f"/jobs/{transcribed_job}", headers=alice).json()
    assert (job["stage"], job["status"], job["roles_confirmed_at"]) == ("roles", "waiting", None)
    assert [t["speaker"] for t in db.list_turns(transcribed_job)] == ["Speaker 0", "Speaker 1", "Speaker 0"]


# ---- transcript items at submit -----------------------------------------

def test_known_roles_transcript_is_queued_for_analysis_at_submit(client, alice, storage, publisher):
    job_id = create_job(client, alice, transcript_item())
    key = f"transcripts/{job_id}.confirmed.json"
    assert analysis_messages(publisher) == [{"job_id": job_id, "transcript_key": key}]
    assert [t["speaker"] for t in storage.get_json(key)["turns"]] == ["therapist", "client"]
    job = client.get(f"/jobs/{job_id}", headers=alice).json()
    assert job["analysis_queued_at"] and job["roles_confirmed_at"]
    assert job["transcription"] is None


def test_unknown_speakers_transcript_is_not_queued(client, alice, publisher):
    create_job(client, alice, transcript_item(speakers=["Speaker 0", "Speaker 1"]))
    assert analysis_messages(publisher) == []


def test_submit_queue_failure_drops_only_that_item(client, alice, db, publisher):
    publisher.fail_times = 2
    response = client.post("/sessions", json={"items": [transcript_item(), media_item()]}, headers=alice)
    transcript_result, media_result = response.json()["results"]
    assert transcript_result["job_id"] is None
    assert transcript_result["errors"][0]["message"] == "Could not queue this item for analysis"
    assert media_result["job_id"]
    assert [j["job_id"] for j in db.list_jobs("alice")] == [media_result["job_id"]]


def test_transcript_item_roles_confirmation(client, alice, publisher):
    job_id = create_job(client, alice, transcript_item(speakers=["Dana", "Lee", "Dana"]))
    response = client.post(f"/jobs/{job_id}/roles", json={"Dana": "therapist", "Lee": "client"}, headers=alice)
    assert response.status_code == 200
    assert analysis_messages(publisher)[0]["job_id"] == job_id
