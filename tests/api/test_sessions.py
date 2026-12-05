import pytest

from tests.api.conftest import create_job, media_item, transcript_item


def test_batch_with_valid_transcript_media_without_file_and_invalid_item(client, alice, db):
    items = [transcript_item(), media_item(), media_item(youtube_url="https://vimeo.com/123")]
    response = client.post("/sessions", json={"items": items}, headers=alice)

    assert response.status_code == 200
    body = response.json()
    assert (body["created"], body["failed"]) == (2, 1)
    transcript, media, invalid = body["results"]

    assert [r["index"] for r in body["results"]] == [0, 1, 2]
    assert (transcript["stage"], transcript["status"]) == ("analysis", "waiting")
    assert transcript["errors"] is None

    assert (media["stage"], media["status"]) == ("media", "waiting")
    assert f"/jobs/{media['job_id']}/media" in media["next_step"]
    stored = db.get_job(media["job_id"], "alice")
    assert "full session video" in stored["status_reason"]
    assert f"POST /jobs/{media['job_id']}/media" in stored["status_reason"]

    assert invalid["job_id"] is None
    assert [e["field"] for e in invalid["errors"]] == ["youtube_url"]
    assert invalid["next_step"].startswith("Fix")

    assert len(db.list_jobs("alice")) == 2


def test_transcript_turns_are_stored_with_stable_ids(client, alice, db):
    speakers = ["therapist", "client"] * 6  # 12 turns: checks numeric ordering past t9
    job_id = create_job(client, alice, transcript_item(speakers=speakers))
    turns = db.list_turns(job_id)
    assert [t["turn_id"] for t in turns] == [f"t{i}" for i in range(1, 13)]
    assert turns[0]["speaker"] == "therapist"
    assert turns[0]["start_seconds"] == 0.0 and turns[0]["end_seconds"] == 4.0


@pytest.mark.parametrize("speakers", [["therapist", "client"], ["Therapist", " CLIENT "], ["client"]])
def test_transcript_with_known_roles_goes_to_analysis(client, alice, db, speakers):
    response = client.post("/sessions", json={"items": [transcript_item(speakers=speakers)]}, headers=alice)
    result = response.json()["results"][0]
    assert (result["stage"], result["status"]) == ("analysis", "waiting")
    assert {t["speaker"] for t in db.list_turns(result["job_id"])} <= {"client", "therapist"}


@pytest.mark.parametrize(
    "speakers", [["Speaker 0", "Speaker 1"], ["therapist", "Speaker 1"], ["Dana", "client"]]
)
def test_transcript_with_unknown_speakers_waits_for_role_confirmation(client, alice, db, speakers):
    response = client.post("/sessions", json={"items": [transcript_item(speakers=speakers)]}, headers=alice)
    result = response.json()["results"][0]
    assert (result["stage"], result["status"]) == ("roles", "waiting")
    job = db.get_job(result["job_id"], "alice")
    assert "confirm" in job["status_reason"]
    # Original labels are kept so the owner can map them later.
    assert [t["speaker"] for t in db.list_turns(result["job_id"])] == speakers


@pytest.mark.parametrize(
    ("item", "field"),
    [
        (media_item(youtube_url="not a url"), "youtube_url"),
        (media_item(youtube_url="https://www.youtube.com/watch"), "youtube_url"),
        (media_item(start_seconds=-1), "start_seconds"),
        (media_item(duration_seconds=0), "duration_seconds"),
        (media_item(title=""), "title"),
        ({k: v for k, v in media_item().items() if k != "media_kind"}, "media_kind"),
        (media_item(media_kind="trailer"), "media_kind"),
        (media_item(source_type="podcast"), "source_type"),
        ({k: v for k, v in media_item().items() if k != "source_type"}, "source_type"),
        (transcript_item(turns=[]), "turns"),
        (transcript_item(media_kind="clip"), "media_kind"),
        (transcript_item(turns=[{"speaker": "client", "start": 5, "end": 2, "text": "x"}]), "turns.0"),
        (transcript_item(turns=[{"speaker": "client", "start": 0, "end": 61, "text": "x"}]), "item"),
        (transcript_item(turns=[{"speaker": "client", "start": 0, "end": 2, "text": ""}]), "turns.0.text"),
        ("just a string", "item"),
    ],
)
def test_invalid_item_reports_error_for_that_item_only(client, alice, item, field):
    response = client.post("/sessions", json={"items": [transcript_item(), item]}, headers=alice)
    assert response.status_code == 200
    ok, bad = response.json()["results"]
    assert ok["job_id"] is not None
    assert bad["job_id"] is None
    assert field in [e["field"] for e in bad["errors"]]


def test_errors_do_not_echo_transcript_text(client, alice):
    secret_text = "very private disclosure"
    item = transcript_item(turns=[{"speaker": "client", "start": 0, "end": 999, "text": secret_text}])
    response = client.post("/sessions", json={"items": [item]}, headers=alice)
    assert secret_text not in response.text


@pytest.mark.parametrize("body", [{}, {"items": []}, {"items": [media_item()] * 51}])
def test_malformed_batch_is_rejected(client, alice, body):
    assert client.post("/sessions", json=body, headers=alice).status_code == 422


def test_list_sessions_returns_only_callers_sessions(client, alice, bob):
    alice_job = create_job(client, alice, media_item(title="Alice session"))
    bob_job = create_job(client, bob, transcript_item(title="Bob session"))

    alice_sessions = client.get("/sessions", headers=alice).json()["sessions"]
    bob_sessions = client.get("/sessions", headers=bob).json()["sessions"]
    assert [s["job_id"] for s in alice_sessions] == [alice_job]
    assert [s["job_id"] for s in bob_sessions] == [bob_job]
    assert alice_sessions[0]["title"] == "Alice session"
    assert alice_sessions[0]["media_kind"] == "full_video"


def test_get_job_returns_status_for_owner(client, alice):
    job_id = create_job(client, alice, media_item())
    response = client.get(f"/jobs/{job_id}", headers=alice)
    assert response.status_code == 200
    body = response.json()
    assert (body["stage"], body["status"]) == ("media", "waiting")
    assert body["status_reason"]
