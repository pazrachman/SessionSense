import json

import pytest

from app.events import apply_job_event
from tests.api.conftest import create_job, media_item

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


@pytest.fixture
def queued_job(client, alice, db, storage):
    """A media job (start 120 s) with confirmed roles, waiting for analysis."""
    job_id = create_job(client, alice, media_item(start_seconds=120, duration_seconds=60))
    storage.put_json(f"transcripts/{job_id}.json", {"turns": TURNS})
    apply_job_event(db, storage, json.dumps({
        "job_id": job_id, "stage": "transcription", "status": "finished", "reason": "ok",
        "transcript_key": f"transcripts/{job_id}.json", "cache_hit": False, "transcriber": "stub"}).encode())
    assert client.post(f"/jobs/{job_id}/roles", json=ROLES, headers=alice).status_code == 200
    return job_id


def finish(db, storage, job_id, result, cache_hit=False, llm_calls=1):
    key = f"results/{job_id}.json"
    storage.put_json(key, {"analyzer": "stub", "model": "stub", "prompt_version": "v1",
                           "findings": [], "follow_up_questions": [], "rejected": [], **result})
    return apply_job_event(db, storage, event(job_id, status="finished", reason="done", result_key=key,
                                              cache_hit=cache_hit, analyzer="stub", llm_calls=llm_calls))


RESULT = {
    "findings": [
        # Out of time order on purpose, and with a model-invented quote that must be ignored.
        {"topic": "home", "feeling": "relief", "client_turn_ids": ["t4"], "explanation": "Says relieved.",
         "quote": "MODEL TEXT"},
        {"topic": "home", "feeling": "frustration", "client_turn_ids": ["t2"], "explanation": "Corrects sad."},
        {"topic": "family", "feeling": "unclear", "client_turn_ids": ["t5"], "explanation": "Neutral mention."},
    ],
    "follow_up_questions": [
        {"question": "What made the timing so frustrating?", "reason": "t2", "client_turn_ids": ["t2"]},
    ],
    "rejected": [
        {"kind": "finding", "item": {"topic": "home", "client_turn_ids": ["t1"]},
         "reasons": ["cites therapist turns as client evidence: t1"]},
    ],
}


def test_result_builds_quotes_and_links_from_turns(client, alice, db, storage, queued_job):
    assert finish(db, storage, queued_job, RESULT) is True
    response = client.get(f"/jobs/{queued_job}/result", headers=alice)
    assert response.status_code == 200
    body = response.json()

    home, family = body["topics"]
    assert (home["topic"], family["topic"]) == ("home", "family")  # ordered by first evidence
    # Ordered by time, so the change of feeling stays visible.
    assert home["feelings_over_time"] == ["frustration", "relief"]
    first = home["findings"][0]["evidence"][0]
    assert first == {
        "turn_id": "t2", "speaker": "client", "start": 3.5, "end": 8.0,
        "quote": "No, mostly frustrated with the timing.",
        "youtube_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=123s",
    }
    assert "MODEL TEXT" not in response.text
    assert family["findings"][0]["feeling"] == "unclear"

    (question,) = body["follow_up_questions"]
    assert question["evidence"][0]["quote"].startswith("No, mostly frustrated")
    assert body["rejected"][0]["reasons"] == ["cites therapist turns as client evidence: t1"]
    assert body["analysis"] == {"analyzer": "stub", "llm_calls": 1, "cache_hits": 0}


def test_job_status_shows_analysis_counters(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, RESULT, cache_hit=True, llm_calls=0)
    job = client.get(f"/jobs/{queued_job}", headers=alice).json()
    assert (job["stage"], job["status"]) == ("analysis", "finished")
    assert job["analysis"] == {"analyzer": "stub", "llm_calls": 0, "cache_hits": 1}
    assert job["transcription"]["provider_calls"] == 1


def test_result_of_other_user_is_404(client, bob, db, storage, queued_job):
    finish(db, storage, queued_job, RESULT)
    assert client.get(f"/jobs/{queued_job}/result", headers=bob).status_code == 404


def test_result_not_ready_is_409(client, alice, queued_job):
    assert client.get(f"/jobs/{queued_job}/result", headers=alice).status_code == 409


def test_stale_result_is_ignored(client, alice, db, storage, queued_job):
    assert finish(db, storage, queued_job, RESULT) is True
    assert finish(db, storage, queued_job, {"findings": []}) is False  # already finished
    assert len(client.get(f"/jobs/{queued_job}/result", headers=alice).json()["topics"]) == 2


@pytest.mark.parametrize(
    ("document", "reason"),
    [(None, "Result file not found in storage"), ({"findings": "x"}, "Result file is invalid")],
)
def test_bad_result_marks_analysis_failed(client, alice, db, storage, queued_job, document, reason):
    key = f"results/{queued_job}.json"
    if document is not None:
        storage.put_json(key, document)
    apply_job_event(db, storage, event(queued_job, status="finished", result_key=key, llm_calls=1))
    job = client.get(f"/jobs/{queued_job}", headers=alice).json()
    assert (job["status"], job["status_reason"]) == ("failed", reason)


def test_failed_run_still_counts_llm_calls(client, alice, db, storage, queued_job):
    apply_job_event(db, storage, event(queued_job, status="failed", reason="LLM rate limit reached", llm_calls=2))
    job = client.get(f"/jobs/{queued_job}", headers=alice).json()
    assert (job["status"], job["analysis"]["llm_calls"]) == ("failed", 2)


def test_rerun_after_reconfirm_replaces_items(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, RESULT)
    swapped = {"Speaker 0": "client", "Speaker 1": "therapist"}
    assert client.post(f"/jobs/{queued_job}/roles", json=swapped, headers=alice).status_code == 200
    assert client.get(f"/jobs/{queued_job}/result", headers=alice).status_code == 409  # rerun pending
    finish(db, storage, queued_job, {"findings": [
        {"topic": "move", "feeling": "anxiety", "client_turn_ids": ["t1"], "explanation": "x"}]})
    body = client.get(f"/jobs/{queued_job}/result", headers=alice).json()
    assert [t["topic"] for t in body["topics"]] == ["move"]
    assert body["topics"][0]["findings"][0]["evidence"][0]["speaker"] == "client"
    assert body["analysis"]["llm_calls"] == 2
