import pytest

from app.events import apply_job_event
from tests.api.conftest import event, finish, media_job_with_roles


@pytest.fixture
def queued_job(client, alice, db, storage):
    """A media job (start 120 s) with confirmed roles, waiting for analysis."""
    return media_job_with_roles(client, alice, db, storage)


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
