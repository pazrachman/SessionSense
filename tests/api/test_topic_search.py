import pytest

from app.routes import topic_matches
from tests.api.conftest import create_job, finish, media_job_with_roles, transcript_item

# Alice's first session (media job, turns t1..t5 from conftest.TURNS, start 120 s).
FIRST = {
    "findings": [
        # Out of time order on purpose: t4 is later than t2.
        {"topic": "work", "feeling": "relief", "client_turn_ids": ["t4"], "explanation": "Relieved about the new desk."},
        {"topic": "work stress", "feeling": "frustration", "client_turn_ids": ["t2"],
         "explanation": "Frustrated with the deadline.", "quote": "MODEL TEXT"},
        {"topic": "homework", "feeling": "anxiety", "client_turn_ids": ["t5"], "explanation": "Not work."},
    ],
    "follow_up_questions": [
        {"question": "What made the deadline so frustrating?", "reason": "t2", "client_turn_ids": ["t2"]},
        {"question": "How are Sundays with your sister?", "reason": "t5", "client_turn_ids": ["t5"]},
    ],
    "rejected": [
        {"kind": "finding", "item": {"topic": "work", "client_turn_ids": ["t1"]},
         "reasons": ["cites therapist turns as client evidence: t1"]},
    ],
}
# Alice's second session (transcript job: t1 therapist, t2 client, start 120 s).
SECOND = {"findings": [{"topic": "self-worth at work", "feeling": None, "client_turn_ids": ["t2"],
                        "explanation": "Words show no clear feeling."}]}
BOBS = {"findings": [{"topic": "work", "feeling": "anger", "client_turn_ids": ["t2"], "explanation": "Bob's."}]}


@pytest.fixture
def sessions(client, alice, bob, db, storage):
    first = media_job_with_roles(client, alice, db, storage, title="Session 1")
    assert finish(db, storage, first, FIRST)
    second = create_job(client, alice, transcript_item(title="Session 2"))
    assert finish(db, storage, second, SECOND)
    bobs = media_job_with_roles(client, bob, db, storage, title="Bob's session")
    assert finish(db, storage, bobs, BOBS)
    unfinished = media_job_with_roles(client, alice, db, storage, title="Session 3")  # analysis pending
    return {"first": first, "second": second, "bobs": bobs, "unfinished": unfinished}


def search(client, headers, topic):
    response = client.get("/topics/search", params={"topic": topic}, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("query", ["work", "WORK", "  Work ", "wOrK"])
def test_matches_whole_words_case_insensitively(client, alice, sessions, query):
    body = search(client, alice, query)
    assert body["topic"] == "work"
    assert [r["topic"] for r in body["results"]] == ["work stress", "work", "self-worth at work"]
    assert "homework" not in {r["topic"] for r in body["results"]}


def test_only_callers_own_sessions(client, alice, bob, sessions):
    alice_jobs = {r["job_id"] for r in search(client, alice, "work")["results"]}
    assert alice_jobs == {sessions["first"], sessions["second"]}

    bob_body = search(client, bob, "work")
    assert {r["job_id"] for r in bob_body["results"]} == {sessions["bobs"]}
    assert all(q["job_id"] == sessions["bobs"] for q in bob_body["follow_up_questions"])
    assert "Session 1" not in str(bob_body)


def test_ordered_by_session_then_time_with_evidence_from_turns(client, alice, sessions):
    body = search(client, alice, "work")
    first, second, third = body["results"]
    assert [r["session_title"] for r in body["results"]] == ["Session 1", "Session 1", "Session 2"]
    assert (first["feeling"], second["feeling"]) == ("frustration", "relief")  # t2 (3.5 s) before t4 (10.5 s)
    assert first["explanation"] == "Frustrated with the deadline."
    assert first["evidence"] == [{
        "turn_id": "t2", "speaker": "client", "start": 3.5, "end": 8.0,
        "quote": "No, mostly frustrated with the timing.",
        "youtube_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=123s",
    }]
    assert third["evidence"][0]["quote"] == "Turn 1"
    assert "MODEL TEXT" not in str(body)


@pytest.mark.parametrize("feeling", [None, ""])
def test_unknown_feeling_is_shown_as_unclear(client, alice, db, storage, feeling):
    job_id = media_job_with_roles(client, alice, db, storage)
    finish(db, storage, job_id, {"findings": [
        {"topic": "work", "feeling": feeling, "client_turn_ids": ["t2"], "explanation": "x"}]})
    (result,) = search(client, alice, "work")["results"]
    assert result["feeling"] == "unclear"


def test_unclear_feeling_from_fixture_session(client, alice, sessions):
    result = search(client, alice, "work")["results"][-1]
    assert (result["session_title"], result["feeling"]) == ("Session 2", "unclear")


def test_follow_up_questions_overlap_matched_findings(client, alice, sessions):
    questions = search(client, alice, "work")["follow_up_questions"]
    # The t5 question only overlaps the "homework" finding, which does not match.
    assert [q["question"] for q in questions] == ["What made the deadline so frustrating?"]
    (question,) = questions
    assert question["session_title"] == "Session 1" and question["job_id"] == sessions["first"]
    assert question["evidence"][0]["quote"] == "No, mostly frustrated with the timing."


def test_questions_follow_the_searched_topic(client, alice, sessions):
    body = search(client, alice, "homework")
    assert [r["topic"] for r in body["results"]] == ["homework"]
    assert [q["question"] for q in body["follow_up_questions"]] == ["How are Sundays with your sister?"]


@pytest.mark.parametrize("query", ["worth", "self-worth", "at work", "self"])
def test_hyphens_and_spaces_separate_words(client, alice, sessions, query):
    assert [r["topic"] for r in search(client, alice, query)["results"]] == ["self-worth at work"]


@pytest.mark.parametrize("query", ["wor", "orth", "family", "home work"])
def test_no_match_is_empty_not_404(client, alice, sessions, query):
    assert search(client, alice, query) == {"topic": query, "results": [], "follow_up_questions": []}


@pytest.mark.parametrize("params", [{}, {"topic": ""}, {"topic": "   "}, {"topic": "x" * 41}])
def test_invalid_topic_is_422(client, alice, params):
    assert client.get("/topics/search", params=params, headers=alice).status_code == 422


def test_requires_auth(client):
    assert client.get("/topics/search", params={"topic": "work"}).status_code == 401


@pytest.mark.parametrize(
    ("term", "topic", "expected"),
    [
        ("work", "work", True),
        ("work", "work stress", True),
        ("work", "stress at work", True),
        ("work", "homework", False),
        ("work", "workload", False),
        ("work", "self-worth", False),
        ("worth", "self-worth", True),
        ("daily life", "daily life", True),
        ("life", "daily life", True),
        ("work", "", False),
    ],
)
def test_topic_matches(term, topic, expected):
    assert topic_matches(term, topic) is expected
