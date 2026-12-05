import uuid

import pytest

from app.schemas import TimelinePoint
from app.timeline import CANNOT_TELL, compute_shifts, summarize
from tests.api.conftest import create_job, finish, media_item, media_job_with_roles

# Client turns in conftest.TURNS (job start 120 s):
#   t2 3.5-8.0  "No, mostly frustrated with the timing."   -> &t=123s
#   t4 10.5-15.2 "Relieved, actually. The new place is quiet." -> &t=130s
#   t5 15.5-18.0 "My sister visits on Sundays."             -> &t=135s
LINK = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t={}s"


def finding(topic, feeling, *turn_ids, explanation="x"):
    return {"topic": topic, "feeling": feeling, "client_turn_ids": list(turn_ids), "explanation": explanation}


# Stored out of time order on purpose; includes an unclear point between two known ones.
RESULT = {
    "findings": [
        finding("family", "unclear", "t5"),
        finding("home", "relief", "t4"),
        finding("home", "frustration", "t2"),
    ],
    "rejected": [{"kind": "finding", "item": {"topic": "home", "client_turn_ids": ["t1"]},
                  "reasons": ["cites therapist turns as client evidence: t1"]}],
}


@pytest.fixture
def queued_job(client, alice, db, storage):
    return media_job_with_roles(client, alice, db, storage)


@pytest.fixture
def finished_job(db, storage, queued_job):
    assert finish(db, storage, queued_job, RESULT) is True
    return queued_job


def timeline(client, headers, job_id):
    return client.get(f"/jobs/{job_id}/emotion-timeline", headers=headers)


# ---- API: ordering and content ----------------------------------------------


def test_points_are_ordered_by_first_evidence_time(client, alice, finished_job):
    response = timeline(client, alice, finished_job)
    assert response.status_code == 200, response.text
    points = response.json()["points"]
    assert [(p["time"], p["feeling"]) for p in points] == [(3.5, "frustration"), (10.5, "relief"), (15.5, "unclear")]
    assert points[0] == {
        "time": 3.5, "topic": "home", "feeling": "frustration", "turn_ids": ["t2"],
        "quote": "No, mostly frustrated with the timing.", "youtube_link": LINK.format(123),
    }


def test_point_uses_earliest_cited_turn_and_lists_all(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, {"findings": [finding("home", "relief", "t5", "t4")]})
    (point,) = timeline(client, alice, queued_job).json()["points"]
    assert point["turn_ids"] == ["t4", "t5"]
    assert (point["time"], point["youtube_link"]) == (10.5, LINK.format(130))
    assert point["quote"] == "Relieved, actually. The new place is quiet."


def test_quotes_come_from_stored_turns_not_model_text(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, {"findings": [{**finding("home", "relief", "t4"), "quote": "MODEL TEXT"}]})
    response = timeline(client, alice, queued_job)
    assert "MODEL TEXT" not in response.text


def test_same_time_keeps_stored_order(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, {"findings": [finding("home", "relief", "t4"), finding("work", "hope", "t4")]})
    points = timeline(client, alice, queued_job).json()["points"]
    assert [p["topic"] for p in points] == ["home", "work"]


def test_rejected_items_and_missing_turns_are_left_out(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, {
        "findings": [finding("home", "relief", "t4"), finding("ghost", "anger", "t99")],
        "rejected": RESULT["rejected"],
    })
    points = timeline(client, alice, queued_job).json()["points"]
    assert [p["topic"] for p in points] == ["home"]


@pytest.mark.parametrize("feeling", [None, ""])
def test_missing_feeling_is_unclear(client, alice, db, storage, queued_job, feeling):
    finish(db, storage, queued_job, {"findings": [finding("home", feeling, "t4")]})
    body = timeline(client, alice, queued_job).json()
    assert body["points"][0]["feeling"] == "unclear"
    assert body["summary"]["sentence"] == CANNOT_TELL


# ---- API: shifts and summary -------------------------------------------------


def test_shifts_and_summary_from_stored_findings(client, alice, finished_job):
    body = timeline(client, alice, finished_job).json()
    assert body["shifts"] == [{
        "from": "frustration", "to": "relief", "at_time": 10.5, "turn_id": "t4",
        "youtube_link": LINK.format(130),
    }]
    assert body["summary"] == {
        "start_feeling": "frustration", "end_feeling": "relief", "shift_count": 1,
        "sentence": "Started with frustration, ended with relief (1 shift).",
    }


@pytest.mark.parametrize(
    ("feelings", "expected_shifts", "sentence"),
    [
        (["frustration", "relief", "frustration"], [("frustration", "relief", "t4"), ("relief", "frustration", "t5")],
         "Started with frustration, ended with frustration (2 shifts)."),
        (["frustration", "unclear", "relief"], [("frustration", "relief", "t5")],
         "Started with frustration, ended with relief (1 shift)."),
        (["relief", "relief", "relief"], [], "Started and ended with relief (no shifts)."),
        (["unclear", "anxiety", "unclear"], [], "Started and ended with anxiety (no shifts)."),
        (["unclear", "unclear", "unclear"], [], CANNOT_TELL),
    ],
)
def test_shift_sequences_through_api(client, alice, db, storage, queued_job, feelings, expected_shifts, sentence):
    turn_ids = ["t2", "t4", "t5"]
    finish(db, storage, queued_job,
           {"findings": [finding("home", f, t) for f, t in zip(feelings, turn_ids, strict=True)]})
    body = timeline(client, alice, queued_job).json()
    assert [(s["from"], s["to"], s["turn_id"]) for s in body["shifts"]] == expected_shifts
    assert body["summary"]["shift_count"] == len(expected_shifts)
    assert body["summary"]["sentence"] == sentence


def test_no_findings_cannot_be_told(client, alice, db, storage, queued_job):
    finish(db, storage, queued_job, {"findings": [], "insufficient_evidence": True})
    body = timeline(client, alice, queued_job).json()
    assert (body["points"], body["shifts"]) == ([], [])
    assert body["summary"] == {"start_feeling": None, "end_feeling": None, "shift_count": 0, "sentence": CANNOT_TELL}


# ---- API: access ---------------------------------------------------------------


def test_other_users_job_is_404_like_a_missing_one(client, bob, finished_job):
    other = timeline(client, bob, finished_job)
    missing = timeline(client, bob, str(uuid.uuid4()))
    assert other.status_code == missing.status_code == 404
    assert other.json() == missing.json() == {"detail": "Job not found"}


@pytest.mark.parametrize("job_id", ["not-a-uuid", "123"])
def test_malformed_job_id_is_404(client, alice, job_id):
    assert timeline(client, alice, job_id).status_code == 404


def test_requires_auth(client, finished_job):
    assert client.get(f"/jobs/{finished_job}/emotion-timeline").status_code == 401


def test_analysis_pending_is_409(client, alice, queued_job):
    response = timeline(client, alice, queued_job)
    assert response.status_code == 409
    assert "analysis/waiting" in response.json()["detail"]


def test_media_stage_is_409(client, alice):
    job_id = create_job(client, alice, media_item())
    response = timeline(client, alice, job_id)
    assert response.status_code == 409
    assert "media/waiting" in response.json()["detail"]


# ---- pure rules ----------------------------------------------------------------


def point(feeling: str, time: float, turn_id: str = "t1") -> TimelinePoint:
    return TimelinePoint(time=time, topic="home", feeling=feeling, turn_ids=[turn_id], quote="q",
                         youtube_link=f"link-{turn_id}")


@pytest.mark.parametrize(
    ("feelings", "expected"),
    [
        ([], []),
        (["relief"], []),
        (["anger", "anger"], []),
        (["anger", "relief"], [("anger", "relief", 1.0)]),
        (["anger", "unclear", "anger"], []),  # unclear does not break a run
        (["unclear", "anger", "unclear", "relief"], [("anger", "relief", 3.0)]),
        (["anger", "mixed", "relief"], [("anger", "mixed", 1.0), ("mixed", "relief", 2.0)]),
        (["sadness", "hope", "sadness", "hope"],
         [("sadness", "hope", 1.0), ("hope", "sadness", 2.0), ("sadness", "hope", 3.0)]),
    ],
)
def test_compute_shifts(feelings, expected):
    points = [point(f, float(i), f"t{i + 1}") for i, f in enumerate(feelings)]
    shifts = compute_shifts(points)
    assert [(s.from_feeling, s.to_feeling, s.at_time) for s in shifts] == expected


def test_shift_points_at_the_new_feelings_turn():
    (shift,) = compute_shifts([point("anger", 1.0, "t2"), point("unclear", 2.0, "t3"), point("relief", 4.0, "t6")])
    assert (shift.turn_id, shift.youtube_link, shift.at_time) == ("t6", "link-t6", 4.0)


@pytest.mark.parametrize(
    ("feelings", "start", "end", "count", "sentence"),
    [
        ([], None, None, 0, CANNOT_TELL),
        (["unclear"], None, None, 0, CANNOT_TELL),
        (["relief"], "relief", "relief", 0, "Started and ended with relief (no shifts)."),
        (["frustration", "relief"], "frustration", "relief", 1,
         "Started with frustration, ended with relief (1 shift)."),
        (["unclear", "frustration", "anger", "relief", "unclear"], "frustration", "relief", 2,
         "Started with frustration, ended with relief (2 shifts)."),
    ],
)
def test_summarize(feelings, start, end, count, sentence):
    points = [point(f, float(i)) for i, f in enumerate(feelings)]
    summary = summarize(points, compute_shifts(points))
    assert (summary.start_feeling, summary.end_feeling, summary.shift_count, summary.sentence) == (
        start, end, count, sentence)
