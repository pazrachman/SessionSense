"""Local citation test: a prepared model response, the same check as the worker, no model calls."""

import json
from pathlib import Path

import pytest

from shared.citations import MAX_FOLLOW_UP_QUESTIONS, check_items

FIXTURE = Path(__file__).parent / "fixtures" / "model_response_citations.json"

# The (fictional) session the prepared response refers to.
ROLES = {"t1": "therapist", "t2": "client", "t3": "therapist", "t4": "client"}


@pytest.fixture
def prepared_response():
    return json.loads(FIXTURE.read_text())


def finding(ids, topic="work", feeling="frustration", explanation="Because the client says so."):
    return {"topic": topic, "feeling": feeling, "client_turn_ids": ids, "explanation": explanation}


def question(ids, text="What happened next?"):
    return {"question": text, "reason": "Specific to this session.", "client_turn_ids": ids}


def test_prepared_response_keeps_valid_item_and_rejects_therapist_citation(prepared_response):
    result = check_items(prepared_response, ROLES)

    assert result.findings == [{
        "topic": "work",  # normalized to lowercase
        "feeling": "frustration",
        "client_turn_ids": ["t2"],
        "explanation": prepared_response["findings"][0]["explanation"],
    }]
    assert len(result.rejected) == 1
    rejected = result.rejected[0]
    assert rejected["kind"] == "finding"
    assert rejected["reasons"] == ["cites therapist turns as client evidence: t1"]
    assert rejected["item"] == prepared_response["findings"][1]  # model's original fields kept
    assert [q["client_turn_ids"] for q in result.follow_up_questions] == [["t2"]]


@pytest.mark.parametrize(
    ("ids", "reasons"),
    [
        ([], ["cites no client turn"]),
        (None, ["cites no client turn"]),
        ("t2", ["cites no client turn"]),  # not a list
        (["t99"], ["cites turn IDs not in this session: t99"]),
        (["t1"], ["cites therapist turns as client evidence: t1"]),
        (["t2", "t3"], ["cites therapist turns as client evidence: t3"]),
        (["t2", "t99", "t1"], ["cites turn IDs not in this session: t99",
                               "cites therapist turns as client evidence: t1"]),
    ],
)
@pytest.mark.parametrize("kind", ["finding", "question"])
def test_each_citation_rejection_reason(ids, reasons, kind):
    item = finding(ids) if kind == "finding" else question(ids)
    output = {"findings": [item]} if kind == "finding" else {"follow_up_questions": [item]}
    result = check_items(output, ROLES)
    assert result.findings == [] and result.follow_up_questions == []
    assert result.rejected == [{"kind": kind, "item": item, "reasons": reasons}]


@pytest.mark.parametrize(
    ("item", "reasons"),
    [
        (finding(["t2"], topic=""), ["missing field: topic"]),
        (finding(["t2"], explanation="  "), ["missing field: explanation"]),
        (finding([], topic=None), ["missing field: topic", "cites no client turn"]),
        ("not an object", ["item is not an object"]),
    ],
)
def test_structural_rejections(item, reasons):
    assert check_items({"findings": [item]}, ROLES).rejected[0]["reasons"] == reasons


def test_mixed_response_keeps_every_valid_item():
    output = {
        "findings": [finding(["t2"]), finding(["t1"]), finding(["t4"], feeling="relief"), finding(["t42"])],
        "follow_up_questions": [question(["t4"]), question(["t3"])],
    }
    result = check_items(output, ROLES)
    assert [f["client_turn_ids"] for f in result.findings] == [["t2"], ["t4"]]
    assert [q["client_turn_ids"] for q in result.follow_up_questions] == [["t4"]]
    assert len(result.rejected) == 3


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", "unclear"), (None, "unclear"), ("  Mixed ", "mixed"), ("ANXIETY", "anxiety")],
)
def test_feeling_is_normalized_and_unclear_when_missing(raw, expected):
    assert check_items({"findings": [finding(["t2"], feeling=raw)]}, ROLES).findings[0]["feeling"] == expected


def test_duplicates_from_overlapping_windows_are_removed():
    output = {"findings": [finding(["t2", "t4"]), finding(["t4", "t2"], topic=" Work "),
                           finding(["t2", "t4"], feeling="relief")]}
    result = check_items(output, ROLES)
    assert len(result.findings) == 2  # the second is the same topic, feeling and turns
    assert result.duplicates_removed == 1
    assert result.rejected == []


def test_at_most_three_follow_up_questions():
    output = {"follow_up_questions": [question(["t2"], f"Question {i}?") for i in range(5)]}
    result = check_items(output, ROLES)
    assert len(result.follow_up_questions) == MAX_FOLLOW_UP_QUESTIONS
    assert [r["reasons"] for r in result.rejected] == [["more than 3 follow-up questions"]] * 2


def test_duplicate_turn_ids_in_one_item_are_collapsed():
    assert check_items({"findings": [finding(["t2", "t2"])]}, ROLES).findings[0]["client_turn_ids"] == ["t2"]


def test_insufficient_evidence_flag_is_passed_through():
    assert check_items({"insufficient_evidence": True}, ROLES).insufficient_evidence is True
