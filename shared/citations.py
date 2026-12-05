"""Citation check for model output (pure). Shared by the analysis worker and tests.

An item is kept only if every cited turn exists in this session and is a client
turn, and it cites at least one. Each rejected item keeps the model's original
fields and the reasons. Valid items from the same response are kept.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

MAX_FOLLOW_UP_QUESTIONS = 3
UNCLEAR = "unclear"
MAX_TOPIC_LENGTH = 40
MAX_FEELING_LENGTH = 30


@dataclass
class CheckedAnalysis:
    findings: list[dict[str, Any]] = field(default_factory=list)
    follow_up_questions: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    insufficient_evidence: bool = False
    duplicates_removed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "findings": self.findings,
            "follow_up_questions": self.follow_up_questions,
            "rejected": self.rejected,
            "insufficient_evidence": self.insufficient_evidence,
            "duplicates_removed": self.duplicates_removed,
        }

    @classmethod
    def from_dict(cls, data: Any) -> CheckedAnalysis:
        if not isinstance(data, dict):
            raise ValueError("checked analysis must be an object")
        lists = [data.get(k) for k in ("findings", "follow_up_questions", "rejected")]
        if not all(isinstance(v, list) for v in lists):
            raise ValueError("checked analysis lists are missing")
        for item in lists[0] + lists[1]:
            if not isinstance(item, dict) or not isinstance(item.get("client_turn_ids"), list):
                raise ValueError("kept item is malformed")
        return cls(*lists, bool(data.get("insufficient_evidence")), int(data.get("duplicates_removed", 0)))


def _text(value: Any) -> str:
    return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else ""


def normalize_topic(value: Any) -> str:
    return _text(value).lower()[:MAX_TOPIC_LENGTH]


def normalize_feeling(value: Any) -> str:
    return _text(value).lower()[:MAX_FEELING_LENGTH] or UNCLEAR


def _turn_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    ids = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return list(dict.fromkeys(ids))


def citation_reasons(turn_ids: list[str], roles_by_turn: Mapping[str, str]) -> list[str]:
    if not turn_ids:
        return ["cites no client turn"]
    reasons = []
    unknown = [t for t in turn_ids if t not in roles_by_turn]
    therapist = [t for t in turn_ids if roles_by_turn.get(t) == "therapist"]
    if unknown:
        reasons.append(f"cites turn IDs not in this session: {', '.join(unknown)}")
    if therapist:
        reasons.append(f"cites therapist turns as client evidence: {', '.join(therapist)}")
    return reasons


def check_items(output: Mapping[str, Any], roles_by_turn: Mapping[str, str]) -> CheckedAnalysis:
    """Check raw model output ({findings, follow_up_questions, insufficient_evidence})."""
    result = CheckedAnalysis(insufficient_evidence=bool(output.get("insufficient_evidence")))

    raw_findings = output.get("findings")
    seen_findings: set[tuple[str, str, tuple[str, ...]]] = set()
    for raw in raw_findings if isinstance(raw_findings, list) else []:
        if not isinstance(raw, dict):
            result.rejected.append({"kind": "finding", "item": raw, "reasons": ["item is not an object"]})
            continue
        topic, feeling = normalize_topic(raw.get("topic")), normalize_feeling(raw.get("feeling"))
        explanation, ids = _text(raw.get("explanation")), _turn_ids(raw.get("client_turn_ids"))
        reasons = [f"missing field: {name}" for name, value in (("topic", topic), ("explanation", explanation))
                   if not value]
        reasons += citation_reasons(ids, roles_by_turn)
        if reasons:
            result.rejected.append({"kind": "finding", "item": raw, "reasons": reasons})
            continue
        key = (topic, feeling, tuple(sorted(ids)))
        if key in seen_findings:  # same finding from two overlapping windows
            result.duplicates_removed += 1
            continue
        seen_findings.add(key)
        result.findings.append(
            {"topic": topic, "feeling": feeling, "client_turn_ids": ids, "explanation": explanation}
        )

    raw_questions = output.get("follow_up_questions")
    seen_questions: set[tuple[str, tuple[str, ...]]] = set()
    for raw in raw_questions if isinstance(raw_questions, list) else []:
        if not isinstance(raw, dict):
            result.rejected.append({"kind": "question", "item": raw, "reasons": ["item is not an object"]})
            continue
        question, reason, ids = _text(raw.get("question")), _text(raw.get("reason")), _turn_ids(raw.get("client_turn_ids"))
        reasons = ["missing field: question"] if not question else []
        reasons += citation_reasons(ids, roles_by_turn)
        key = (question.lower(), tuple(sorted(ids)))
        if not reasons and key in seen_questions:
            result.duplicates_removed += 1
            continue
        if not reasons and len(result.follow_up_questions) >= MAX_FOLLOW_UP_QUESTIONS:
            reasons.append(f"more than {MAX_FOLLOW_UP_QUESTIONS} follow-up questions")
        if reasons:
            result.rejected.append({"kind": "question", "item": raw, "reasons": reasons})
            continue
        seen_questions.add(key)
        result.follow_up_questions.append({"question": question, "reason": reason, "client_turn_ids": ids})
    return result
