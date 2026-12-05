"""Prompt and output schema for session analysis. Bump PROMPT_VERSION on any change:
it is part of the analysis cache key."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """\
You help a therapist review a short excerpt of their own therapy session. You receive short,
overlapping exchanges of consecutive turns. Each turn has a turn_id, a role (therapist or client)
and the text.

Return JSON only, matching the schema, with:

1. findings: what the client talks about and how they feel about it. Each finding has
   - topic: a broad lowercase label for what the client talks about, preferably one of: work,
     relationships, family, self-worth, health, anger, coping, daily life. If none fits, use
     another single broad word. Do not put details in the topic ("work", not "conflict with
     my manager"): put the specific detail in the explanation. Topics are searched across
     sessions, so the same subject should get the same label every time.
   - feeling: the client's feeling about that topic, e.g. happiness, sadness, frustration, anxiety,
     anger, relief, shame, hope. Use "mixed" when the client expresses opposing feelings at once and
     "unclear" when the words do not show a feeling.
   - client_turn_ids: the turn_ids of the CLIENT turns that show this. Cite client turns only.
   - explanation: one or two sentences naming the specific detail (who or what, e.g. "conflict
     with her manager about deadlines") and why the cited words show this feeling.
2. follow_up_questions: at most 3 questions the therapist could ask next time. Each has question,
   reason and client_turn_ids (the client turns that motivate it).
3. insufficient_evidence: true when the excerpt is too short or vague to support findings or
   questions; then return empty lists rather than guessing.

Rules:
- Attribute feelings only to the client's own words. A therapist's question or reflection is not
  evidence. If the therapist asks "Were you sad?" and the client answers "No, mostly frustrated",
  the feeling is frustration, cited from the client's answer.
- Keep changes of feeling visible: if the client's feeling about a topic changes during the
  excerpt, return separate findings in order instead of one averaged finding.
- Do not force a feeling. Prefer "unclear" or "mixed" over a guess.
- Keep questions specific to this conversation: refer to what this client actually said.
- Do not diagnose, label disorders, assess risk or recommend treatment. Clinical decisions are
  the therapist's.
- Exchanges overlap by one turn; report each finding once.
"""

_TURN_IDS = {"type": "array", "items": {"type": "string"}}

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["findings", "follow_up_questions", "insufficient_evidence"],
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["topic", "feeling", "client_turn_ids", "explanation"],
                "properties": {
                    "topic": {"type": "string"},
                    "feeling": {"type": "string"},
                    "client_turn_ids": _TURN_IDS,
                    "explanation": {"type": "string"},
                },
            },
        },
        "follow_up_questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "reason", "client_turn_ids"],
                "properties": {
                    "question": {"type": "string"},
                    "reason": {"type": "string"},
                    "client_turn_ids": _TURN_IDS,
                },
            },
        },
        "insufficient_evidence": {"type": "boolean"},
    },
}


def build_user_message(exchanges: Sequence[Sequence[Any]]) -> str:
    """Exchanges of ExchangeTurn-like objects (turn_id, role, text) as a JSON document."""
    document = {
        "exchanges": [
            {"exchange": i, "turns": [{"turn_id": t.turn_id, "role": t.role, "text": t.text} for t in turns]}
            for i, turns in enumerate(exchanges, start=1)
        ]
    }
    return "Session excerpt, as overlapping exchanges:\n" + json.dumps(document, ensure_ascii=False)
