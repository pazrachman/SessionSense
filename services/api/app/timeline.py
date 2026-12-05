"""Emotion timeline rules (pure): shifts between findings and a one-sentence summary.

Built only from stored kept findings and turns; no model calls.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.schemas import TimelinePoint, TimelineShift, TimelineSummary
from shared.citations import UNCLEAR

CANNOT_TELL = "The client's feelings can't be told from this excerpt."


def _known(points: Sequence[TimelinePoint]) -> list[TimelinePoint]:
    return [p for p in points if p.feeling != UNCLEAR]


def compute_shifts(points: Sequence[TimelinePoint]) -> list[TimelineShift]:
    """A shift wherever the feeling differs from the previous known one ("unclear" is skipped).

    Points must already be in time order. The shift is placed at the point where
    the new feeling first appears.
    """
    shifts: list[TimelineShift] = []
    previous: TimelinePoint | None = None
    for point in _known(points):
        if previous is not None and point.feeling != previous.feeling:
            shifts.append(TimelineShift(
                from_feeling=previous.feeling, to_feeling=point.feeling, at_time=point.time,
                turn_id=point.turn_ids[0], youtube_link=point.youtube_link,
            ))
        previous = point
    return shifts


def _shift_text(count: int) -> str:
    if count == 0:
        return "no shifts"
    return f"{count} shift" if count == 1 else f"{count} shifts"


def summarize(points: Sequence[TimelinePoint], shifts: Sequence[TimelineShift]) -> TimelineSummary:
    known = _known(points)
    if not known:
        return TimelineSummary(start_feeling=None, end_feeling=None, shift_count=0, sentence=CANNOT_TELL)
    start, end = known[0].feeling, known[-1].feeling
    if not shifts:
        sentence = f"Started and ended with {start} ({_shift_text(0)})."
    else:
        sentence = f"Started with {start}, ended with {end} ({_shift_text(len(shifts))})."
    return TimelineSummary(start_feeling=start, end_feeling=end, shift_count=len(shifts), sentence=sentence)
