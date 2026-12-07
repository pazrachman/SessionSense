"""Session and job routes."""

from __future__ import annotations

import logging
import os
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import sqlite3
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, UploadFile, status

from app.analysis_queue import queue_analysis
from app.auth import current_user
from app.db import Database, NewJob, NewTurn, utc_now
from app.schemas import (
    AnalysisResultResponse,
    AnalysisStats,
    ClipLinkResponse,
    CreateSessionsRequest,
    EmotionTimelineResponse,
    Evidence,
    FindingOut,
    QuestionOut,
    RejectedOut,
    TimelinePoint,
    TopicFindingOut,
    TopicOut,
    TopicQuestionOut,
    TopicSearchResponse,
    CreateSessionsResponse,
    FieldError,
    ItemResult,
    JobStatus,
    MediaItem,
    Role,
    SessionList,
    SessionSummary,
    TranscriptItem,
    TranscriptResponse,
    TranscriptTurn,
    validate_item,
)
from app.timeline import compute_shifts, summarize
from app.youtube import youtube_link
from shared import queues
from shared.config import Settings
from shared.publisher import PublishError, RabbitPublisher
from shared.citations import MAX_TOPIC_LENGTH, UNCLEAR, normalize_topic
from shared import tracing
from shared.storage import Storage, StorageError, clip_key

logger = logging.getLogger(__name__)
router = APIRouter()

ROLE_LABELS = frozenset({"client", "therapist"})
ANALYSIS_QUEUED_REASON = "Roles confirmed; waiting for analysis."
ACCEPTED_UPLOAD_TYPES = ("video/", "audio/", "application/octet-stream")


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_publisher(request: Request) -> RabbitPublisher:
    return request.app.state.publisher


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def media_reason(job_id: str, media_kind: str) -> str:
    what = "full session video" if media_kind == "full_video" else "pre-cut clip"
    return f"Waiting for the {what}: attach it via POST /jobs/{job_id}/media (multipart field 'file')."


def roles_reason(speakers: list[str]) -> str:
    labels = ", ".join(repr(s) for s in speakers[:10])
    return (
        f"Speaker labels ({labels}) are not 'client' or 'therapist': "
        "the owner must confirm which speaker is the client and which is the therapist."
    )


def _not_found() -> HTTPException:
    # Same response for "does not exist" and "belongs to someone else".
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")


def _job_fields(row: sqlite3.Row) -> dict[str, Any]:
    fields = dict(row)
    if row["source_type"] == "media":
        fields["transcription"] = {
            "transcriber": row["transcriber"],
            "provider_calls": row["provider_calls"],
            "cache_hits": row["cache_hits"],
        }
    if row["analysis_queued_at"] is not None:
        fields["analysis"] = _analysis_stats(row)
    return fields


def _analysis_stats(row: sqlite3.Row) -> dict[str, Any]:
    return {"analyzer": row["analyzer"], "llm_calls": row["llm_calls"],
            "cache_hits": row["analysis_cache_hits"]}


def _parse_job_id(job_id: str) -> str:
    try:
        return str(uuid.UUID(job_id))
    except ValueError:
        raise _not_found() from None


def _create_media_job(db: Database, owner: str, index: int, item: MediaItem) -> ItemResult:
    job_id = str(uuid.uuid4())
    reason = media_reason(job_id, item.media_kind)
    with tracing.job_span("job.submit", job_id, "media", attributes={"job.source_type": "media"}):
        db.create_job(
            NewJob(
                job_id=job_id, owner=owner, title=item.title, source_type="media",
                youtube_url=item.youtube_url, start_seconds=item.start_seconds,
                duration_seconds=item.duration_seconds, media_kind=item.media_kind,
                stage="media", status="waiting", status_reason=reason,
                trace_context=tracing.serialize_current_context(),
            )
        )
    return ItemResult(index=index, job_id=job_id, stage="media", status="waiting", next_step=reason)


def _create_transcript_job(
    db: Database,
    storage: Storage,
    publisher: RabbitPublisher,
    owner: str,
    index: int,
    item: TranscriptItem,
) -> ItemResult:
    job_id = str(uuid.uuid4())
    normalized = [turn.speaker.lower() for turn in item.turns]
    roles_known = set(normalized) <= ROLE_LABELS
    now = utc_now() if roles_known else None
    if roles_known:
        stage, reason = "analysis", "Transcript received; waiting for analysis."
        next_step = f"Wait for the analysis; follow progress with GET /jobs/{job_id}."
        speakers = normalized
    else:
        unique = list(dict.fromkeys(turn.speaker for turn in item.turns))
        stage, reason = "roles", roles_reason(unique)
        next_step = f"Confirm which speaker is the client and which is the therapist via POST /jobs/{job_id}/roles."
        speakers = [turn.speaker for turn in item.turns]

    with tracing.job_span("job.submit", job_id, stage, attributes={"job.source_type": "transcript"}):
        return _store_transcript_job(db, storage, publisher, owner, index, item, job_id, stage, reason,
                                     next_step, speakers, now, roles_known)


def _store_transcript_job(
    db: Database, storage: Storage, publisher: RabbitPublisher, owner: str, index: int,
    item: TranscriptItem, job_id: str, stage: str, reason: str, next_step: str,
    speakers: list[str], now: str | None, roles_known: bool,
) -> ItemResult:
    db.create_job(
        NewJob(
            job_id=job_id, owner=owner, title=item.title, source_type="transcript",
            youtube_url=item.youtube_url, start_seconds=item.start_seconds,
            duration_seconds=item.duration_seconds, media_kind=None,
            stage=stage, status="waiting", status_reason=reason,
            roles_confirmed_at=now, analysis_queued_at=now,
            trace_context=tracing.serialize_current_context(),
        ),
        [
            NewTurn(speaker=speaker, start_seconds=turn.start, end_seconds=turn.end, text=turn.text,
                    speaker_label=turn.speaker)
            for speaker, turn in zip(speakers, item.turns, strict=True)
        ],
    )

    if roles_known:
        try:
            queue_analysis(db, storage, publisher, job_id)
        except (StorageError, PublishError) as exc:
            logger.error("Could not queue transcript job %s for analysis (%s); dropping it",
                         job_id, type(exc).__name__)
            db.delete_job(job_id)
            return ItemResult(
                index=index,
                errors=[FieldError(field="item", message="Could not queue this item for analysis")],
                next_step="Please resubmit this item later.",
            )
    return ItemResult(index=index, job_id=job_id, stage=stage, status="waiting", next_step=next_step)


@router.post("/sessions", response_model=CreateSessionsResponse)
def create_sessions(
    body: CreateSessionsRequest,
    owner: str = Depends(current_user),
    db: Database = Depends(get_db),
    storage: Storage = Depends(get_storage),
    publisher: RabbitPublisher = Depends(get_publisher),
) -> CreateSessionsResponse:
    results: list[ItemResult] = []
    for index, raw in enumerate(body.items):
        item = validate_item(raw)
        if isinstance(item, list):
            results.append(
                ItemResult(index=index, errors=item, next_step="Fix the errors and resubmit this item.")
            )
        elif isinstance(item, MediaItem):
            results.append(_create_media_job(db, owner, index, item))
        else:
            results.append(_create_transcript_job(db, storage, publisher, owner, index, item))

    created = sum(1 for r in results if r.job_id)
    logger.info("User %s submitted %d items: %d created, %d invalid",
                owner, len(results), created, len(results) - created)
    return CreateSessionsResponse(created=created, failed=len(results) - created, results=results)


@router.get("/sessions", response_model=SessionList)
def list_sessions(owner: str = Depends(current_user), db: Database = Depends(get_db)) -> SessionList:
    return SessionList(sessions=[SessionSummary(**_job_fields(row)) for row in db.list_jobs(owner)])


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, owner: str = Depends(current_user), db: Database = Depends(get_db)) -> JobStatus:
    row = db.get_job(_parse_job_id(job_id), owner)
    if row is None:
        raise _not_found()
    return JobStatus(**_job_fields(row))


@router.get("/jobs/{job_id}/transcript", response_model=TranscriptResponse)
def get_transcript(
    job_id: str, owner: str = Depends(current_user), db: Database = Depends(get_db)
) -> TranscriptResponse:
    job = db.get_job(_parse_job_id(job_id), owner)
    if job is None:
        raise _not_found()
    turns = db.list_turns(job["job_id"])
    if not turns:
        raise HTTPException(status.HTTP_409_CONFLICT, "Transcript not ready yet")
    return TranscriptResponse(
        job_id=job["job_id"],
        stage=job["stage"],
        status=job["status"],
        roles_confirmed=job["roles_confirmed_at"] is not None,
        youtube_url=job["youtube_url"],
        start_seconds=job["start_seconds"],
        turns=[
            TranscriptTurn(
                turn_id=t["turn_id"], speaker=t["speaker"], speaker_label=t["speaker_label"],
                start=t["start_seconds"], end=t["end_seconds"], text=t["text"],
                youtube_link=youtube_link(job["youtube_url"], job["start_seconds"] + t["start_seconds"]),
            )
            for t in turns
        ],
    )


def _feelings_over_time(feelings: list[str]) -> list[str]:
    """Feelings in time order, collapsing consecutive repeats (frustration, relief, ...)."""
    sequence: list[str] = []
    for feeling in feelings:
        if not sequence or sequence[-1] != feeling:
            sequence.append(feeling)
    return sequence


def _require_finished_analysis(job: sqlite3.Row) -> None:
    if (job["stage"], job["status"]) != ("analysis", "finished"):
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"Analysis not ready (job is {job['stage']}/{job['status']})"
        )


def _turns_by_id(db: Database, job_id: str) -> dict[str, sqlite3.Row]:
    return {t["turn_id"]: t for t in db.list_turns(job_id)}


def _evidence(
    url: str, job_start: float, turns: dict[str, sqlite3.Row], turn_ids: list[str]
) -> list[Evidence]:
    """Quotes, speakers and times come from the stored turns, never from model text."""
    return [
        Evidence(
            turn_id=turn_id, speaker=turns[turn_id]["speaker"],
            start=turns[turn_id]["start_seconds"], end=turns[turn_id]["end_seconds"],
            quote=turns[turn_id]["text"],
            youtube_link=youtube_link(url, job_start + turns[turn_id]["start_seconds"]),
        )
        for turn_id in turn_ids if turn_id in turns
    ]


def _first_start(items: list[Evidence]) -> float:
    return min((e.start for e in items), default=float("inf"))


@router.get("/jobs/{job_id}/result", response_model=AnalysisResultResponse)
def get_result(
    job_id: str, owner: str = Depends(current_user), db: Database = Depends(get_db)
) -> AnalysisResultResponse:
    job = db.get_job(_parse_job_id(job_id), owner)
    if job is None:
        raise _not_found()
    _require_finished_analysis(job)

    turns = _turns_by_id(db, job["job_id"])

    def evidence(turn_ids: list[str]) -> list[Evidence]:
        return _evidence(job["youtube_url"], job["start_seconds"], turns, turn_ids)

    items = db.list_analysis_items(job["job_id"])
    by_topic: dict[str, list[tuple[float, int, FindingOut]]] = {}
    questions, rejected = [], []
    for item in items:
        if item["status"] == "rejected":
            rejected.append(RejectedOut(kind=item["kind"], reasons=item["rejection_reasons"], item=item["raw_item"]))
            continue
        cited = evidence(item["client_turn_ids"])
        if item["kind"] == "finding":
            finding = FindingOut(feeling=item["feeling"] or UNCLEAR, explanation=item["text"] or "", evidence=cited)
            by_topic.setdefault(item["topic"], []).append((_first_start(cited), item["position"], finding))
        else:
            questions.append(QuestionOut(question=item["text"] or "", reason=item["reason"] or "", evidence=cited))

    topics = []
    for topic, entries in sorted(by_topic.items(), key=lambda kv: min(e[:2] for e in kv[1])):
        entries.sort(key=lambda e: e[:2])  # by time, so changes of feeling stay visible
        findings = [entry[2] for entry in entries]
        topics.append(TopicOut(topic=topic, feelings_over_time=_feelings_over_time([f.feeling for f in findings]),
                               findings=findings))

    return AnalysisResultResponse(
        job_id=job["job_id"], analyzer=job["analyzer"], model=job["analysis_model"],
        prompt_version=job["prompt_version"], insufficient_evidence=bool(job["insufficient_evidence"]),
        analysis=AnalysisStats(**_analysis_stats(job)), topics=topics,
        follow_up_questions=questions, rejected=rejected,
    )


def _roles_errors(labels: list[str], mapping: dict[str, str]) -> list[FieldError]:
    errors = [FieldError(field=label, message="speaker is not mapped to a role")
              for label in labels if label not in mapping]
    errors += [FieldError(field=key, message="unknown speaker label for this transcript")
               for key in mapping if key not in labels]
    used = {mapping[label] for label in labels if label in mapping}
    errors += [FieldError(field="roles", message=f"no speaker is mapped to '{role}'")
               for role in ("therapist", "client") if role not in used]
    return errors


@router.post("/jobs/{job_id}/roles", response_model=JobStatus)
def confirm_roles(
    job_id: str,
    mapping: dict[str, Role] = Body(
        ..., examples=[{"Speaker 0": "therapist", "Speaker 1": "client"}],
        description="Every speaker label in the transcript mapped to 'therapist' or 'client'.",
    ),
    owner: str = Depends(current_user),
    db: Database = Depends(get_db),
    storage: Storage = Depends(get_storage),
    publisher: RabbitPublisher = Depends(get_publisher),
) -> JobStatus:
    job_id = _parse_job_id(job_id)
    job = db.get_job(job_id, owner)
    if job is None:
        raise _not_found()
    # A new trace per request, linked to the job's submit span.
    with tracing.job_span("job.confirm_roles", job_id, "roles", link_from=job["trace_context"]) as span:
        row = _confirm_roles(job, mapping, owner, db, storage, publisher)
        span.set_attribute("job.analysis_queued_at", row["analysis_queued_at"] or "")
    return JobStatus(**_job_fields(row))


def _confirm_roles(
    job: sqlite3.Row, mapping: dict[str, str], owner: str, db: Database, storage: Storage,
    publisher: RabbitPublisher,
) -> sqlite3.Row:
    job_id = job["job_id"]
    confirmable = (job["stage"], job["status"]) == ("roles", "waiting") or (
        job["stage"] == "analysis" and job["status"] in ("finished", "failed")
    )
    if not confirmable:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Roles can be confirmed when the job waits for roles, or after analysis has finished "
            f"or failed (job is {job['stage']}/{job['status']})",
        )
    labels = db.speaker_labels(job_id)
    if not labels:
        raise HTTPException(status.HTTP_409_CONFLICT, "Transcript not ready yet")
    errors = _roles_errors(labels, mapping)
    if errors:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, [e.model_dump() for e in errors])

    snapshot = db.confirm_roles(job_id, owner, mapping, ANALYSIS_QUEUED_REASON)
    if snapshot is None:  # state changed since we read it
        raise HTTPException(status.HTTP_409_CONFLICT, "The job changed; reload it and try again")
    try:
        queue_analysis(db, storage, publisher, job_id)
    except (StorageError, PublishError) as exc:
        logger.error("Could not queue job %s for analysis (%s); roles rolled back", job_id, type(exc).__name__)
        db.restore_roles(snapshot)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Could not queue the analysis, please retry later"
        ) from None

    logger.info("User %s confirmed roles for job %s", owner, job_id)
    row = db.get_job(job_id, owner)
    assert row is not None
    return row


def _safe_filename(name: str | None) -> str:
    base = Path(name or "").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")[:100]
    return cleaned or "upload.bin"


def _rollback_upload(db: Database, storage: Storage, job_id: str, key: str, reason: str) -> None:
    db.detach_media(job_id, reason)
    try:
        storage.delete(key)
    except StorageError:
        logger.warning("Could not delete partial upload for job %s", job_id)


@router.post("/jobs/{job_id}/media", response_model=JobStatus, status_code=status.HTTP_202_ACCEPTED)
def upload_media(
    job_id: str,
    file: UploadFile,
    owner: str = Depends(current_user),
    db: Database = Depends(get_db),
    publisher: RabbitPublisher = Depends(get_publisher),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> JobStatus:
    job_id = _parse_job_id(job_id)
    job = db.get_job(job_id, owner)
    if job is None:
        raise _not_found()
    with tracing.job_span("job.upload_media", job_id, "media", link_from=job["trace_context"]):
        return _upload_media(job, file, owner, db, publisher, storage, settings)


def _upload_media(
    job: sqlite3.Row, file: UploadFile, owner: str, db: Database, publisher: RabbitPublisher,
    storage: Storage, settings: Settings,
) -> JobStatus:
    job_id = job["job_id"]
    if job["source_type"] != "media" or job["stage"] != "media" or job["status"] != "waiting":
        raise HTTPException(status.HTTP_409_CONFLICT, "This job is not waiting for a media file")
    if job["media_uri"] is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A media file was already uploaded for this job")
    content_type = (file.content_type or "").lower()
    if not content_type.startswith(ACCEPTED_UPLOAD_TYPES):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a video or audio file")

    # Starlette has already spooled the upload to a temp file, so its size is known.
    size = file.file.seek(0, os.SEEK_END)
    file.file.seek(0)
    if size == 0:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The uploaded file is empty")
    if size > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"File is larger than {settings.max_upload_bytes} bytes"
        )

    # Claim the job before touching storage, so a concurrent upload gets 409
    # instead of overwriting this one's object.
    key = f"originals/{job_id}/{_safe_filename(file.filename)}"
    original_reason = job["status_reason"]
    if not db.attach_media(job_id, owner, key, "Media file received; waiting for the media worker."):
        raise HTTPException(status.HTTP_409_CONFLICT, "A media file was already uploaded for this job")

    try:
        storage.upload_fileobj(file.file, key, content_type=content_type)
    except StorageError as exc:
        logger.error("Could not store media for job %s: %s", job_id, exc)
        _rollback_upload(db, storage, job_id, key, original_reason)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Could not store the file, please retry later"
        ) from None

    try:
        publisher.publish(
            queues.MEDIA_JOBS,
            {
                "job_id": job_id,
                "media_kind": job["media_kind"],
                "start_seconds": job["start_seconds"],
                "duration_seconds": job["duration_seconds"],
                "source_key": key,
            },
        )
    except PublishError:
        logger.error("Could not queue media job %s; upload rolled back", job_id)
        _rollback_upload(db, storage, job_id, key, original_reason)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Could not queue the job, please retry later"
        ) from None

    logger.info("Media for job %s stored (%d bytes) and queued", job_id, size)
    row = db.get_job(job_id, owner)
    assert row is not None
    return JobStatus(**_job_fields(row))


# ---- topic search -------------------------------------------------------


def topic_matches(term: str, topic: str) -> bool:
    """Whole-word match of a normalized ``term`` inside a normalized ``topic``.

    "work" matches "work" and "work stress" but not "homework". Any non-word
    character (space, hyphen, ...) separates words, so "worth" matches "self-worth".
    """
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", topic) is not None


@router.get("/topics/search", response_model=TopicSearchResponse)
def search_topics(
    topic: str = Query(..., min_length=1, max_length=MAX_TOPIC_LENGTH,
                       description="Whole words, case-insensitive: 'work' matches 'work stress', not 'homework'."),
    owner: str = Depends(current_user),
    db: Database = Depends(get_db),
) -> TopicSearchResponse:
    term = normalize_topic(topic)  # same normalization as stored topics
    if not term:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "topic must not be blank")

    # Findings grouped by job; jobs stay in the query's order (oldest session first).
    by_job: dict[str, list[dict[str, Any]]] = {}
    for item in db.kept_findings_containing(owner, term):
        if topic_matches(term, item["topic"] or ""):
            by_job.setdefault(item["job_id"], []).append(item)

    questions_by_job: dict[str, list[dict[str, Any]]] = {}
    for question in db.kept_questions(list(by_job)):
        questions_by_job.setdefault(question["job_id"], []).append(question)

    results: list[TopicFindingOut] = []
    questions: list[TopicQuestionOut] = []
    for job_id, findings in by_job.items():
        first = findings[0]
        title, url, job_start = first["title"], first["youtube_url"], first["job_start_seconds"]
        turns = _turns_by_id(db, job_id)

        session_findings = []
        for item in findings:
            cited = _evidence(url, job_start, turns, item["client_turn_ids"])
            session_findings.append((_first_start(cited), item["position"], TopicFindingOut(
                session_title=title, job_id=job_id, topic=item["topic"],
                feeling=item["feeling"] or UNCLEAR, explanation=item["text"] or "", evidence=cited,
            )))
        session_findings.sort(key=lambda entry: entry[:2])
        results += [entry[2] for entry in session_findings]

        cited_turns = {turn_id for item in findings for turn_id in item["client_turn_ids"]}
        session_questions = []
        for question in questions_by_job.get(job_id, []):
            if cited_turns.isdisjoint(question["client_turn_ids"]):
                continue
            cited = _evidence(url, job_start, turns, question["client_turn_ids"])
            session_questions.append((_first_start(cited), question["position"], TopicQuestionOut(
                session_title=title, job_id=job_id, question=question["text"] or "",
                reason=question["reason"] or "", evidence=cited,
            )))
        session_questions.sort(key=lambda entry: entry[:2])
        questions += [entry[2] for entry in session_questions]

    logger.info("User %s searched topics: %d findings in %d sessions", owner, len(results), len(by_job))
    return TopicSearchResponse(topic=term, results=results, follow_up_questions=questions)


# ---- clip links ---------------------------------------------------------


def _seconds(value: float) -> str:
    """Compact media-fragment time: 3.5 -> '3.5', 8.0 -> '8', at most 3 decimals."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def media_fragment(start: float, end: float) -> str:
    return f"#t={_seconds(start)},{_seconds(end)}"


@router.get("/jobs/{job_id}/clip-link", response_model=ClipLinkResponse)
def get_clip_link(
    job_id: str,
    response: Response,
    turn_id: str | None = Query(None, max_length=20, pattern=r"^t[1-9][0-9]*$",
                                description="Play only this turn: appends #t=<start>,<end>."),
    owner: str = Depends(current_user),
    db: Database = Depends(get_db),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> ClipLinkResponse:
    job = db.get_job(_parse_job_id(job_id), owner)
    if job is None:
        raise _not_found()
    job_id = job["job_id"]
    if job["source_type"] == "transcript":
        raise HTTPException(status.HTTP_404_NOT_FOUND, {
            "message": "This session was submitted as a transcript, so no clip is stored; "
                       f"use the YouTube links in GET /jobs/{job_id}/transcript or /result instead.",
            "youtube_link": youtube_link(job["youtube_url"], job["start_seconds"]),
        })
    if job["stage"] == "media":
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Clip not ready yet (job is {job['stage']}/{job['status']})")

    turn = None
    if turn_id is not None:
        turn = db.get_turn(job_id, turn_id)
        if turn is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Turn not found")

    key = clip_key(job_id)
    ttl = settings.clip_link_ttl_seconds
    try:
        if not storage.exists(key):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "The clip for this job is missing from storage")
        url = storage.presigned_url(key, ttl)
    except StorageError as exc:
        logger.error("Could not sign a clip link for job %s (%s)", job_id, type(exc).__name__)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Could not create the clip link, please retry later"
        ) from None
    if turn is not None:
        url += media_fragment(turn["start_seconds"], turn["end_seconds"])

    response.headers["Cache-Control"] = "no-store"  # the URL is a short-lived credential
    expires_at = (datetime.now(UTC) + timedelta(seconds=ttl)).isoformat(timespec="seconds")
    # Never log the URL itself.
    logger.info("Issued clip link for job %s (turn %s, expires in %ds)", job_id, turn_id or "-", ttl)
    return ClipLinkResponse(
        job_id=job_id, url=url, expires_in_seconds=ttl, expires_at=expires_at, turn_id=turn_id,
        start=turn["start_seconds"] if turn is not None else None,
        end=turn["end_seconds"] if turn is not None else None,
    )


# ---- emotion timeline ---------------------------------------------------


@router.get("/jobs/{job_id}/emotion-timeline", response_model=EmotionTimelineResponse)
def get_emotion_timeline(
    job_id: str, owner: str = Depends(current_user), db: Database = Depends(get_db)
) -> EmotionTimelineResponse:
    """Feelings over the session, from stored kept findings and turns only (no model calls)."""
    job = db.get_job(_parse_job_id(job_id), owner)
    if job is None:
        raise _not_found()
    _require_finished_analysis(job)

    turns = _turns_by_id(db, job["job_id"])
    entries: list[tuple[float, int, TimelinePoint]] = []
    for item in db.list_analysis_items(job["job_id"]):
        if (item["kind"], item["status"]) != ("finding", "kept"):
            continue
        cited = sorted(_evidence(job["youtube_url"], job["start_seconds"], turns, item["client_turn_ids"]),
                       key=lambda e: e.start)
        if not cited:  # no stored turn left to place it on the timeline
            continue
        first = cited[0]
        entries.append((first.start, item["position"], TimelinePoint(
            time=first.start, topic=item["topic"] or "", feeling=item["feeling"] or UNCLEAR,
            turn_ids=[e.turn_id for e in cited], quote=first.quote, youtube_link=first.youtube_link,
        )))
    entries.sort(key=lambda entry: entry[:2])
    points = [entry[2] for entry in entries]

    shifts = compute_shifts(points)
    return EmotionTimelineResponse(job_id=job["job_id"], points=points, shifts=shifts,
                                   summary=summarize(points, shifts))
