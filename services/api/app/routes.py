"""Session and job routes."""

from __future__ import annotations

import logging
import os
import re
import uuid
from pathlib import Path

import sqlite3
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, UploadFile, status

from app.analysis_queue import queue_analysis
from app.auth import current_user
from app.db import Database, NewJob, NewTurn, utc_now
from app.schemas import (
    CreateSessionsRequest,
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
from app.youtube import youtube_link
from shared import queues
from shared.config import Settings
from shared.publisher import PublishError, RabbitPublisher
from shared.storage import Storage, StorageError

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
    return fields


def _parse_job_id(job_id: str) -> str:
    try:
        return str(uuid.UUID(job_id))
    except ValueError:
        raise _not_found() from None


def _create_media_job(db: Database, owner: str, index: int, item: MediaItem) -> ItemResult:
    job_id = str(uuid.uuid4())
    reason = media_reason(job_id, item.media_kind)
    db.create_job(
        NewJob(
            job_id=job_id, owner=owner, title=item.title, source_type="media",
            youtube_url=item.youtube_url, start_seconds=item.start_seconds,
            duration_seconds=item.duration_seconds, media_kind=item.media_kind,
            stage="media", status="waiting", status_reason=reason,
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

    db.create_job(
        NewJob(
            job_id=job_id, owner=owner, title=item.title, source_type="transcript",
            youtube_url=item.youtube_url, start_seconds=item.start_seconds,
            duration_seconds=item.duration_seconds, media_kind=None,
            stage=stage, status="waiting", status_reason=reason,
            roles_confirmed_at=now, analysis_queued_at=now,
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
    return JobStatus(**_job_fields(row))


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
