"""Writes the role-confirmed transcript to S3 and queues the job for analysis."""

from __future__ import annotations

import logging

from app.db import Database
from shared import queues
from shared.publisher import RabbitPublisher
from shared.storage import Storage

logger = logging.getLogger(__name__)


def confirmed_transcript_key(job_id: str) -> str:
    return f"transcripts/{job_id}.confirmed.json"


def queue_analysis(db: Database, storage: Storage, publisher: RabbitPublisher, job_id: str) -> str:
    """Raises StorageError or PublishError; the caller rolls back its state change.

    The message is persistent and analysis.jobs is durable, so it waits in the
    queue while the analysis worker is stopped.
    """
    job = db.get_job_any_owner(job_id)
    if job is None:
        raise LookupError(f"job {job_id} does not exist")
    key = confirmed_transcript_key(job_id)
    storage.put_json(
        key,
        {
            "job_id": job_id,
            "title": job["title"],
            "youtube_url": job["youtube_url"],
            "start_seconds": job["start_seconds"],
            "duration_seconds": job["duration_seconds"],
            "roles_confirmed_at": job["roles_confirmed_at"],
            "turns": [
                {"turn_id": t["turn_id"], "speaker": t["speaker"], "speaker_label": t["speaker_label"],
                 "start": t["start_seconds"], "end": t["end_seconds"], "text": t["text"]}
                for t in db.list_turns(job_id)
            ],
        },
    )
    # The worker records the wait from analysis_queued_at to its start as span attributes.
    publisher.publish(queues.ANALYSIS_JOBS, {"job_id": job_id, "transcript_key": key},
                      queued_at=job["analysis_queued_at"])
    logger.info("Job %s queued for analysis", job_id)
    return key
