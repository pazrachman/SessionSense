"""Consumes worker progress events from job.events and applies them to SQLite."""

from __future__ import annotations

import json
import logging
import threading

from pika.exceptions import AMQPError
from pydantic import ValidationError

from app.db import Database, NewTurn
from app.schemas import JobEvent
from shared import queues
from shared.config import Settings
from shared.rabbitmq import connect_with_retry, consume, declare_queues
from shared.storage import ObjectNotFound, Storage, StorageError
from shared.transcription import Transcript

logger = logging.getLogger(__name__)

RECONNECT_DELAY_SECONDS = 5.0
ROLES_PROMPT = (
    "Transcript ready: confirm which speaker is the therapist and which is the client "
    "via POST /jobs/{job_id}/roles."
)


class InvalidJobEvent(ValueError):
    """The message is not a valid job event (it gets rejected, not requeued)."""


def apply_job_event(db: Database, storage: Storage, body: bytes) -> bool:
    """Apply one event. Returns False if it was ignored (unknown job or stale event)."""
    try:
        event = JobEvent.model_validate(json.loads(body))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise InvalidJobEvent("job event is not valid JSON") from None
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "event" for e in exc.errors()})
        raise InvalidJobEvent(f"invalid job event fields: {', '.join(fields)}") from None

    if event.stage == "transcription" and event.status == "finished":
        return _apply_transcription(db, storage, event)

    if not db.update_state(event.job_id, event.stage, event.status, event.reason):
        logger.warning("Ignoring event for unknown job %s", event.job_id)
        return False
    logger.info("Job %s is now %s/%s", event.job_id, event.stage, event.status)
    return True


def _fail_transcription(db: Database, job_id: str, reason: str) -> bool:
    logger.warning("Transcription of job %s rejected: %s", job_id, reason)
    return db.update_state(job_id, "transcription", "failed", reason)


def _apply_transcription(db: Database, storage: Storage, event: JobEvent) -> bool:
    job = db.get_job_any_owner(event.job_id)
    if job is None:
        logger.warning("Ignoring event for unknown job %s", event.job_id)
        return False
    if job["stage"] not in ("media", "transcription"):
        logger.warning("Ignoring late transcription result for job %s (stage %s)", event.job_id, job["stage"])
        return False
    if not event.transcript_key:
        return _fail_transcription(db, event.job_id, "Transcription finished without a transcript")

    try:
        transcript = Transcript.from_dict(storage.get_json(event.transcript_key))
    except ObjectNotFound:
        return _fail_transcription(db, event.job_id, "Transcript file not found in storage")
    except StorageError:
        return _fail_transcription(db, event.job_id, "Could not load the transcript from storage")
    except ValueError:
        return _fail_transcription(db, event.job_id, "Transcript file is invalid")

    if len(transcript.speakers) < 2:
        return _fail_transcription(
            db, event.job_id, "Only one speaker detected; a session needs a therapist and a client"
        )

    applied = db.apply_transcription(
        event.job_id,
        transcript_key=event.transcript_key,
        transcriber=event.transcriber,
        cache_hit=bool(event.cache_hit),
        turns=[NewTurn(t.speaker, t.start, t.end, t.text) for t in transcript.turns],
        reason=ROLES_PROMPT.format(job_id=event.job_id),
    )
    if applied:
        logger.info(
            "Job %s transcript stored: %d turns, waiting for role confirmation (cache_hit=%s)",
            event.job_id, len(transcript.turns), bool(event.cache_hit),
        )
    return applied


class JobEventConsumer:
    """Background thread with its own RabbitMQ connection; reconnects if it drops."""

    def __init__(self, settings: Settings, db: Database, storage: Storage) -> None:
        self._settings = settings
        self._db = db
        self._storage = storage
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="job-events-consumer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            connection = None
            try:
                connection = connect_with_retry(self._settings, max_attempts=1)
                channel = connection.channel()
                declare_queues(channel, [queues.JOB_EVENTS])
                logger.info("Listening for job events on '%s'", queues.JOB_EVENTS)
                consume(
                    channel,
                    queues.JOB_EVENTS,
                    lambda body: apply_job_event(self._db, self._storage, body),
                    inactivity_timeout=1.0,
                    stop_event=self._stop,
                )
            except AMQPError as exc:
                logger.warning(
                    "Job event consumer lost RabbitMQ (%s); retrying in %.0fs",
                    type(exc).__name__, RECONNECT_DELAY_SECONDS,
                )
            except Exception:
                logger.exception("Job event consumer crashed; restarting")
            finally:
                if connection is not None and connection.is_open:
                    try:
                        connection.close()
                    except AMQPError:
                        pass
            self._stop.wait(RECONNECT_DELAY_SECONDS)
