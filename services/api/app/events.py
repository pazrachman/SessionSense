"""Consumes worker progress events from job.events and applies them to SQLite."""

from __future__ import annotations

import json
import logging
import threading

from pika.exceptions import AMQPError
from pydantic import ValidationError

from app.db import Database
from app.schemas import JobEvent
from shared import queues
from shared.config import Settings
from shared.rabbitmq import connect_with_retry, consume, declare_queues

logger = logging.getLogger(__name__)

RECONNECT_DELAY_SECONDS = 5.0


class InvalidJobEvent(ValueError):
    """The message is not a valid job event (it gets rejected, not requeued)."""


def apply_job_event(db: Database, body: bytes) -> bool:
    """Apply one event. Returns False for an unknown job (the message is dropped)."""
    try:
        event = JobEvent.model_validate(json.loads(body))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise InvalidJobEvent("job event is not valid JSON") from None
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "event" for e in exc.errors()})
        raise InvalidJobEvent(f"invalid job event fields: {', '.join(fields)}") from None

    if not db.update_state(event.job_id, event.stage, event.status, event.reason):
        logger.warning("Ignoring event for unknown job %s", event.job_id)
        return False
    logger.info("Job %s is now %s/%s", event.job_id, event.stage, event.status)
    return True


class JobEventConsumer:
    """Background thread with its own RabbitMQ connection; reconnects if it drops."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self._settings = settings
        self._db = db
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
                    lambda body: apply_job_event(self._db, body),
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
