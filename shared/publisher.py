"""Publishing pipeline messages to RabbitMQ."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from typing import Any

import pika
from pika.adapters.blocking_connection import BlockingChannel
from pika.exceptions import AMQPError

from shared import tracing
from shared.config import Settings
from shared.rabbitmq import connect_with_retry

logger = logging.getLogger(__name__)


class PublishError(Exception):
    """A message could not be delivered to the broker."""


class RabbitPublisher:
    """Thread-safe publisher of persistent JSON messages to durable queues.

    Keeps one connection open (created on first use) and reconnects once if a
    publish fails. Every message must contain a ``job_id``. Tests subclass this
    and override ``_send``.

    Each publish runs in a PRODUCER span; its trace context and the time the
    job was queued travel in the message headers (see shared.tracing).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._connection: pika.BlockingConnection | None = None
        self._channel: BlockingChannel | None = None
        self._declared: set[str] = set()

    def publish(self, queue: str, payload: Mapping[str, Any], *, queued_at: str | None = None) -> None:
        """``queued_at`` (ISO 8601) defaults to now; the analysis queue passes the
        job's analysis_queued_at so the worker can record the real wait."""
        if not payload.get("job_id"):
            raise ValueError("Every pipeline message must include a job_id")
        body = json.dumps(dict(payload)).encode("utf-8")

        with tracing.publish_span(queue, payload, queued_at) as headers, self._lock:
            last_error = ""
            for attempt in (1, 2):
                try:
                    self._send(queue, body, headers)
                    return
                except AMQPError as exc:
                    last_error = type(exc).__name__
                    logger.warning(
                        "Publishing to '%s' failed (attempt %d, %s)", queue, attempt, last_error
                    )
                    self._reset()
            raise PublishError(f"Could not publish to '{queue}' ({last_error})")

    def close(self) -> None:
        with self._lock:
            self._reset()

    def _send(self, queue: str, body: bytes, headers: Mapping[str, str] | None = None) -> None:
        channel = self._ensure_channel()
        if queue not in self._declared:
            channel.queue_declare(queue=queue, durable=True)
            self._declared.add(queue)
        channel.basic_publish(
            exchange="",
            routing_key=queue,
            body=body,
            properties=pika.BasicProperties(
                content_type="application/json",
                delivery_mode=pika.DeliveryMode.Persistent,
                headers=dict(headers or {}),
            ),
        )

    def _ensure_channel(self) -> BlockingChannel:
        if self._channel is None or not self._channel.is_open:
            self._reset()
            # Bounded retries: a request must not hang while the broker is down.
            self._connection = connect_with_retry(
                self._settings, max_attempts=3, initial_delay=0.5, max_delay=2.0
            )
            self._channel = self._connection.channel()
            self._channel.confirm_delivery()  # broker confirms each publish
        return self._channel

    def _reset(self) -> None:
        connection, self._connection, self._channel = self._connection, None, None
        self._declared.clear()
        if connection is not None and connection.is_open:
            try:
                connection.close()
            except AMQPError:
                pass
