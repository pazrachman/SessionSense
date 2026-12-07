"""RabbitMQ helpers built on pika's BlockingConnection."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from collections.abc import Callable, Iterable
from typing import Any

import pika
from pika.adapters.blocking_connection import BlockingChannel
from pika.exceptions import AMQPConnectionError

from shared import tracing
from shared.config import Settings

logger = logging.getLogger(__name__)

MessageHandler = Callable[[bytes], None]


def connection_parameters(settings: Settings) -> pika.ConnectionParameters:
    return pika.ConnectionParameters(
        host=settings.rabbitmq_host,
        port=settings.rabbitmq_port,
        virtual_host=settings.rabbitmq_vhost,
        credentials=pika.PlainCredentials(settings.rabbitmq_user, settings.rabbitmq_password),
        heartbeat=60,
        blocked_connection_timeout=300,
        connection_attempts=1,  # retries are handled by connect_with_retry
    )


def connect_with_retry(
    settings: Settings,
    *,
    max_attempts: int | None = None,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    connection_factory: Callable[[pika.ConnectionParameters], Any] = pika.BlockingConnection,
) -> pika.BlockingConnection:
    """Connect to RabbitMQ, retrying with exponential backoff until the broker is up.

    ``max_attempts=None`` retries forever. ``sleep`` and ``connection_factory``
    are injectable for tests.
    """
    params = connection_parameters(settings)
    delay = initial_delay
    attempt = 0
    while True:
        attempt += 1
        try:
            connection = connection_factory(params)
        except AMQPConnectionError as exc:
            # Only the exception type is logged: messages are not guaranteed secret-free.
            if max_attempts is not None and attempt >= max_attempts:
                logger.error(
                    "Giving up connecting to RabbitMQ at %s:%s after %d attempts (%s)",
                    settings.rabbitmq_host, settings.rabbitmq_port, attempt, type(exc).__name__,
                )
                raise
            logger.warning(
                "RabbitMQ at %s:%s not reachable (attempt %d, %s); retrying in %.1fs",
                settings.rabbitmq_host, settings.rabbitmq_port, attempt,
                type(exc).__name__, delay,
            )
            sleep(delay)
            delay = min(delay * 2, max_delay)
            continue
        logger.info(
            "Connected to RabbitMQ at %s:%s (attempt %d)",
            settings.rabbitmq_host, settings.rabbitmq_port, attempt,
        )
        return connection


def declare_queues(channel: BlockingChannel, queue_names: Iterable[str]) -> None:
    """Declare durable queues (idempotent)."""
    for name in queue_names:
        channel.queue_declare(queue=name, durable=True)
        logger.info("Declared durable queue '%s'", name)


def publish_json(channel: BlockingChannel, queue: str, payload: dict[str, Any]) -> None:
    """Publish a persistent JSON message to a queue via the default exchange."""
    channel.basic_publish(
        exchange="",
        routing_key=queue,
        body=json.dumps(payload).encode("utf-8"),
        properties=pika.BasicProperties(
            content_type="application/json",
            delivery_mode=pika.DeliveryMode.Persistent,
        ),
    )


def consume(
    channel: BlockingChannel,
    queue: str,
    handler: MessageHandler,
    *,
    on_tick: Callable[[], None] | None = None,
    inactivity_timeout: float = 5.0,
    stop_event: threading.Event | None = None,
    poll_interval: float = 1.0,
) -> None:
    """Consume messages one at a time until ``stop_event`` is set (forever if None).

    Each message is handled in a separate thread so that long work (FFmpeg,
    remote APIs) does not starve the connection. pika channels are not
    thread-safe, so the handler thread never touches ``channel``: while it runs,
    this (consumer) thread keeps processing heartbeats, then acks the message
    itself when ``handler`` returns, or rejects it (no requeue) when it raises.

    ``on_tick`` runs on every loop iteration, including idle ones and while a
    handler is running, which lets workers refresh a liveness heartbeat.
    ``stop_event`` is checked between messages, at least every
    ``inactivity_timeout`` seconds; a running handler is allowed to finish.

    The handler runs in a CONSUMER span that continues the trace context found
    in the message headers (shared.tracing.run_traced).
    """
    channel.basic_qos(prefetch_count=1)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="message-handler")
    try:
        for method, properties, body in channel.consume(
            queue, inactivity_timeout=inactivity_timeout
        ):
            if stop_event is not None and stop_event.is_set():
                channel.cancel()  # unacked deliveries go back to the queue
                return
            if on_tick is not None:
                on_tick()
            if method is None:  # inactivity timeout, no message
                continue

            headers = getattr(properties, "headers", None)
            # The span starts on the handler thread, where the handler's publishes happen.
            future = executor.submit(tracing.run_traced, queue, headers, body, handler)
            _wait_keeping_connection_alive(channel, future, on_tick, poll_interval)

            error = future.exception()
            if error is not None:
                logger.error(
                    "Failed to handle message %s from '%s'; rejecting it",
                    method.delivery_tag, queue, exc_info=error,
                )
                channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            else:
                channel.basic_ack(delivery_tag=method.delivery_tag)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _wait_keeping_connection_alive(
    channel: BlockingChannel,
    future: Future[None],
    on_tick: Callable[[], None] | None,
    poll_interval: float,
) -> None:
    """Block until ``future`` is done, servicing heartbeats on the consumer thread."""
    while True:
        done, _ = wait([future], timeout=poll_interval)
        if done:
            return
        channel.connection.process_data_events(time_limit=0)
        if on_tick is not None:
            on_tick()
