"""Common entry point for queue workers."""

from __future__ import annotations

import logging
import signal
from collections.abc import Callable
from types import FrameType

from shared.config import Settings
from shared.health import touch
from shared.logging_setup import setup_logging
from shared.rabbitmq import MessageHandler, connect_with_retry, consume, declare_queues

logger = logging.getLogger(__name__)


def _exit_on_sigterm(signum: int, _frame: FrameType | None) -> None:
    # As PID 1 in a container, Python ignores SIGTERM unless a handler is set.
    raise SystemExit(0)


def run_worker(
    service_name: str,
    queue: str,
    handler_factory: Callable[[Settings], MessageHandler],
) -> None:
    """Load settings, connect to RabbitMQ, declare ``queue`` and consume it forever."""
    settings = Settings.from_env()
    setup_logging(service_name, settings.log_level, settings.secret_values())
    signal.signal(signal.SIGTERM, _exit_on_sigterm)

    logger.info("Starting with settings: %s", settings.describe())
    handler = handler_factory(settings)

    connection = connect_with_retry(settings)
    try:
        channel = connection.channel()
        declare_queues(channel, [queue])

        def heartbeat() -> None:
            touch(settings.worker_heartbeat_file)

        heartbeat()
        logger.info("ready, waiting for messages on queue '%s'", queue)
        consume(channel, queue, handler, on_tick=heartbeat)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Shutting down")
    finally:
        if connection.is_open:
            connection.close()
