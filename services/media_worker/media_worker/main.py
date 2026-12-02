"""Media worker: will prepare uploaded recordings (e.g. normalize audio) for transcription."""

from __future__ import annotations

import logging

from shared import queues
from shared.config import Settings
from shared.rabbitmq import MessageHandler
from shared.worker import run_worker

logger = logging.getLogger(__name__)


def make_handler(_settings: Settings) -> MessageHandler:
    def handle(body: bytes) -> None:
        # Message bodies may contain session data, so only their size is logged.
        logger.info("Received media job (%d bytes); processing not implemented yet", len(body))

    return handle


def main() -> None:
    run_worker("media_worker", queues.MEDIA_JOBS, make_handler)


if __name__ == "__main__":
    main()
