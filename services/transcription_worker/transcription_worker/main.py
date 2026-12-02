"""Transcription worker: will turn session audio into a transcript."""

from __future__ import annotations

import logging

from shared import queues
from shared.config import Settings
from shared.rabbitmq import MessageHandler
from shared.transcription import create_transcriber
from shared.worker import run_worker

logger = logging.getLogger(__name__)


def make_handler(settings: Settings) -> MessageHandler:
    transcriber = create_transcriber(settings)
    logger.info("Using transcriber '%s'", transcriber.name)

    def handle(body: bytes) -> None:
        # Message bodies may contain session data, so only their size is logged.
        logger.info("Received transcription job (%d bytes); processing not implemented yet", len(body))

    return handle


def main() -> None:
    run_worker("transcription_worker", queues.TRANSCRIPTION_JOBS, make_handler)


if __name__ == "__main__":
    main()
