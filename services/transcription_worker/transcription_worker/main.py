"""Transcription worker: turns excerpt audio into a diarized transcript (with an S3 cache)."""

from __future__ import annotations

import logging

from shared import queues
from shared.rabbitmq import MessageHandler
from shared.transcription import create_transcriber
from shared.worker import WorkerContext, run_worker
from transcription_worker.handler import TranscriptionJobHandler

logger = logging.getLogger(__name__)


def make_handler(ctx: WorkerContext) -> MessageHandler:
    transcriber = create_transcriber(ctx.settings)
    logger.info("Using transcriber '%s' (%s)", transcriber.name, transcriber.cache_identity)
    return TranscriptionJobHandler(ctx.storage, ctx.publisher, transcriber)


def main() -> None:
    run_worker("transcription_worker", queues.TRANSCRIPTION_JOBS, make_handler)


if __name__ == "__main__":
    main()
