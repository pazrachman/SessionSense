"""Media worker: cuts the session excerpt with FFmpeg and extracts audio for transcription."""

from __future__ import annotations

from media_worker.handler import MediaJobHandler
from shared import queues
from shared.rabbitmq import MessageHandler
from shared.worker import WorkerContext, run_worker


def make_handler(ctx: WorkerContext) -> MessageHandler:
    return MediaJobHandler(ctx.storage, ctx.publisher)


def main() -> None:
    run_worker("media_worker", queues.MEDIA_JOBS, make_handler)


if __name__ == "__main__":
    main()
