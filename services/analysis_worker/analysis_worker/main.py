"""Analysis worker: will produce a structured review of a session transcript."""

from __future__ import annotations

import logging

from shared import queues
from shared.analysis import create_analyzer
from shared.config import Settings
from shared.rabbitmq import MessageHandler
from shared.worker import run_worker

logger = logging.getLogger(__name__)


def make_handler(settings: Settings) -> MessageHandler:
    analyzer = create_analyzer(settings)
    logger.info("Using analyzer '%s'", analyzer.name)

    def handle(body: bytes) -> None:
        # Message bodies may contain session data, so only their size is logged.
        logger.info("Received analysis job (%d bytes); processing not implemented yet", len(body))

    return handle


def main() -> None:
    run_worker("analysis_worker", queues.ANALYSIS_JOBS, make_handler)


if __name__ == "__main__":
    main()
