"""Analysis worker: finds topics, feelings and follow-up questions with citation checks."""

from __future__ import annotations

import logging

from analysis_worker.handler import AnalysisJobHandler
from shared import queues
from shared.analysis import create_analyzer
from shared.rabbitmq import MessageHandler
from shared.worker import WorkerContext, run_worker

logger = logging.getLogger(__name__)


def make_handler(ctx: WorkerContext) -> MessageHandler:
    analyzer = create_analyzer(ctx.settings)
    logger.info("Using analyzer '%s' (%s)", analyzer.name, analyzer.cache_identity)
    return AnalysisJobHandler(ctx.storage, ctx.publisher, analyzer)


def main() -> None:
    run_worker("analysis_worker", queues.ANALYSIS_JOBS, make_handler)


if __name__ == "__main__":
    main()
