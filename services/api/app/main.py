"""SessionSense HTTP API.

Run with ``uvicorn app.main:build_app --factory``; tests call ``create_app``
with their own settings, publisher and storage.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from app.db import Database
from app.events import JobEventConsumer
from app.routes import router
from shared.config import Settings
from shared.logging_setup import setup_logging
from shared.publisher import RabbitPublisher
from shared.storage import Storage
from shared.tracing import setup_tracing

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings,
    publisher: RabbitPublisher | None = None,
    storage: Storage | None = None,
    start_consumer: bool = True,
    tracer_provider: Any = None,
) -> FastAPI:
    db = Database(settings.database_path)
    publisher = publisher if publisher is not None else RabbitPublisher(settings)
    storage = storage if storage is not None else Storage(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("Starting with settings: %s", settings.describe())
        db.init_schema()
        storage.ensure_bucket()
        if not settings.user_tokens:
            logger.warning("USER_TOKENS is empty: every authenticated request will get 401")
        consumer = JobEventConsumer(settings, db, storage) if start_consumer else None
        if consumer is not None:
            consumer.start()
        logger.info("ready, SQLite database at %s", db.path)
        try:
            yield
        finally:
            logger.info("Shutting down")
            if consumer is not None:
                consumer.stop()
            publisher.close()
            if tracer_provider is not None:
                tracer_provider.shutdown()  # flush spans still waiting for export

    app = FastAPI(title="SessionSense API", version="0.3.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.db = db
    app.state.publisher = publisher
    app.state.storage = storage
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def build_app() -> FastAPI:
    settings = Settings.from_env()
    setup_logging("api", settings.log_level, settings.secret_values())
    return create_app(settings, tracer_provider=setup_tracing("api", settings))
