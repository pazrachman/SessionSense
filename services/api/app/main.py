"""SessionSense HTTP API."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from shared.config import Settings
from shared.logging_setup import setup_logging

settings = Settings.from_env()
setup_logging("api", settings.log_level, settings.secret_values())
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting with settings: %s", settings.describe())
    # Make sure the SQLite file can be created on the mounted volume.
    db_path = Path(settings.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(db_path).close()
    logger.info("ready, SQLite database at %s", db_path)
    yield
    logger.info("Shutting down")


app = FastAPI(title="SessionSense API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
