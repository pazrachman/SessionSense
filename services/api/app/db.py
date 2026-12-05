"""SQLite storage for jobs (one per submitted session item) and transcript turns."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id           TEXT PRIMARY KEY,
    owner            TEXT NOT NULL,
    title            TEXT NOT NULL,
    source_type      TEXT NOT NULL CHECK (source_type IN ('media', 'transcript')),
    youtube_url      TEXT NOT NULL,
    start_seconds    REAL NOT NULL CHECK (start_seconds >= 0),
    duration_seconds REAL NOT NULL CHECK (duration_seconds > 0),
    media_kind       TEXT CHECK (media_kind IS NULL OR media_kind IN ('full_video', 'clip')),
    media_uri        TEXT,  -- where the uploaded file is stored; NULL until uploaded
    stage            TEXT NOT NULL CHECK (stage IN ('media', 'transcription', 'roles', 'analysis')),
    status           TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'finished', 'failed')),
    status_reason    TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_owner_created ON jobs (owner, created_at);

CREATE TABLE IF NOT EXISTS turns (
    job_id        TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
    turn_id       TEXT NOT NULL,     -- stable per job: t1, t2, ...
    position      INTEGER NOT NULL,  -- numeric order ('t10' sorts before 't2' as text)
    speaker       TEXT NOT NULL,
    start_seconds REAL NOT NULL,     -- relative to the excerpt start
    end_seconds   REAL NOT NULL,
    text          TEXT NOT NULL,
    PRIMARY KEY (job_id, turn_id)
);
CREATE INDEX IF NOT EXISTS idx_turns_job ON turns (job_id);
"""

JOB_COLUMNS = (
    "job_id, owner, title, source_type, youtube_url, start_seconds, duration_seconds, "
    "media_kind, media_uri, stage, status, status_reason, created_at, updated_at"
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class NewJob:
    job_id: str
    owner: str
    title: str
    source_type: str
    youtube_url: str
    start_seconds: float
    duration_seconds: float
    media_kind: str | None
    stage: str
    status: str
    status_reason: str | None


@dataclass(frozen=True)
class NewTurn:
    speaker: str
    start_seconds: float
    end_seconds: float
    text: str


class Database:
    """Thin wrapper opening one short-lived connection per operation (thread-safe)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:  # commit on success, rollback on error
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            # WAL lets the event consumer thread write while requests read.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)
        finally:
            conn.close()

    def create_job(self, job: NewJob, turns: Sequence[NewTurn] = ()) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                f"INSERT INTO jobs ({JOB_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)",
                (
                    job.job_id, job.owner, job.title, job.source_type, job.youtube_url,
                    job.start_seconds, job.duration_seconds, job.media_kind,
                    job.stage, job.status, job.status_reason, now, now,
                ),
            )
            conn.executemany(
                "INSERT INTO turns (job_id, turn_id, position, speaker, start_seconds, "
                "end_seconds, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (job.job_id, f"t{i}", i, t.speaker, t.start_seconds, t.end_seconds, t.text)
                    for i, t in enumerate(turns, start=1)
                ],
            )

    def get_job(self, job_id: str, owner: str) -> sqlite3.Row | None:
        """Return the job only if ``owner`` owns it."""
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_id = ? AND owner = ?", (job_id, owner)
            ).fetchone()

    def list_jobs(self, owner: str) -> list[sqlite3.Row]:
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE owner = ? "
                "ORDER BY created_at DESC, rowid DESC",
                (owner,),
            ).fetchall()

    def list_turns(self, job_id: str) -> list[sqlite3.Row]:
        with self.transaction() as conn:
            return conn.execute(
                "SELECT turn_id, speaker, start_seconds, end_seconds, text FROM turns "
                "WHERE job_id = ? ORDER BY position",
                (job_id,),
            ).fetchall()

    def attach_media(self, job_id: str, owner: str, media_uri: str, reason: str) -> bool:
        """Record an upload if the job is still waiting for one. False if not (race/state)."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET media_uri = ?, status_reason = ?, updated_at = ? "
                "WHERE job_id = ? AND owner = ? AND stage = 'media' AND status = 'waiting' "
                "AND media_uri IS NULL",
                (media_uri, reason, utc_now(), job_id, owner),
            )
            return cursor.rowcount == 1

    def detach_media(self, job_id: str, reason: str) -> None:
        """Undo attach_media (used when the media job could not be queued)."""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET media_uri = NULL, status_reason = ?, updated_at = ? "
                "WHERE job_id = ?",
                (reason, utc_now(), job_id),
            )

    def update_state(self, job_id: str, stage: str, status: str, reason: str | None) -> bool:
        """Apply a progress event. False if the job does not exist."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET stage = ?, status = ?, status_reason = ?, updated_at = ? "
                "WHERE job_id = ?",
                (stage, status, reason, utc_now(), job_id),
            )
            return cursor.rowcount == 1
