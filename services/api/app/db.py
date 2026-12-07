"""SQLite storage for jobs (one per submitted session item) and transcript turns."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id             TEXT PRIMARY KEY,
    owner              TEXT NOT NULL,
    title              TEXT NOT NULL,
    source_type        TEXT NOT NULL CHECK (source_type IN ('media', 'transcript')),
    youtube_url        TEXT NOT NULL,
    start_seconds      REAL NOT NULL CHECK (start_seconds >= 0),
    duration_seconds   REAL NOT NULL CHECK (duration_seconds > 0),
    media_kind         TEXT CHECK (media_kind IS NULL OR media_kind IN ('full_video', 'clip')),
    media_uri          TEXT,  -- S3 key of the uploaded original; NULL until uploaded
    stage              TEXT NOT NULL CHECK (stage IN ('media', 'transcription', 'roles', 'analysis')),
    status             TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'finished', 'failed')),
    status_reason      TEXT,
    transcript_key     TEXT,  -- S3 key of the raw (diarized) transcript
    transcriber        TEXT,
    provider_calls     INTEGER NOT NULL DEFAULT 0,
    cache_hits         INTEGER NOT NULL DEFAULT 0,
    roles_confirmed_at TEXT,
    analysis_queued_at TEXT,
    result_key         TEXT,  -- S3 key of the latest analysis result
    analyzer           TEXT,
    analysis_model     TEXT,
    prompt_version     TEXT,
    llm_calls          INTEGER NOT NULL DEFAULT 0,
    analysis_cache_hits INTEGER NOT NULL DEFAULT 0,
    insufficient_evidence INTEGER,
    trace_context      TEXT,  -- W3C trace context (JSON) of the submit span; never secrets
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_owner_created ON jobs (owner, created_at);

CREATE TABLE IF NOT EXISTS turns (
    job_id        TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
    turn_id       TEXT NOT NULL,     -- stable per job: t1, t2, ...
    position      INTEGER NOT NULL,  -- numeric order ('t10' sorts before 't2' as text)
    speaker       TEXT NOT NULL,     -- role once confirmed ('client'/'therapist'), else the label
    speaker_label TEXT,              -- original label, e.g. 'Speaker 0'
    start_seconds REAL NOT NULL,     -- relative to the excerpt start
    end_seconds   REAL NOT NULL,
    text          TEXT NOT NULL,
    PRIMARY KEY (job_id, turn_id)
);
CREATE INDEX IF NOT EXISTS idx_turns_job ON turns (job_id);

-- Items of the latest analysis: kept findings/questions and rejected items.
CREATE TABLE IF NOT EXISTS analysis_items (
    job_id            TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
    item_id           TEXT NOT NULL,  -- f1.. kept findings, q1.. kept questions, r1.. rejected
    kind              TEXT NOT NULL CHECK (kind IN ('finding', 'question')),
    status            TEXT NOT NULL CHECK (status IN ('kept', 'rejected')),
    position          INTEGER NOT NULL,
    topic             TEXT,
    feeling           TEXT,
    text              TEXT,  -- explanation (finding) or question
    reason            TEXT,  -- why the question is worth asking
    client_turn_ids   TEXT NOT NULL DEFAULT '[]',  -- JSON list
    rejection_reasons TEXT NOT NULL DEFAULT '[]',  -- JSON list
    raw_item          TEXT,  -- the model's original item (rejected items only)
    PRIMARY KEY (job_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_analysis_items_job ON analysis_items (job_id);
CREATE INDEX IF NOT EXISTS idx_analysis_items_topic ON analysis_items (topic, status);
"""

# Columns added after the first release: (table, column, definition). Applied to
# existing databases at startup since CREATE TABLE IF NOT EXISTS skips them.
MIGRATIONS = (
    ("jobs", "transcript_key", "TEXT"),
    ("jobs", "transcriber", "TEXT"),
    ("jobs", "provider_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "cache_hits", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "roles_confirmed_at", "TEXT"),
    ("jobs", "analysis_queued_at", "TEXT"),
    ("turns", "speaker_label", "TEXT"),
    ("jobs", "result_key", "TEXT"),
    ("jobs", "analyzer", "TEXT"),
    ("jobs", "analysis_model", "TEXT"),
    ("jobs", "prompt_version", "TEXT"),
    ("jobs", "llm_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "analysis_cache_hits", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "insufficient_evidence", "INTEGER"),
    ("jobs", "trace_context", "TEXT"),
)

JOB_COLUMNS = (
    "job_id, owner, title, source_type, youtube_url, start_seconds, duration_seconds, "
    "media_kind, media_uri, stage, status, status_reason, transcript_key, transcriber, "
    "provider_calls, cache_hits, roles_confirmed_at, analysis_queued_at, result_key, analyzer, "
    "analysis_model, prompt_version, llm_calls, analysis_cache_hits, insufficient_evidence, "
    "trace_context, created_at, updated_at"
)
TURN_COLUMNS = (
    "turn_id, speaker, COALESCE(speaker_label, speaker) AS speaker_label, "
    "start_seconds, end_seconds, text"
)
# Stages/statuses at which roles may be (re)confirmed.
ROLES_CONFIRMABLE_SQL = (
    "((stage = 'roles' AND status = 'waiting') "
    "OR (stage = 'analysis' AND status IN ('finished', 'failed')))"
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
    roles_confirmed_at: str | None = None
    analysis_queued_at: str | None = None
    trace_context: str | None = None


@dataclass(frozen=True)
class NewTurn:
    speaker: str
    start_seconds: float
    end_seconds: float
    text: str
    speaker_label: str | None = None  # defaults to speaker


@dataclass(frozen=True)
class NewAnalysisItem:
    item_id: str
    kind: str  # finding | question
    status: str  # kept | rejected
    topic: str | None = None
    feeling: str | None = None
    text: str | None = None
    reason: str | None = None
    client_turn_ids: Sequence[str] = ()
    rejection_reasons: Sequence[str] = ()
    raw_item: Any = None


@dataclass(frozen=True)
class RolesSnapshot:
    """State before a role confirmation, used to roll it back."""

    job_id: str
    job: dict[str, Any]
    speakers: dict[str, str]  # turn_id -> speaker


def _insert_turns(conn: sqlite3.Connection, job_id: str, turns: Sequence[NewTurn]) -> None:
    conn.executemany(
        "INSERT INTO turns (job_id, turn_id, position, speaker, speaker_label, start_seconds, "
        "end_seconds, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (job_id, f"t{i}", i, t.speaker, t.speaker_label or t.speaker,
             t.start_seconds, t.end_seconds, t.text)
            for i, t in enumerate(turns, start=1)
        ],
    )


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
            with conn:
                for table, column, definition in MIGRATIONS:
                    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                    if column not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        finally:
            conn.close()

    # ---- jobs -----------------------------------------------------------

    def create_job(self, job: NewJob, turns: Sequence[NewTurn] = ()) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO jobs (job_id, owner, title, source_type, youtube_url, start_seconds, "
                "duration_seconds, media_kind, stage, status, status_reason, roles_confirmed_at, "
                "analysis_queued_at, trace_context, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.job_id, job.owner, job.title, job.source_type, job.youtube_url,
                    job.start_seconds, job.duration_seconds, job.media_kind,
                    job.stage, job.status, job.status_reason,
                    job.roles_confirmed_at, job.analysis_queued_at, job.trace_context, now, now,
                ),
            )
            _insert_turns(conn, job.job_id, turns)

    def delete_job(self, job_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))

    def get_job(self, job_id: str, owner: str) -> sqlite3.Row | None:
        """Return the job only if ``owner`` owns it."""
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_id = ? AND owner = ?", (job_id, owner)
            ).fetchone()

    def get_job_any_owner(self, job_id: str) -> sqlite3.Row | None:
        """For internal event handling only."""
        with self.transaction() as conn:
            return conn.execute(f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_id = ?", (job_id,)).fetchone()

    def list_jobs(self, owner: str) -> list[sqlite3.Row]:
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE owner = ? "
                "ORDER BY created_at DESC, rowid DESC",
                (owner,),
            ).fetchall()

    # ---- turns ----------------------------------------------------------

    def list_turns(self, job_id: str) -> list[sqlite3.Row]:
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {TURN_COLUMNS} FROM turns WHERE job_id = ? ORDER BY position", (job_id,)
            ).fetchall()

    def speaker_labels(self, job_id: str) -> list[str]:
        """Distinct original speaker labels, in order of first appearance."""
        return list(dict.fromkeys(row["speaker_label"] for row in self.list_turns(job_id)))

    # ---- media ----------------------------------------------------------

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

    # ---- progress -------------------------------------------------------

    def update_state(self, job_id: str, stage: str, status: str, reason: str | None) -> bool:
        """Apply a progress event. False if the job does not exist."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET stage = ?, status = ?, status_reason = ?, updated_at = ? "
                "WHERE job_id = ?",
                (stage, status, reason, utc_now(), job_id),
            )
            return cursor.rowcount == 1

    def apply_transcription(
        self,
        job_id: str,
        *,
        transcript_key: str,
        transcriber: str | None,
        cache_hit: bool,
        turns: Sequence[NewTurn],
        reason: str,
    ) -> bool:
        """Store a finished transcription and move the job to roles/waiting.

        Only applies while the job is at the media or transcription stage, so a
        late or redelivered event cannot overwrite confirmed roles. Returns False
        if nothing was applied.
        """
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET stage = 'roles', status = 'waiting', status_reason = ?, "
                "transcript_key = ?, transcriber = ?, provider_calls = provider_calls + ?, "
                "cache_hits = cache_hits + ?, roles_confirmed_at = NULL, updated_at = ? "
                "WHERE job_id = ? AND stage IN ('media', 'transcription')",
                (reason, transcript_key, transcriber, 0 if cache_hit else 1, 1 if cache_hit else 0,
                 utc_now(), job_id),
            )
            if cursor.rowcount != 1:
                return False
            conn.execute("DELETE FROM turns WHERE job_id = ?", (job_id,))
            _insert_turns(conn, job_id, turns)
            return True

    # ---- roles / analysis -----------------------------------------------

    def confirm_roles(
        self, job_id: str, owner: str, mapping: Mapping[str, str], reason: str
    ) -> RolesSnapshot | None:
        """Apply a label -> role mapping and move the job to analysis/waiting.

        Atomic and conditional on the job being confirmable, so concurrent
        requests cannot both succeed. Returns a snapshot for rollback, or None.
        """
        now = utc_now()
        with self.transaction() as conn:
            before = conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_id = ? AND owner = ? AND "
                f"{ROLES_CONFIRMABLE_SQL}",
                (job_id, owner),
            ).fetchone()
            if before is None:
                return None
            speakers = {
                row["turn_id"]: row["speaker"]
                for row in conn.execute("SELECT turn_id, speaker FROM turns WHERE job_id = ?", (job_id,))
            }
            conn.execute(
                "UPDATE jobs SET stage = 'analysis', status = 'waiting', status_reason = ?, "
                "roles_confirmed_at = ?, analysis_queued_at = ?, updated_at = ? WHERE job_id = ?",
                (reason, now, now, now, job_id),
            )
            conn.executemany(
                "UPDATE turns SET speaker = ? WHERE job_id = ? AND COALESCE(speaker_label, speaker) = ?",
                [(role, job_id, label) for label, role in mapping.items()],
            )
            return RolesSnapshot(job_id, dict(before), speakers)

    def restore_roles(self, snapshot: RolesSnapshot) -> None:
        job = snapshot.job
        with self.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET stage = ?, status = ?, status_reason = ?, roles_confirmed_at = ?, "
                "analysis_queued_at = ?, updated_at = ? WHERE job_id = ?",
                (job["stage"], job["status"], job["status_reason"], job["roles_confirmed_at"],
                 job["analysis_queued_at"], utc_now(), snapshot.job_id),
            )
            conn.executemany(
                "UPDATE turns SET speaker = ? WHERE job_id = ? AND turn_id = ?",
                [(speaker, snapshot.job_id, turn_id) for turn_id, speaker in snapshot.speakers.items()],
            )

    # ---- analysis results -----------------------------------------------

    def apply_analysis(
        self,
        job_id: str,
        *,
        result_key: str,
        analyzer: str | None,
        model: str | None,
        prompt_version: str | None,
        cache_hit: bool,
        llm_calls: int,
        insufficient_evidence: bool,
        items: Sequence[NewAnalysisItem],
        reason: str,
    ) -> bool:
        """Store a finished analysis. Only applies while analysis is waiting or running,
        so a stale result cannot replace a newer run. Returns False if not applied."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET status = 'finished', status_reason = ?, result_key = ?, analyzer = ?, "
                "analysis_model = ?, prompt_version = ?, llm_calls = llm_calls + ?, "
                "analysis_cache_hits = analysis_cache_hits + ?, insufficient_evidence = ?, updated_at = ? "
                "WHERE job_id = ? AND stage = 'analysis' AND status IN ('waiting', 'running')",
                (reason, result_key, analyzer, model, prompt_version, llm_calls, 1 if cache_hit else 0,
                 int(insufficient_evidence), utc_now(), job_id),
            )
            if cursor.rowcount != 1:
                return False
            conn.execute("DELETE FROM analysis_items WHERE job_id = ?", (job_id,))
            conn.executemany(
                "INSERT INTO analysis_items (job_id, item_id, kind, status, position, topic, feeling, "
                "text, reason, client_turn_ids, rejection_reasons, raw_item) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (job_id, i.item_id, i.kind, i.status, position, i.topic, i.feeling, i.text, i.reason,
                     json.dumps(list(i.client_turn_ids)), json.dumps(list(i.rejection_reasons)),
                     None if i.raw_item is None else json.dumps(i.raw_item, ensure_ascii=False))
                    for position, i in enumerate(items, start=1)
                ],
            )
            return True

    def add_llm_calls(self, job_id: str, calls: int) -> None:
        if calls:
            with self.transaction() as conn:
                conn.execute("UPDATE jobs SET llm_calls = llm_calls + ? WHERE job_id = ?", (calls, job_id))

    def list_analysis_items(self, job_id: str) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT item_id, kind, status, position, topic, feeling, text, reason, client_turn_ids, "
                "rejection_reasons, raw_item FROM analysis_items WHERE job_id = ? ORDER BY position",
                (job_id,),
            ).fetchall()
        return [_decode_item(row) for row in rows]

    def kept_findings_containing(self, owner: str, term: str) -> list[dict[str, Any]]:
        """Kept findings of ``owner``'s finished jobs whose topic contains ``term``.

        A coarse prefilter (substring, on topics already stored lowercase); the
        caller narrows it to whole words. Ordered oldest session first.
        """
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT j.job_id, j.title, j.youtube_url, j.start_seconds AS job_start_seconds, "
                "i.item_id, i.kind, i.status, i.position, i.topic, i.feeling, i.text, i.reason, "
                "i.client_turn_ids, i.rejection_reasons, i.raw_item "
                "FROM analysis_items i JOIN jobs j ON j.job_id = i.job_id "
                "WHERE j.owner = ? AND j.stage = 'analysis' AND j.status = 'finished' "
                "AND i.kind = 'finding' AND i.status = 'kept' AND instr(i.topic, ?) > 0 "
                "ORDER BY j.created_at, j.rowid, i.position",
                (owner, term),
            ).fetchall()
        return [_decode_item(row) for row in rows]

    def kept_questions(self, job_ids: Sequence[str]) -> list[dict[str, Any]]:
        if not job_ids:
            return []
        marks = ", ".join("?" for _ in job_ids)
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT job_id, item_id, kind, status, position, topic, feeling, text, reason, "
                "client_turn_ids, rejection_reasons, raw_item FROM analysis_items "
                f"WHERE job_id IN ({marks}) AND kind = 'question' AND status = 'kept' "
                "ORDER BY job_id, position",
                list(job_ids),
            ).fetchall()
        return [_decode_item(row) for row in rows]

    def get_turn(self, job_id: str, turn_id: str) -> sqlite3.Row | None:
        with self.transaction() as conn:
            return conn.execute(
                f"SELECT {TURN_COLUMNS} FROM turns WHERE job_id = ? AND turn_id = ?", (job_id, turn_id)
            ).fetchone()


def _decode_item(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["client_turn_ids"] = json.loads(item["client_turn_ids"])
    item["rejection_reasons"] = json.loads(item["rejection_reasons"])
    item["raw_item"] = None if item["raw_item"] is None else json.loads(item["raw_item"])
    return item
