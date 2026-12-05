import sqlite3

from app.db import Database

OLD_SCHEMA = """
CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL, source_type TEXT NOT NULL,
    youtube_url TEXT NOT NULL, start_seconds REAL NOT NULL, duration_seconds REAL NOT NULL,
    media_kind TEXT, media_uri TEXT, stage TEXT NOT NULL, status TEXT NOT NULL, status_reason TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE turns (
    job_id TEXT NOT NULL, turn_id TEXT NOT NULL, position INTEGER NOT NULL, speaker TEXT NOT NULL,
    start_seconds REAL NOT NULL, end_seconds REAL NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (job_id, turn_id)
);
INSERT INTO jobs VALUES ('j1', 'alice', 'Old', 'transcript', 'https://youtu.be/abc', 0, 60, NULL, NULL,
                         'roles', 'waiting', NULL, '2026-12-01', '2026-12-01');
INSERT INTO turns VALUES ('j1', 't1', 1, 'Speaker 0', 0, 1, 'hi');
"""


def test_existing_database_gets_new_columns_and_keeps_rows(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_SCHEMA)

    db = Database(path)
    db.init_schema()
    db.init_schema()  # idempotent

    job = db.get_job("j1", "alice")
    assert (job["provider_calls"], job["cache_hits"], job["analysis_queued_at"]) == (0, 0, None)
    (turn,) = db.list_turns("j1")
    assert turn["speaker_label"] == "Speaker 0"  # falls back to speaker for old rows
    assert db.speaker_labels("j1") == ["Speaker 0"]
