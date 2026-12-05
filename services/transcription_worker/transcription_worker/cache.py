"""Transcript cache in S3, keyed on the exact audio bytes and the transcriber configuration.

Cutting the same upload twice yields byte-identical WAV files (verified with
the pinned FFmpeg build), so hashing the audio is enough to recognize reruns.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

from shared.storage import Storage
from shared.transcription import Transcript

logger = logging.getLogger(__name__)

CACHE_PREFIX = "transcripts/cache/"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(audio_sha256: str, cache_identity: str) -> str:
    combined = hashlib.sha256(f"{audio_sha256}|{cache_identity}".encode()).hexdigest()
    return f"{CACHE_PREFIX}{combined}.json"


class TranscriptCache:
    def __init__(self, storage: Storage) -> None:
        self._storage = storage

    def get(self, key: str) -> Transcript | None:
        if not self._storage.exists(key):
            return None
        try:
            return Transcript.from_dict(self._storage.get_json(key)["transcript"])
        except (ValueError, KeyError, TypeError):
            logger.warning("Ignoring corrupt transcript cache entry %s", key)
            return None

    def put(self, key: str, audio_sha256: str, cache_identity: str, transcript: Transcript) -> None:
        self._storage.put_json(
            key,
            {
                "audio_sha256": audio_sha256,
                "cache_identity": cache_identity,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "transcript": transcript.to_dict(),
            },
        )
