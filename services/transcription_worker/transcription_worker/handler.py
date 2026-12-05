"""Handles transcription.jobs messages: audio -> (cached) transcript -> job.events."""

from __future__ import annotations

import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any

from shared import queues
from shared.publisher import RabbitPublisher
from shared.storage import ObjectNotFound, Storage, StorageError
from shared.transcription import Transcriber, TranscriptionError
from transcription_worker.cache import TranscriptCache, cache_key, sha256_file

logger = logging.getLogger(__name__)


class TranscriptionJobError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def transcript_key(job_id: str) -> str:
    return f"transcripts/{job_id}.json"


class TranscriptionJobHandler:
    """Callable message handler. Counts provider calls and cache hits since startup."""

    def __init__(
        self,
        storage: Storage,
        publisher: RabbitPublisher,
        transcriber: Transcriber,
        work_root: str | Path | None = None,
    ) -> None:
        self._storage = storage
        self._publisher = publisher
        self._transcriber = transcriber
        self._cache = TranscriptCache(storage)
        self._work_root = work_root
        self.provider_calls = 0
        self.cache_hits = 0

    def __call__(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        job_id = payload.get("job_id") if isinstance(payload, dict) else None
        if not isinstance(job_id, str) or not job_id:
            logger.error("Dropping transcription message without a job_id")
            return

        try:
            self._process(job_id, payload.get("audio_key"))
        except (TranscriptionJobError, TranscriptionError) as exc:
            logger.warning("Transcription job %s failed: %s", job_id, exc.reason)
            self._event(job_id, "failed", exc.reason)
        except StorageError as exc:
            logger.error("Transcription job %s failed: %s", job_id, exc)
            self._event(job_id, "failed", "Storage error while transcribing; please retry")
        except Exception as exc:
            logger.exception("Transcription job %s failed unexpectedly", job_id)
            self._event(job_id, "failed", f"Internal error while transcribing ({type(exc).__name__})")

    def _process(self, job_id: str, audio_key: Any) -> None:
        try:
            job_id = str(uuid.UUID(job_id))
        except ValueError:
            raise TranscriptionJobError("Invalid transcription job message") from None
        if not isinstance(audio_key, str) or not audio_key:
            raise TranscriptionJobError("Invalid transcription job message")

        self._event(job_id, "running", "Transcribing the audio.")
        identity = self._transcriber.cache_identity
        with tempfile.TemporaryDirectory(prefix="transcription-", dir=self._work_root) as tmp:
            audio = Path(tmp) / "audio.wav"
            try:
                self._storage.download_file(audio_key, audio)
            except ObjectNotFound:
                raise TranscriptionJobError("Audio file not found in storage") from None

            audio_sha256 = sha256_file(audio)
            key = cache_key(audio_sha256, identity)
            transcript = self._cache.get(key)
            cache_hit = transcript is not None
            if cache_hit:
                self.cache_hits += 1
            else:
                self.provider_calls += 1  # counted before the call: a failed call still costs
                transcript = self._transcriber.transcribe(audio)
                self._cache.put(key, audio_sha256, identity, transcript)

        assert transcript is not None
        output_key = transcript_key(job_id)
        self._storage.put_json(
            output_key,
            {
                "job_id": job_id,
                "transcriber": self._transcriber.name,
                "cache_identity": identity,
                "audio_sha256": audio_sha256,
                "source": "cache" if cache_hit else "provider",
                "language": transcript.language,
                "turns": [t.to_dict(turn_id=f"t{i}") for i, t in enumerate(transcript.turns, start=1)],
            },
        )

        source = "cache" if cache_hit else self._transcriber.name
        logger.info(
            "Job %s transcribed via %s: %d turns, %d speakers (provider_calls=%d cache_hits=%d)",
            job_id, source, len(transcript.turns), len(transcript.speakers),
            self.provider_calls, self.cache_hits,
        )
        self._event(
            job_id, "finished",
            f"Transcribed {len(transcript.turns)} turns from {len(transcript.speakers)} speakers ({source}).",
            transcript_key=output_key, cache_hit=cache_hit, transcriber=self._transcriber.name,
        )

    def _event(self, job_id: str, status: str, reason: str, **extra: Any) -> None:
        self._publisher.publish(
            queues.JOB_EVENTS,
            {"job_id": job_id, "stage": "transcription", "status": status, "reason": reason, **extra},
        )
