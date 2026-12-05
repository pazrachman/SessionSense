"""Handles media.jobs messages: cut the excerpt, extract audio, queue transcription."""

from __future__ import annotations

import json
import logging
import re
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from media_worker.ffmpeg import (
    FFMPEG_TIMEOUT_SECONDS,
    MEDIA_KINDS,
    PROBE_TIMEOUT_SECONDS,
    CommandError,
    ProbeResult,
    build_ffmpeg_args,
    build_probe_args,
    parse_probe,
    run_command,
)
from shared import queues
from shared.publisher import RabbitPublisher
from shared.storage import ObjectNotFound, Storage, StorageError

logger = logging.getLogger(__name__)

# A supplied clip may differ from duration_seconds by max(2 s, 5 %) before we warn.
CLIP_TOLERANCE_SECONDS = 2.0
CLIP_TOLERANCE_RATIO = 0.05
# A full video may end this much before start + duration (rounding of durations).
END_TOLERANCE_SECONDS = 1.0

Runner = Callable[[list[str], float], str]


class MediaJobError(Exception):
    """Expected failure; ``reason`` is shown to the user (no file contents, no keys)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def clip_key(job_id: str) -> str:
    return f"clips/{job_id}/clip.mp4"


def audio_key(job_id: str) -> str:
    return f"clips/{job_id}/audio.wav"


@dataclass(frozen=True)
class MediaJob:
    job_id: str
    media_kind: str
    start_seconds: float
    duration_seconds: float
    source_key: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> MediaJob:
        try:
            job_id = str(uuid.UUID(str(payload["job_id"])))
            media_kind = payload["media_kind"]
            start = float(payload["start_seconds"])
            duration = float(payload["duration_seconds"])
            source_key = payload["source_key"]
        except (KeyError, TypeError, ValueError):
            raise MediaJobError("Invalid media job message") from None
        if media_kind not in MEDIA_KINDS or not isinstance(source_key, str) or not source_key:
            raise MediaJobError("Invalid media job message")
        if start < 0 or duration <= 0:
            raise MediaJobError("Invalid excerpt: start must be >= 0 and duration > 0")
        return cls(job_id, media_kind, start, duration, source_key)


def _fmt(seconds: float) -> str:
    return f"{seconds:.1f}".removesuffix(".0")


class MediaJobHandler:
    """Callable message handler; dependencies are injected for tests."""

    def __init__(
        self,
        storage: Storage,
        publisher: RabbitPublisher,
        run: Runner = run_command,
        work_root: str | Path | None = None,
    ) -> None:
        self._storage = storage
        self._publisher = publisher
        self._run = run
        self._work_root = work_root

    def __call__(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        job_id = payload.get("job_id") if isinstance(payload, dict) else None
        if not isinstance(job_id, str) or not job_id:
            # Without a job_id no status can be reported; drop (ack) the message.
            logger.error("Dropping media message without a job_id")
            return

        try:
            self._process(MediaJob.from_payload(payload))
        except MediaJobError as exc:
            logger.warning("Media job %s failed: %s", job_id, exc.reason)
            self._event(job_id, "failed", exc.reason)
        except StorageError as exc:
            logger.error("Media job %s failed: %s", job_id, exc)
            self._event(job_id, "failed", "Storage error while processing media; please retry")
        except Exception as exc:
            logger.exception("Media job %s failed unexpectedly", job_id)
            self._event(
                job_id, "failed", f"Internal error while processing media ({type(exc).__name__})"
            )

    def _process(self, job: MediaJob) -> None:
        if self._storage.exists(clip_key(job.job_id)) and self._storage.exists(audio_key(job.job_id)):
            logger.info("Outputs for job %s already exist; skipping FFmpeg", job.job_id)
            self._finish(job, "Media already processed; queued for transcription.")
            return

        self._event(job.job_id, "running", "Preparing the excerpt video and audio.")
        with tempfile.TemporaryDirectory(prefix="media-", dir=self._work_root) as tmp:
            work = Path(tmp)
            suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(job.source_key).suffix)[:10]
            source = work / f"source{suffix}"
            try:
                self._storage.download_file(job.source_key, source)
            except ObjectNotFound:
                raise MediaJobError("Uploaded file not found in storage") from None

            probe = self._probe(source)
            note = self._check_duration(job, probe)

            clip, audio = work / "clip.mp4", work / "audio.wav"
            args = build_ffmpeg_args(
                source, clip, audio, job.media_kind, job.start_seconds, job.duration_seconds
            )
            logger.info("Running FFmpeg for job %s (%s)", job.job_id, job.media_kind)
            try:
                self._run(args, FFMPEG_TIMEOUT_SECONDS)
            except CommandError as exc:
                message = str(exc).replace(str(work) + "/", "").replace(str(work), "")
                raise MediaJobError(f"FFmpeg failed: {message}") from None

            # Audio last: "both outputs exist" then means a complete run.
            self._storage.upload_file(clip, clip_key(job.job_id), "video/mp4")
            self._storage.upload_file(audio, audio_key(job.job_id), "audio/wav")

        reason = "Excerpt video and audio ready; queued for transcription."
        self._finish(job, f"{reason} Note: {note}." if note else reason)

    def _probe(self, source: Path) -> ProbeResult:
        try:
            probe = parse_probe(self._run(build_probe_args(source), PROBE_TIMEOUT_SECONDS))
        except (CommandError, ValueError):
            raise MediaJobError("The file is not a readable video or audio file") from None
        if not probe.has_audio:
            raise MediaJobError("The file has no audio track")
        return probe

    def _check_duration(self, job: MediaJob, probe: ProbeResult) -> str | None:
        """Fail if a full video is too short; return a warning note for an off-length clip."""
        if job.media_kind == "full_video":
            end = job.start_seconds + job.duration_seconds
            if job.start_seconds >= probe.duration_seconds:
                raise MediaJobError(
                    f"Excerpt starts at {_fmt(job.start_seconds)} s but the video is only "
                    f"{_fmt(probe.duration_seconds)} s long"
                )
            if end > probe.duration_seconds + END_TOLERANCE_SECONDS:
                raise MediaJobError(
                    f"Excerpt {_fmt(job.start_seconds)}-{_fmt(end)} s is past the end of the "
                    f"video ({_fmt(probe.duration_seconds)} s)"
                )
            return None

        tolerance = max(CLIP_TOLERANCE_SECONDS, CLIP_TOLERANCE_RATIO * job.duration_seconds)
        if abs(probe.duration_seconds - job.duration_seconds) > tolerance:
            note = (
                f"clip is {_fmt(probe.duration_seconds)} s long but duration_seconds is "
                f"{_fmt(job.duration_seconds)} s"
            )
            logger.warning("Job %s: %s", job.job_id, note)
            return note
        return None

    def _finish(self, job: MediaJob, reason: str) -> None:
        self._event(job.job_id, "finished", reason)
        self._publisher.publish(
            queues.TRANSCRIPTION_JOBS, {"job_id": job.job_id, "audio_key": audio_key(job.job_id)}
        )
        logger.info("Job %s queued for transcription", job.job_id)

    def _event(self, job_id: str, status: str, reason: str) -> None:
        self._publisher.publish(
            queues.JOB_EVENTS,
            {"job_id": job_id, "stage": "media", "status": status, "reason": reason},
        )
