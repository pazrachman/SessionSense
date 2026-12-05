"""FFmpeg/ffprobe command builders (pure) and a small subprocess runner."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

FFMPEG_TIMEOUT_SECONDS = 30 * 60
PROBE_TIMEOUT_SECONDS = 60
MAX_ERROR_LENGTH = 200

MEDIA_KINDS = ("full_video", "clip")


class CommandError(Exception):
    """An external command failed; ``str(exc)`` is a short, log-safe message."""


@dataclass(frozen=True)
class ProbeResult:
    duration_seconds: float
    has_audio: bool
    has_video: bool


def build_probe_args(source: Path) -> list[str]:
    return [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_entries", "format=duration:stream=codec_type",
        str(source),
    ]


def parse_probe(output: str) -> ProbeResult:
    """Parse ffprobe JSON. Raises ValueError if the duration is missing or invalid."""
    data = json.loads(output)
    stream_types = {stream.get("codec_type") for stream in data.get("streams", [])}
    try:
        duration = float(data["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("ffprobe output has no duration") from None
    if duration <= 0:
        raise ValueError("ffprobe reported a non-positive duration")
    return ProbeResult(duration, "audio" in stream_types, "video" in stream_types)


def _seconds(value: float) -> str:
    return f"{value:.3f}"


def build_ffmpeg_args(
    source: Path,
    clip_out: Path,
    audio_out: Path,
    media_kind: str,
    start_seconds: float,
    duration_seconds: float,
) -> list[str]:
    """One FFmpeg run producing the excerpt video (H.264/AAC MP4) and mono 16 kHz WAV.

    full_video: cut [start, start + duration] with input-side seeking, which
    applies to both outputs. clip: use the whole file as supplied. Always
    re-encodes so cuts are frame-accurate (stream copy cuts at keyframes).
    """
    if media_kind not in MEDIA_KINDS:
        raise ValueError(f"unknown media_kind {media_kind!r}")
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
    if media_kind == "full_video":
        args += ["-ss", _seconds(start_seconds), "-t", _seconds(duration_seconds)]
    args += ["-i", str(source)]
    # Excerpt video; "?" keeps audio-only sources working.
    args += [
        "-map", "0:v:0?", "-map", "0:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(clip_out),
    ]
    # Audio for transcription.
    args += [
        "-map", "0:a:0", "-vn",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(audio_out),
    ]
    return args


def last_error_line(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    message = lines[-1] if lines else "no error output"
    return message[:MAX_ERROR_LENGTH]


def run_command(args: list[str], timeout: float) -> str:
    """Run a command and return stdout; raises CommandError with a short message."""
    try:
        completed = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError:
        raise CommandError(f"{args[0]} is not installed") from None
    except subprocess.TimeoutExpired:
        raise CommandError(f"{args[0]} timed out after {timeout:g} s") from None
    if completed.returncode != 0:
        raise CommandError(last_error_line(completed.stderr))
    return completed.stdout
