"""Transcriber interface and implementations, selected with TRANSCRIBER=stub|deepgram."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from shared.config import Settings

logger = logging.getLogger(__name__)

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
DEEPGRAM_MODEL = "nova-3"
DEEPGRAM_FLAGS = ("diarize", "smart_format", "utterances")
MIN_TURN_SECONDS = 0.01


class TranscriptionError(Exception):
    """Provider failure; ``reason`` is short and safe to show (no key, no transcript text)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Turn:
    speaker: str
    start: float  # seconds from the excerpt start
    end: float
    text: str

    def to_dict(self, turn_id: str | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {"speaker": self.speaker, "start": self.start, "end": self.end,
                                "text": self.text}
        return {"turn_id": turn_id, **data} if turn_id else data


@dataclass(frozen=True)
class Transcript:
    language: str
    turns: tuple[Turn, ...]

    @property
    def speakers(self) -> list[str]:
        """Distinct speaker labels in order of first appearance."""
        return list(dict.fromkeys(turn.speaker for turn in self.turns))

    def to_dict(self) -> dict[str, Any]:
        return {"language": self.language, "turns": [turn.to_dict() for turn in self.turns]}

    @classmethod
    def from_dict(cls, data: Any) -> Transcript:
        """Validate a stored transcript document. Raises ValueError if it is malformed."""
        if not isinstance(data, dict) or not isinstance(data.get("turns"), list):
            raise ValueError("transcript must be an object with a 'turns' list")
        turns = []
        for i, raw in enumerate(data["turns"]):
            try:
                speaker, text = raw["speaker"], raw["text"]
                start, end = float(raw["start"]), float(raw["end"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"turn {i} is malformed") from None
            if not (isinstance(speaker, str) and speaker.strip() and isinstance(text, str) and text.strip()):
                raise ValueError(f"turn {i} needs a speaker and text")
            if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
                raise ValueError(f"turn {i} has invalid times")
            turns.append(Turn(speaker.strip(), start, end, text.strip()))
        if not turns:
            raise ValueError("transcript has no turns")
        return cls(str(data.get("language") or "en"), tuple(turns))


class Transcriber(ABC):
    """Turns an audio file into a diarized transcript ("Speaker N" labels)."""

    name: str

    @property
    @abstractmethod
    def cache_identity(self) -> str:
        """Provider + model + options: two runs share a cache entry only if this matches."""

    @abstractmethod
    def transcribe(self, audio_path: Path) -> Transcript: ...


class TranscriberStub(Transcriber):
    """Returns a fixed, fictional transcript; used for local development and tests."""

    name = "stub"

    @property
    def cache_identity(self) -> str:
        return "stub:v1"

    def transcribe(self, audio_path: Path) -> Transcript:
        return Transcript(
            language="en",
            turns=(
                Turn("Speaker 0", 0.0, 4.2, "How have things been at work since we last met?"),
                Turn("Speaker 1", 4.5, 11.8, "Busier. I kept the planner going, and it helped on most days."),
                Turn("Speaker 0", 12.1, 15.0, "What was different on the days it did not help?"),
                Turn("Speaker 1", 15.4, 22.6, "Meetings ran over and I stopped checking it in the afternoon."),
            ),
        )


def _status_reason(status_code: int) -> str:
    if status_code in (401, 403):
        return "Deepgram rejected the API key"
    if status_code == 402:
        return "Deepgram account has no credit"
    if status_code == 413:
        return "Audio file is too large for Deepgram"
    if status_code == 429:
        return "Deepgram rate limit reached; please retry later"
    if status_code >= 500:
        return f"Deepgram unavailable (HTTP {status_code})"
    return f"Deepgram could not process the audio (HTTP {status_code})"


def parse_deepgram_response(data: Any) -> Transcript:
    """Turn a pre-recorded API response (utterances=true, diarize=true) into turns."""
    results = data.get("results") if isinstance(data, dict) else None
    utterances = results.get("utterances") if isinstance(results, dict) else None
    if not isinstance(utterances, list):
        raise TranscriptionError("Deepgram response has no utterances")

    turns = []
    for utterance in utterances:
        try:
            text = str(utterance.get("transcript") or "").strip()
            if not text:
                continue
            speaker = int(utterance["speaker"])
            start = round(float(utterance["start"]), 3)
            end = round(float(utterance["end"]), 3)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise TranscriptionError("Deepgram response is malformed") from None
        turns.append(Turn(f"Speaker {speaker}", start, max(end, start + MIN_TURN_SECONDS), text))
    if not turns:
        raise TranscriptionError("No speech detected in the audio")

    language = "en"
    channels = results.get("channels")
    if isinstance(channels, list) and channels and isinstance(channels[0], dict):
        language = channels[0].get("detected_language") or language
    return Transcript(str(language), tuple(sorted(turns, key=lambda t: (t.start, t.end))))


class DeepgramTranscriber(Transcriber):
    """Deepgram pre-recorded API (nova-3, diarization, utterances, smart formatting)."""

    name = "deepgram"

    def __init__(self, api_key: str, client: httpx.Client | None = None, model: str = DEEPGRAM_MODEL) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when TRANSCRIBER=deepgram")
        self._api_key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0))

    @property
    def cache_identity(self) -> str:
        return f"deepgram:{self._model}:{','.join(DEEPGRAM_FLAGS)}"

    def transcribe(self, audio_path: Path) -> Transcript:
        params = {"model": self._model, **{flag: "true" for flag in DEEPGRAM_FLAGS}}
        try:
            response = self._client.post(
                DEEPGRAM_URL,
                params=params,
                headers={"Authorization": f"Token {self._api_key}", "Content-Type": "audio/wav"},
                content=audio_path.read_bytes(),
            )
        except httpx.TimeoutException:
            raise TranscriptionError("Deepgram request timed out") from None
        except httpx.HTTPError as exc:
            raise TranscriptionError(f"Could not reach Deepgram ({type(exc).__name__})") from None

        if response.status_code != 200:
            # The body is not logged: it may echo request details.
            logger.warning("Deepgram returned HTTP %d", response.status_code)
            raise TranscriptionError(_status_reason(response.status_code))
        try:
            data = response.json()
        except ValueError:
            raise TranscriptionError("Deepgram returned an invalid response") from None
        return parse_deepgram_response(data)


def create_transcriber(settings: Settings) -> Transcriber:
    if settings.transcriber == "stub":
        return TranscriberStub()
    if settings.transcriber == "deepgram":
        return DeepgramTranscriber(settings.deepgram_api_key)
    raise ValueError(f"Unknown transcriber: {settings.transcriber!r}")
