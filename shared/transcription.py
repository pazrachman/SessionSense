"""Transcriber interface and implementations, selected with TRANSCRIBER=stub|deepgram."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from shared.config import Settings


@dataclass(frozen=True)
class TranscriptSegment:
    speaker: str
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class Transcript:
    language: str
    segments: tuple[TranscriptSegment, ...]

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)


class Transcriber(ABC):
    """Turns an audio file (referenced by its storage URI) into a transcript."""

    name: str

    @abstractmethod
    def transcribe(self, audio_uri: str) -> Transcript: ...


class TranscriberStub(Transcriber):
    """Returns a fixed transcript; used for local development and tests."""

    name = "stub"

    def transcribe(self, audio_uri: str) -> Transcript:
        return Transcript(
            language="en",
            segments=(
                TranscriptSegment("therapist", 0.0, 4.2, "How have you been feeling since our last session?"),
                TranscriptSegment("client", 4.5, 9.8, "A bit better. I tried the breathing exercise most days."),
                TranscriptSegment("therapist", 10.1, 13.0, "That's great. What did you notice when you did it?"),
            ),
        )


class DeepgramTranscriber(Transcriber):
    """Placeholder for the Deepgram integration (not implemented yet)."""

    name = "deepgram"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when TRANSCRIBER=deepgram")
        self._api_key = api_key

    def transcribe(self, audio_uri: str) -> Transcript:
        raise NotImplementedError("Deepgram transcription is not implemented yet")


def create_transcriber(settings: Settings) -> Transcriber:
    if settings.transcriber == "stub":
        return TranscriberStub()
    if settings.transcriber == "deepgram":
        return DeepgramTranscriber(settings.deepgram_api_key)
    raise ValueError(f"Unknown transcriber: {settings.transcriber!r}")
