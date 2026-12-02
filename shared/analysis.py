"""Analyzer interface and implementations, selected with ANALYZER=stub|llm."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from shared.config import Settings


@dataclass(frozen=True)
class AnalysisResult:
    summary: str
    themes: tuple[str, ...]
    follow_up_suggestions: tuple[str, ...]


class Analyzer(ABC):
    """Produces a structured review of a session transcript."""

    name: str

    @abstractmethod
    def analyze(self, transcript_text: str) -> AnalysisResult: ...


class AnalyzerStub(Analyzer):
    """Returns a fixed analysis; used for local development and tests."""

    name = "stub"

    def analyze(self, transcript_text: str) -> AnalysisResult:
        return AnalysisResult(
            summary="Client reports modest improvement and regular practice of a breathing exercise.",
            themes=("progress", "coping strategies"),
            follow_up_suggestions=("Explore situations where the exercise helped most.",),
        )


class LLMAnalyzer(Analyzer):
    """Placeholder for the LLM integration (not implemented yet)."""

    name = "llm"

    def __init__(self, api_key: str, model: str = "") -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is required when ANALYZER=llm")
        self._api_key = api_key
        self._model = model

    def analyze(self, transcript_text: str) -> AnalysisResult:
        raise NotImplementedError("LLM analysis is not implemented yet")


def create_analyzer(settings: Settings) -> Analyzer:
    if settings.analyzer == "stub":
        return AnalyzerStub()
    if settings.analyzer == "llm":
        return LLMAnalyzer(settings.llm_api_key, settings.llm_model)
    raise ValueError(f"Unknown analyzer: {settings.analyzer!r}")
