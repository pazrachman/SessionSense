"""Analyzer interface and implementations, selected with ANALYZER=stub|llm.

An analyzer returns the model's raw findings and questions; the citation check
(shared.citations) decides what is kept.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from shared.analysis_prompt import PROMPT_VERSION, RESPONSE_SCHEMA, SYSTEM_PROMPT, build_user_message
from shared.config import Settings

logger = logging.getLogger(__name__)

EXCHANGE_SIZE = 4
EXCHANGE_STEP = 3  # windows overlap by one turn: a question and its answer stay together
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_CALLS_PER_JOB = 3
MAX_INPUT_CHARS_PER_CALL = 24_000


@dataclass(frozen=True)
class ExchangeTurn:
    turn_id: str
    role: str  # "therapist" | "client"
    text: str


Exchange = list[ExchangeTurn]


def build_exchanges(
    turns: Sequence[ExchangeTurn], size: int = EXCHANGE_SIZE, step: int = EXCHANGE_STEP
) -> list[Exchange]:
    """Consecutive windows of ``size`` turns, advancing by ``step`` (overlap = size - step).

    With overlap >= 1 every pair of adjacent turns appears together in some window.
    """
    if not 0 < step <= size:
        raise ValueError("need 0 < step <= size")
    turns = list(turns)
    if len(turns) <= size:
        return [turns] if turns else []
    windows, start = [], 0
    while True:
        windows.append(turns[start:start + size])
        if start + size >= len(turns):
            return windows
        start += step


@dataclass
class ModelOutput:
    """Raw, unchecked model output merged over all calls of one job."""

    findings: list[Any] = field(default_factory=list)
    follow_up_questions: list[Any] = field(default_factory=list)
    insufficient_evidence: bool = False
    calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"findings": self.findings, "follow_up_questions": self.follow_up_questions,
                "insufficient_evidence": self.insufficient_evidence}


class AnalysisError(Exception):
    """Analyzer failure; ``reason`` is short and safe to show. ``calls`` = model calls made."""

    def __init__(self, reason: str, calls: int = 0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.calls = calls


class Analyzer(ABC):
    name: str
    model: str

    @property
    @abstractmethod
    def cache_identity(self) -> str:
        """Analyzer + model + prompt version + settings; part of the analysis cache key."""

    @abstractmethod
    def analyze(self, exchanges: Sequence[Exchange]) -> ModelOutput: ...


class AnalyzerStub(Analyzer):
    """Deterministic stand-in for the LLM, built from the input turns.

    Returns one finding per exchange that has client turns, one follow-up
    question, and ONE DELIBERATELY INVALID finding citing a therapist turn, so
    the citation check is visible in local runs.
    """

    name = "stub"
    model = "stub"

    @property
    def cache_identity(self) -> str:
        return f"stub:v1:prompt-{PROMPT_VERSION}:window-{EXCHANGE_SIZE}-{EXCHANGE_STEP}"

    def analyze(self, exchanges: Sequence[Exchange]) -> ModelOutput:
        all_turns = [turn for exchange in exchanges for turn in exchange]
        client_ids = [t.turn_id for t in all_turns if t.role == "client"]
        therapist_ids = [t.turn_id for t in all_turns if t.role == "therapist"]

        findings: list[Any] = []
        for exchange in exchanges:
            ids = [t.turn_id for t in exchange if t.role == "client"]
            if ids:
                findings.append({"topic": "session", "feeling": "unclear", "client_turn_ids": ids,
                                 "explanation": "Stub analysis: no model was called."})
        if therapist_ids:
            findings.append({
                "topic": "stub-check", "feeling": "unclear", "client_turn_ids": [therapist_ids[0]],
                "explanation": "Deliberately invalid stub item: cites a therapist turn as client "
                               "evidence so the citation check can be seen rejecting it.",
            })
        questions = []
        if client_ids:
            questions.append({
                "question": "Stub question: what would the client like to explore next about this part of the session?",
                "reason": "Stub analysis: no model was called.",
                "client_turn_ids": [client_ids[0]],
            })
        return ModelOutput(findings, questions, insufficient_evidence=not client_ids, calls=1)


class _UnusableOutput(Exception):
    """The model answered, but the output cannot be used; worth one retry."""


def _status_reason(status_code: int) -> str:
    if status_code in (401, 403):
        return "LLM provider rejected the API key"
    if status_code == 402:
        return "LLM account has no credit"
    if status_code == 429:
        return "LLM rate limit reached; please retry later"
    if status_code >= 500:
        return f"LLM provider unavailable (HTTP {status_code})"
    return f"LLM request was rejected (HTTP {status_code})"


def _batch_exchanges(exchanges: Sequence[Exchange], max_chars: int) -> list[list[Exchange]]:
    """Greedy batching by prompt size; an oversized exchange gets a batch of its own."""
    batches: list[list[Exchange]] = []
    current: list[Exchange] = []
    size = 0
    for exchange in exchanges:
        length = sum(len(t.text) + 40 for t in exchange)
        if current and size + length > max_chars:
            batches.append(current)
            current, size = [], 0
        current.append(exchange)
        size += length
    if current:
        batches.append(current)
    return batches


def parse_model_content(content: Any) -> dict[str, Any]:
    """Parse the model's message content into the expected top-level shape."""
    if not isinstance(content, str):
        raise _UnusableOutput("Model returned no content")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise _UnusableOutput("Model returned invalid JSON") from None
    if not isinstance(data, dict):
        raise _UnusableOutput("Model returned JSON in an unexpected shape")
    findings = data.get("findings", [])
    questions = data.get("follow_up_questions", [])
    if not isinstance(findings, list) or not isinstance(questions, list):
        raise _UnusableOutput("Model returned JSON in an unexpected shape")
    return {"findings": findings, "follow_up_questions": questions,
            "insufficient_evidence": bool(data.get("insufficient_evidence", False))}


class OpenRouterAnalyzer(Analyzer):
    """OpenRouter chat completions with structured JSON output, at most a few calls per job."""

    name = "llm"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        client: httpx.Client | None = None,
        max_calls: int = MAX_CALLS_PER_JOB,
        max_input_chars: int = MAX_INPUT_CHARS_PER_CALL,
    ) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is required when ANALYZER=llm")
        self._api_key = api_key
        self.model = model
        self._max_tokens = max_tokens
        self._max_calls = max_calls
        self._max_input_chars = max_input_chars
        self._client = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))

    @property
    def cache_identity(self) -> str:
        return (f"openrouter:{self.model}:prompt-{PROMPT_VERSION}:max_tokens-{self._max_tokens}"
                f":temperature-0:window-{EXCHANGE_SIZE}-{EXCHANGE_STEP}")

    def analyze(self, exchanges: Sequence[Exchange]) -> ModelOutput:
        batches = _batch_exchanges(exchanges, self._max_input_chars)
        if len(batches) > self._max_calls:
            raise AnalysisError(
                f"Transcript too long for analysis (would need {len(batches)} model calls, "
                f"limit {self._max_calls})"
            )
        output = ModelOutput()
        insufficient: list[bool] = []
        for index, batch in enumerate(batches):
            batches_left = len(batches) - index - 1
            attempts = 0
            while True:
                output.calls += 1
                attempts += 1
                try:
                    data = self._call(batch, output.calls)
                    break
                except _UnusableOutput as exc:
                    if output.calls + batches_left >= self._max_calls:
                        suffix = f" after {attempts} attempts" if attempts > 1 else ""
                        raise AnalysisError(f"{exc}{suffix}", calls=output.calls) from None
                    logger.warning("Model output unusable (%s); retrying", exc)
                except AnalysisError as exc:
                    exc.calls = output.calls
                    raise
            output.findings += data["findings"]
            output.follow_up_questions += data["follow_up_questions"]
            insufficient.append(data["insufficient_evidence"])
        output.insufficient_evidence = bool(insufficient) and all(insufficient)
        return output

    def _call(self, batch: list[Exchange], call_number: int) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(batch)},
            ],
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "session_analysis", "strict": True, "schema": RESPONSE_SCHEMA},
            },
        }
        logger.info("LLM call %d: model %s, %d exchanges", call_number, self.model, len(batch))
        try:
            response = self._client.post(
                OPENROUTER_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}", "X-Title": "SessionSense"},
            )
        except httpx.TimeoutException:
            raise AnalysisError("LLM request timed out") from None
        except httpx.HTTPError as exc:
            raise AnalysisError(f"Could not reach the LLM provider ({type(exc).__name__})") from None

        if response.status_code != 200:
            logger.warning("LLM provider returned HTTP %d", response.status_code)
            raise AnalysisError(_status_reason(response.status_code))
        try:
            data = response.json()
        except ValueError:
            raise AnalysisError("LLM provider returned an invalid response") from None
        if isinstance(data, dict) and data.get("error"):
            code = data["error"].get("code") if isinstance(data["error"], dict) else None
            raise AnalysisError(f"LLM provider error ({code})" if isinstance(code, int) else "LLM provider error")
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise _UnusableOutput("Model returned no content") from None
        if choice.get("finish_reason") == "length":
            raise _UnusableOutput("Model output was cut off at max_tokens")
        return parse_model_content(content)


def create_analyzer(settings: Settings) -> Analyzer:
    if settings.analyzer == "stub":
        return AnalyzerStub()
    if settings.analyzer == "llm":
        return OpenRouterAnalyzer(settings.llm_api_key, settings.llm_model, settings.llm_max_tokens)
    raise ValueError(f"Unknown analyzer: {settings.analyzer!r}")
