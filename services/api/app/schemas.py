"""Request/response models and per-item validation for session submissions."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from app.youtube import video_id

Stage = Literal["media", "transcription", "roles", "analysis"]
Status = Literal["waiting", "running", "finished", "failed"]
MediaKind = Literal["full_video", "clip"]
Role = Literal["therapist", "client"]

MAX_ITEMS_PER_BATCH = 50


def validate_youtube_url(url: str) -> str:
    video_id(url)  # raises ValueError with a user-facing message
    return url


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class TurnIn(_Strict):
    speaker: str = Field(min_length=1, max_length=100)
    start: float = Field(ge=0, description="Seconds from the excerpt start")
    end: float = Field(gt=0, description="Seconds from the excerpt start")
    text: str = Field(min_length=1, max_length=20_000)

    @model_validator(mode="after")
    def _end_after_start(self) -> TurnIn:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class _ItemBase(_Strict):
    title: str = Field(min_length=1, max_length=200)
    youtube_url: str = Field(max_length=2048)
    start_seconds: float = Field(ge=0)
    duration_seconds: float = Field(gt=0)

    @field_validator("youtube_url")
    @classmethod
    def _youtube(cls, value: str) -> str:
        return validate_youtube_url(value)


class MediaItem(_ItemBase):
    source_type: Literal["media"]
    media_kind: MediaKind


class TranscriptItem(_ItemBase):
    source_type: Literal["transcript"]
    media_kind: None = None
    turns: list[TurnIn] = Field(min_length=1, max_length=5_000)

    @model_validator(mode="after")
    def _turns_fit_excerpt(self) -> TranscriptItem:
        previous_start = 0.0
        for i, turn in enumerate(self.turns):
            if turn.end > self.duration_seconds:
                raise ValueError(f"turns[{i}] ends after duration_seconds")
            if turn.start < previous_start:
                raise ValueError(f"turns[{i}] starts before the previous turn")
            previous_start = turn.start
        return self


SessionItem = Annotated[MediaItem | TranscriptItem, Field(discriminator="source_type")]
_item_adapter: TypeAdapter[MediaItem | TranscriptItem] = TypeAdapter(SessionItem)


class FieldError(BaseModel):
    field: str
    message: str


def validate_item(raw: Any) -> MediaItem | TranscriptItem | list[FieldError]:
    """Validate one item; returns the model or a list of errors (input values never echoed)."""
    try:
        return _item_adapter.validate_python(raw)
    except ValidationError as exc:
        errors = []
        for error in exc.errors(include_input=False, include_url=False):
            loc = list(error["loc"])
            if loc and loc[0] in ("media", "transcript"):  # discriminator tag
                loc = loc[1:]
            if error["type"] in ("union_tag_not_found", "union_tag_invalid"):
                field, message = "source_type", "must be 'media' or 'transcript'"
            else:
                field = ".".join(str(part) for part in loc) or "item"
                message = error["msg"].removeprefix("Value error, ")
            errors.append(FieldError(field=field, message=message))
        return errors


class CreateSessionsRequest(BaseModel):
    # Items stay untyped here so that one bad item does not reject the whole batch.
    items: list[Any] = Field(min_length=1, max_length=MAX_ITEMS_PER_BATCH)


class ItemResult(BaseModel):
    index: int
    job_id: str | None = None
    stage: Stage | None = None
    status: Status | None = None
    errors: list[FieldError] | None = None
    next_step: str


class CreateSessionsResponse(BaseModel):
    created: int
    failed: int
    results: list[ItemResult]


class TranscriptionStats(BaseModel):
    transcriber: str | None
    provider_calls: int
    cache_hits: int


class AnalysisStats(BaseModel):
    analyzer: str | None
    llm_calls: int
    cache_hits: int


class JobStatus(BaseModel):
    job_id: str
    stage: Stage
    status: Status
    status_reason: str | None
    updated_at: str
    transcription: TranscriptionStats | None = None
    analysis: AnalysisStats | None = None
    roles_confirmed_at: str | None = None
    analysis_queued_at: str | None = None


class SessionSummary(JobStatus):
    title: str
    source_type: Literal["media", "transcript"]
    youtube_url: str
    start_seconds: float
    duration_seconds: float
    media_kind: MediaKind | None
    created_at: str


class SessionList(BaseModel):
    sessions: list[SessionSummary]


class TranscriptTurn(BaseModel):
    turn_id: str
    speaker: str
    speaker_label: str
    start: float
    end: float
    text: str
    youtube_link: str


class TranscriptResponse(BaseModel):
    job_id: str
    stage: Stage
    status: Status
    roles_confirmed: bool
    youtube_url: str
    start_seconds: float
    turns: list[TranscriptTurn]


class Evidence(BaseModel):
    """Built from stored turns, never from model text."""

    turn_id: str
    speaker: str
    start: float
    end: float
    quote: str
    youtube_link: str


class FindingOut(BaseModel):
    feeling: str
    explanation: str
    evidence: list[Evidence]


class TopicOut(BaseModel):
    topic: str
    feelings_over_time: list[str]
    findings: list[FindingOut]


class QuestionOut(BaseModel):
    question: str
    reason: str
    evidence: list[Evidence]


class RejectedOut(BaseModel):
    kind: Literal["finding", "question"]
    reasons: list[str]
    item: Any


class AnalysisResultResponse(BaseModel):
    job_id: str
    analyzer: str | None
    model: str | None
    prompt_version: str | None
    insufficient_evidence: bool
    analysis: AnalysisStats
    topics: list[TopicOut]
    follow_up_questions: list[QuestionOut]
    rejected: list[RejectedOut]


class TopicFindingOut(FindingOut):
    session_title: str
    job_id: str
    topic: str


class TopicQuestionOut(QuestionOut):
    session_title: str
    job_id: str


class TopicSearchResponse(BaseModel):
    topic: str
    results: list[TopicFindingOut]
    follow_up_questions: list[TopicQuestionOut]


class ClipLinkResponse(BaseModel):
    """Never log ``url``: it grants access to the clip until it expires."""

    job_id: str
    url: str
    expires_in_seconds: int
    expires_at: str
    turn_id: str | None = None
    start: float | None = None
    end: float | None = None


class TimelinePoint(BaseModel):
    """One kept finding, placed at its earliest cited turn (quote and link from that turn)."""

    time: float  # seconds from the excerpt start
    topic: str
    feeling: str
    turn_ids: list[str]
    quote: str
    youtube_link: str


class TimelineShift(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    from_feeling: str = Field(alias="from")
    to_feeling: str = Field(alias="to")
    at_time: float
    turn_id: str
    youtube_link: str


class TimelineSummary(BaseModel):
    start_feeling: str | None
    end_feeling: str | None
    shift_count: int
    sentence: str


class EmotionTimelineResponse(BaseModel):
    job_id: str
    points: list[TimelinePoint]
    shifts: list[TimelineShift]
    summary: TimelineSummary


class JobEvent(BaseModel):
    """Progress message published by workers on the job.events queue."""

    model_config = ConfigDict(extra="ignore")

    job_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    stage: Stage
    status: Status
    reason: str | None = Field(default=None, max_length=1000)
    # Only on transcription/finished events:
    transcript_key: str | None = Field(default=None, max_length=512)
    cache_hit: bool | None = None
    transcriber: str | None = Field(default=None, max_length=50)
    # Only on analysis events:
    result_key: str | None = Field(default=None, max_length=512)
    analyzer: str | None = Field(default=None, max_length=50)
    llm_calls: int | None = Field(default=None, ge=0, le=100)
