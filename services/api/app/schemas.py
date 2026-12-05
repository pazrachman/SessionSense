"""Request/response models and per-item validation for session submissions."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

Stage = Literal["media", "transcription", "roles", "analysis"]
Status = Literal["waiting", "running", "finished", "failed"]
MediaKind = Literal["full_video", "clip"]

MAX_ITEMS_PER_BATCH = 50
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}
YOUTUBE_PATH_PREFIXES = ("/shorts/", "/live/", "/embed/")


def validate_youtube_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("must be an http(s) YouTube URL")
    if host == "youtu.be" and parsed.path.strip("/"):
        return url
    if host in YOUTUBE_HOSTS:
        if parsed.path == "/watch" and parse_qs(parsed.query).get("v", [""])[0]:
            return url
        if any(parsed.path.startswith(p) and len(parsed.path) > len(p) for p in YOUTUBE_PATH_PREFIXES):
            return url
    raise ValueError("must be a YouTube video URL (youtube.com/watch?v=... or youtu.be/...)")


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


class JobStatus(BaseModel):
    job_id: str
    stage: Stage
    status: Status
    status_reason: str | None
    updated_at: str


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


class JobEvent(BaseModel):
    """Progress message published by workers on the job.events queue."""

    model_config = ConfigDict(extra="ignore")

    job_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    stage: Stage
    status: Status
    reason: str | None = Field(default=None, max_length=1000)
