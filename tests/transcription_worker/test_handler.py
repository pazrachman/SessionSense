import json
import uuid
from pathlib import Path

import pytest

from shared.storage import StorageError, StorageStub
from shared.transcription import Transcript, TranscriberStub, TranscriptionError, Turn
from tests.stubs import PublisherStub
from transcription_worker.cache import CACHE_PREFIX, cache_key
from transcription_worker.handler import TranscriptionJobHandler, transcript_key


class CountingTranscriber(TranscriberStub):
    """The stub's fixed transcript, counting calls; optionally failing or changing identity."""

    def __init__(self, identity="stub:v1", error=None):
        self.identity = identity
        self.error = error
        self.calls = 0

    @property
    def cache_identity(self):
        return self.identity

    def transcribe(self, audio_path):
        self.calls += 1
        assert Path(audio_path).read_bytes()  # the audio was downloaded
        if self.error:
            raise self.error
        return super().transcribe(audio_path)


@pytest.fixture
def storage(tmp_path):
    stub = StorageStub(tmp_path / "s3")
    stub.ensure_bucket()
    return stub


@pytest.fixture
def publisher():
    return PublisherStub()


@pytest.fixture
def work_root(tmp_path):
    path = tmp_path / "work"
    path.mkdir()
    return path


def new_job(storage, audio=b"RIFF same audio bytes"):
    job_id = str(uuid.uuid4())
    key = f"clips/{job_id}/audio.wav"
    storage.upload_bytes(audio, key)
    return job_id, json.dumps({"job_id": job_id, "audio_key": key}).encode()


def events(publisher, job_id):
    return [m for q, m in publisher.messages if q == "job.events" and m["job_id"] == job_id]


def test_success_publishes_running_then_finished_with_transcript_key(storage, publisher, work_root, caplog):
    caplog.set_level("INFO")
    transcriber = CountingTranscriber()
    handler = TranscriptionJobHandler(storage, publisher, transcriber, work_root=work_root)
    job_id, body = new_job(storage)
    handler(body)

    running, finished = events(publisher, job_id)
    assert (running["stage"], running["status"]) == ("transcription", "running")
    assert finished["status"] == "finished"
    assert finished["transcript_key"] == transcript_key(job_id)
    assert finished["cache_hit"] is False and finished["transcriber"] == "stub"

    document = storage.get_json(transcript_key(job_id))
    assert document["source"] == "provider"
    assert [t["turn_id"] for t in document["turns"]] == ["t1", "t2", "t3", "t4"]
    assert Transcript.from_dict(document) == TranscriberStub().transcribe(None)
    assert list(work_root.iterdir()) == []
    assert "provider_calls=1 cache_hits=0" in caplog.text
    # Transcript text never reaches the logs.
    assert "planner" not in caplog.text


def test_same_audio_twice_calls_provider_once(storage, publisher, work_root, caplog):
    caplog.set_level("INFO")
    transcriber = CountingTranscriber()
    handler = TranscriptionJobHandler(storage, publisher, transcriber, work_root=work_root)
    first_job, first = new_job(storage)
    second_job, second = new_job(storage)  # different job, identical audio bytes

    handler(first)
    handler(second)

    assert transcriber.calls == 1
    assert (handler.provider_calls, handler.cache_hits) == (1, 1)
    assert events(publisher, first_job)[-1]["cache_hit"] is False
    assert events(publisher, second_job)[-1]["cache_hit"] is True
    assert storage.get_json(transcript_key(second_job))["source"] == "cache"
    assert "provider_calls=1 cache_hits=1" in caplog.text


@pytest.mark.parametrize(
    ("second_audio", "second_identity"),
    [(b"RIFF different audio", "stub:v1"), (b"RIFF same audio bytes", "stub:v2")],
)
def test_different_audio_or_identity_misses_cache(storage, publisher, work_root, second_audio, second_identity):
    first = CountingTranscriber()
    TranscriptionJobHandler(storage, publisher, first, work_root=work_root)(new_job(storage)[1])
    second = CountingTranscriber(identity=second_identity)
    TranscriptionJobHandler(storage, publisher, second, work_root=work_root)(new_job(storage, second_audio)[1])
    assert (first.calls, second.calls) == (1, 1)


def test_corrupt_cache_entry_is_a_miss_and_gets_overwritten(storage, publisher, work_root):
    import hashlib

    audio = b"RIFF same audio bytes"
    key = cache_key(hashlib.sha256(audio).hexdigest(), "stub:v1")
    assert key.startswith(CACHE_PREFIX)
    storage.upload_bytes(b"{not json", key)

    transcriber = CountingTranscriber()
    TranscriptionJobHandler(storage, publisher, transcriber, work_root=work_root)(new_job(storage, audio)[1])
    assert transcriber.calls == 1
    assert storage.get_json(key)["cache_identity"] == "stub:v1"


@pytest.mark.parametrize(
    ("transcriber", "upload_audio", "reason"),
    [
        (CountingTranscriber(), False, "Audio file not found in storage"),
        (CountingTranscriber(error=TranscriptionError("Deepgram rejected the API key")), True,
         "Deepgram rejected the API key"),
        (CountingTranscriber(error=TranscriptionError("No speech detected in the audio")), True,
         "No speech detected in the audio"),
        (CountingTranscriber(error=StorageError("S3 upload failed (X)")), True,
         "Storage error while transcribing; please retry"),
        (CountingTranscriber(error=RuntimeError("detail with transcript text")), True,
         "Internal error while transcribing (RuntimeError)"),
    ],
)
def test_failures_publish_short_reason(storage, publisher, work_root, transcriber, upload_audio, reason):
    handler = TranscriptionJobHandler(storage, publisher, transcriber, work_root=work_root)
    if upload_audio:
        job_id, body = new_job(storage)
    else:
        job_id = str(uuid.uuid4())
        body = json.dumps({"job_id": job_id, "audio_key": f"clips/{job_id}/audio.wav"}).encode()
    handler(body)

    last = events(publisher, job_id)[-1]
    assert (last["stage"], last["status"], last["reason"]) == ("transcription", "failed", reason)
    assert "transcript_key" not in last
    assert list(work_root.iterdir()) == []


def test_failed_provider_call_is_not_cached(storage, publisher, work_root):
    failing = CountingTranscriber(error=TranscriptionError("Deepgram unavailable (HTTP 503)"))
    TranscriptionJobHandler(storage, publisher, failing, work_root=work_root)(new_job(storage)[1])
    working = CountingTranscriber()
    TranscriptionJobHandler(storage, publisher, working, work_root=work_root)(new_job(storage)[1])
    assert working.calls == 1


@pytest.mark.parametrize(
    "payload",
    [{"job_id": "not-a-uuid", "audio_key": "a"}, {"job_id": str(uuid.uuid4())}, {"job_id": str(uuid.uuid4()), "audio_key": ""}],
)
def test_invalid_message_with_job_id_fails(storage, publisher, work_root, payload):
    TranscriptionJobHandler(storage, publisher, CountingTranscriber(), work_root=work_root)(json.dumps(payload).encode())
    assert publisher.messages[-1][1]["reason"] == "Invalid transcription job message"


@pytest.mark.parametrize("body", [b"nope", b"{}", b"[1]"])
def test_message_without_job_id_is_dropped(storage, publisher, work_root, body, caplog):
    TranscriptionJobHandler(storage, publisher, CountingTranscriber(), work_root=work_root)(body)
    assert publisher.messages == []
    assert "without a job_id" in caplog.text
