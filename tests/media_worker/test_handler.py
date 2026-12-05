import json
from pathlib import Path

import pytest

from media_worker.ffmpeg import CommandError
from media_worker.handler import MediaJobHandler, audio_key, clip_key
from shared.storage import StorageError
from tests.media_worker.conftest import events, media_message, queued


class FakeRunner:
    """Stands in for ffprobe/ffmpeg: returns probe JSON and writes the output files."""

    def __init__(self, duration=3600.0, streams=("video", "audio"), fail_ffmpeg=None, fail_probe=False):
        self.duration = duration
        self.streams = streams
        self.fail_ffmpeg = fail_ffmpeg
        self.fail_probe = fail_probe
        self.calls = []
        self.workdirs = set()

    def __call__(self, args, timeout):
        self.calls.append(args)
        if args[0] == "ffprobe":
            self.workdirs.add(Path(args[-1]).parent)
            if self.fail_probe:
                raise CommandError("source.mp4: Invalid data found when processing input")
            return json.dumps(
                {"streams": [{"codec_type": t} for t in self.streams],
                 "format": {"duration": str(self.duration)}}
            )
        if self.fail_ffmpeg:
            raise CommandError(self.fail_ffmpeg)
        for path in (Path(a) for a in args if a.endswith((".mp4", ".wav"))):
            if path.name in {"clip.mp4", "audio.wav"}:
                path.write_bytes(f"fake {path.name}".encode())
        return ""

    @property
    def ffmpeg_calls(self):
        return [c for c in self.calls if c[0] == "ffmpeg"]


@pytest.fixture
def upload_source(storage, tmp_path):
    def upload(job_id, name="session.mp4"):
        src = tmp_path / "upload.bin"
        src.write_bytes(b"original video")
        storage.upload_file(src, f"originals/{job_id}/{name}")
    return upload


def make_handler(storage, publisher, work_root, runner):
    return MediaJobHandler(storage, publisher, run=runner, work_root=work_root)


def test_full_video_success(storage, publisher, work_root, job_id, upload_source, caplog):
    caplog.set_level("INFO")
    upload_source(job_id)
    runner = FakeRunner(duration=3000)
    make_handler(storage, publisher, work_root, runner)(media_message(job_id))

    assert [s for s, _ in events(publisher)] == ["running", "finished"]
    assert storage.read_bytes(clip_key(job_id)) == b"fake clip.mp4"
    assert storage.read_bytes(audio_key(job_id)) == b"fake audio.wav"
    assert queued(publisher, "transcription.jobs") == [{"job_id": job_id, "audio_key": audio_key(job_id)}]
    # Order: finished event before the transcription message.
    assert [q for q, _ in publisher.messages][-2:] == ["job.events", "transcription.jobs"]
    ffmpeg_args = runner.ffmpeg_calls[0]
    assert ffmpeg_args[ffmpeg_args.index("-ss") + 1] == "325.000"
    assert list(work_root.iterdir()) == []  # temp files cleaned up
    assert "queued for transcription" in caplog.text


def test_clip_success_without_cut(storage, publisher, work_root, job_id, upload_source):
    upload_source(job_id)
    runner = FakeRunner(duration=229)
    make_handler(storage, publisher, work_root, runner)(
        media_message(job_id, media_kind="clip", start_seconds=325, duration_seconds=228)
    )
    assert "-ss" not in runner.ffmpeg_calls[0]
    status, reason = events(publisher)[-1]
    assert status == "finished" and "Note" not in reason


def test_clip_with_unexpected_length_warns_but_finishes(storage, publisher, work_root, job_id, upload_source, caplog):
    upload_source(job_id)
    make_handler(storage, publisher, work_root, FakeRunner(duration=40))(
        media_message(job_id, media_kind="clip", duration_seconds=228)
    )
    status, reason = events(publisher)[-1]
    assert status == "finished"
    assert "clip is 40 s long but duration_seconds is 228 s" in reason
    assert any(r.levelname == "WARNING" and "clip is 40 s" in r.message for r in caplog.records)
    assert len(queued(publisher, "transcription.jobs")) == 1


def test_existing_outputs_skip_ffmpeg(storage, publisher, work_root, job_id, tmp_path):
    for key in (clip_key(job_id), audio_key(job_id)):
        f = tmp_path / "x"
        f.write_bytes(b"done")
        storage.upload_file(f, key)
    runner = FakeRunner()
    make_handler(storage, publisher, work_root, runner)(media_message(job_id))

    assert runner.calls == []
    assert events(publisher) == [("finished", "Media already processed; queued for transcription.")]
    assert queued(publisher, "transcription.jobs") == [{"job_id": job_id, "audio_key": audio_key(job_id)}]


def test_only_one_existing_output_reprocesses(storage, publisher, work_root, job_id, upload_source, tmp_path):
    upload_source(job_id)
    f = tmp_path / "x"
    f.write_bytes(b"partial")
    storage.upload_file(f, clip_key(job_id))
    runner = FakeRunner()
    make_handler(storage, publisher, work_root, runner)(media_message(job_id))
    assert len(runner.ffmpeg_calls) == 1
    assert storage.read_bytes(clip_key(job_id)) == b"fake clip.mp4"


@pytest.mark.parametrize(
    ("runner", "overrides", "upload", "expected_reason"),
    [
        (FakeRunner(), {}, False, "Uploaded file not found in storage"),
        (FakeRunner(fail_probe=True), {}, True, "The file is not a readable video or audio file"),
        (FakeRunner(streams=("video",)), {}, True, "The file has no audio track"),
        (FakeRunner(duration=300), {}, True, "Excerpt starts at 325 s but the video is only 300 s long"),
        (FakeRunner(duration=400), {}, True, "Excerpt 325-553 s is past the end of the video (400 s)"),
        (FakeRunner(fail_ffmpeg="Conversion failed!"), {}, True, "FFmpeg failed: Conversion failed!"),
        (FakeRunner(), {"media_kind": "trailer"}, True, "Invalid media job message"),
        (FakeRunner(), {"source_key": None}, True, "Invalid media job message"),
        (FakeRunner(), {"duration_seconds": 0}, True, "Invalid excerpt: start must be >= 0 and duration > 0"),
    ],
)
def test_failures_publish_reason_and_do_not_queue_transcription(
    storage, publisher, work_root, job_id, upload_source, runner, overrides, upload, expected_reason
):
    if upload:
        upload_source(job_id)
    make_handler(storage, publisher, work_root, runner)(media_message(job_id, **overrides))

    status, reason = events(publisher)[-1]
    assert (status, reason) == ("failed", expected_reason)
    assert queued(publisher, "transcription.jobs") == []
    assert list(work_root.iterdir()) == []


def test_ffmpeg_error_reason_hides_temp_paths(storage, publisher, work_root, job_id, upload_source):
    upload_source(job_id)
    runner = FakeRunner()
    runner.fail_ffmpeg = "placeholder"

    def failing(args, timeout):
        if args[0] == "ffmpeg":
            src = args[args.index("-i") + 1]
            raise CommandError(f"{src}: Invalid argument")
        return runner(args, timeout)

    make_handler(storage, publisher, work_root, failing)(media_message(job_id))
    _, reason = events(publisher)[-1]
    assert reason == "FFmpeg failed: source.mp4: Invalid argument"
    assert str(work_root) not in reason


def test_storage_error_is_reported_generically(storage, publisher, work_root, job_id, upload_source, monkeypatch):
    upload_source(job_id)

    def broken_upload(*args, **kwargs):
        raise StorageError("S3 upload failed (InternalError)")

    monkeypatch.setattr(storage, "upload_file", broken_upload)
    make_handler(storage, publisher, work_root, FakeRunner())(media_message(job_id))
    assert events(publisher)[-1] == ("failed", "Storage error while processing media; please retry")


def test_unexpected_error_is_reported_with_type_only(storage, publisher, work_root, job_id, upload_source):
    upload_source(job_id)

    def crashing(args, timeout):
        raise RuntimeError("secret detail from somewhere")

    make_handler(storage, publisher, work_root, crashing)(media_message(job_id))
    assert events(publisher)[-1] == ("failed", "Internal error while processing media (RuntimeError)")


@pytest.mark.parametrize("body", [b"not json", b"[]", json.dumps({"media_kind": "clip"}).encode()])
def test_message_without_job_id_is_dropped(storage, publisher, work_root, body, caplog):
    make_handler(storage, publisher, work_root, FakeRunner())(body)
    assert publisher.messages == []
    assert "without a job_id" in caplog.text
