"""Runs real ffmpeg/ffprobe; skipped when they are not installed."""

import json
import shutil
import subprocess

import pytest

from media_worker.handler import MediaJobHandler, audio_key, clip_key
from tests.media_worker.conftest import events, media_message

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_entries", "format=duration:stream=codec_type,sample_rate,channels", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


@pytest.fixture
def five_second_video(tmp_path):
    path = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=5",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


def test_cuts_real_video(storage, publisher, work_root, job_id, five_second_video, tmp_path):
    storage.upload_file(five_second_video, f"originals/{job_id}/source.mp4")
    handler = MediaJobHandler(storage, publisher, work_root=work_root)
    handler(media_message(job_id, start_seconds=1, duration_seconds=2,
                          source_key=f"originals/{job_id}/source.mp4"))

    assert events(publisher)[-1][0] == "finished", events(publisher)

    clip, audio = tmp_path / "clip.mp4", tmp_path / "audio.wav"
    storage.download_file(clip_key(job_id), clip)
    storage.download_file(audio_key(job_id), audio)

    clip_info = _probe(clip)
    assert float(clip_info["format"]["duration"]) == pytest.approx(2.0, abs=0.15)
    assert {s["codec_type"] for s in clip_info["streams"]} == {"video", "audio"}

    audio_info = _probe(audio)
    (stream,) = audio_info["streams"]
    assert stream["codec_type"] == "audio"
    assert (int(stream["sample_rate"]), stream["channels"]) == (16000, 1)
    assert float(audio_info["format"]["duration"]) == pytest.approx(2.0, abs=0.1)
    assert list(work_root.iterdir()) == []
