import json
from pathlib import Path

import pytest

from media_worker.ffmpeg import build_ffmpeg_args, build_probe_args, last_error_line, parse_probe

SRC, CLIP, AUDIO = Path("/w/source.mp4"), Path("/w/clip.mp4"), Path("/w/audio.wav")


def _option(args, name):
    return args[args.index(name) + 1]


def test_full_video_is_cut_before_input():
    args = build_ffmpeg_args(SRC, CLIP, AUDIO, "full_video", 325, 228)
    assert args[0] == "ffmpeg"
    # Input-side seeking (before -i) so the cut applies to both outputs.
    assert args.index("-ss") < args.index("-i") and args.index("-t") < args.index("-i")
    assert _option(args, "-ss") == "325.000"
    assert _option(args, "-t") == "228.000"
    assert _option(args, "-i") == str(SRC)


def test_clip_is_used_as_supplied():
    args = build_ffmpeg_args(SRC, CLIP, AUDIO, "clip", 325, 228)
    assert "-ss" not in args and "-t" not in args
    assert _option(args, "-i") == str(SRC)


@pytest.mark.parametrize("media_kind", ["full_video", "clip"])
def test_outputs_are_h264_mp4_and_mono_16k_wav(media_kind):
    args = build_ffmpeg_args(SRC, CLIP, AUDIO, media_kind, 1.5, 2.25)
    clip_at, audio_at = args.index(str(CLIP)), args.index(str(AUDIO))
    assert clip_at < audio_at == len(args) - 1
    clip_opts, audio_opts = args[:clip_at], args[clip_at + 1:audio_at]
    assert _option(clip_opts, "-c:v") == "libx264" and "+faststart" in clip_opts
    assert "0:v:0?" in clip_opts  # audio-only sources still work
    assert audio_opts[audio_opts.index("-ac") + 1] == "1"
    assert audio_opts[audio_opts.index("-ar") + 1] == "16000"
    assert "-vn" in audio_opts and "pcm_s16le" in audio_opts
    assert "-nostdin" in args and "-y" in args


def test_fractional_times_are_formatted():
    args = build_ffmpeg_args(SRC, CLIP, AUDIO, "full_video", 1.5, 2.25)
    assert (_option(args, "-ss"), _option(args, "-t")) == ("1.500", "2.250")


def test_unknown_media_kind_is_rejected():
    with pytest.raises(ValueError):
        build_ffmpeg_args(SRC, CLIP, AUDIO, "trailer", 0, 1)


def test_probe_args_request_json():
    args = build_probe_args(SRC)
    assert args[0] == "ffprobe" and args[-1] == str(SRC) and "json" in args


@pytest.mark.parametrize(
    ("streams", "audio", "video"),
    [(["video", "audio"], True, True), (["audio"], True, False), (["video"], False, True)],
)
def test_parse_probe(streams, audio, video):
    output = json.dumps({"streams": [{"codec_type": t} for t in streams], "format": {"duration": "12.5"}})
    result = parse_probe(output)
    assert (result.duration_seconds, result.has_audio, result.has_video) == (12.5, audio, video)


@pytest.mark.parametrize("fmt", [{}, {"duration": "N/A"}, {"duration": "0"}])
def test_parse_probe_rejects_missing_duration(fmt):
    with pytest.raises(ValueError):
        parse_probe(json.dumps({"streams": [], "format": fmt}))


def test_last_error_line_is_short():
    assert last_error_line("noise\n\nreal problem  \n") == "real problem"
    assert len(last_error_line("x" * 1000)) == 200
    assert last_error_line("") == "no error output"
