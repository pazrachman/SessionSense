import json
from pathlib import Path

import httpx
import pytest

from shared.transcription import (
    DEEPGRAM_URL,
    DeepgramTranscriber,
    TranscriptionError,
    parse_deepgram_response,
)

FIXTURE = Path(__file__).parent / "fixtures" / "deepgram_response.json"
API_KEY = "dg-test-key-0123456789"


@pytest.fixture
def response_json():
    return json.loads(FIXTURE.read_text())


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(b"RIFF fake wav bytes")
    return path


def transcriber_with(handler):
    return DeepgramTranscriber(API_KEY, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_parser_builds_sorted_turns_with_speaker_labels(response_json):
    transcript = parse_deepgram_response(response_json)
    assert transcript.language == "en"
    assert [t.speaker for t in transcript.turns] == [
        "Speaker 0", "Speaker 1", "Speaker 1", "Speaker 0", "Speaker 0"
    ]
    first = transcript.turns[0]
    assert (first.start, first.end) == (0.0, 5.36)
    assert first.text.startswith("Welcome back, Robin.")
    assert transcript.speakers == ["Speaker 0", "Speaker 1"]


def test_parser_drops_blank_and_fixes_zero_length_utterances(response_json):
    turns = parse_deepgram_response(response_json).turns
    assert all(t.text.strip() for t in turns)
    zero = next(t for t in turns if t.text == "Mm.")
    assert zero.end > zero.start


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ({}, "Deepgram response has no utterances"),
        ({"results": {"utterances": []}}, "No speech detected in the audio"),
        ({"results": {"utterances": [{"start": 0, "end": 1, "transcript": "  "}]}}, "No speech detected in the audio"),
        ({"results": {"utterances": [{"start": 0, "end": 1, "transcript": "hi"}]}}, "Deepgram response is malformed"),
        ([], "Deepgram response has no utterances"),
    ],
)
def test_parser_errors(data, reason):
    with pytest.raises(TranscriptionError) as excinfo:
        parse_deepgram_response(data)
    assert excinfo.value.reason == reason


def test_request_uses_nova3_options_and_token_header(response_json, audio):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url).split("?")[0]
        seen["params"] = dict(request.url.params)
        seen["auth"] = request.headers["Authorization"]
        seen["type"] = request.headers["Content-Type"]
        seen["body"] = request.read()
        return httpx.Response(200, json=response_json)

    transcript = transcriber_with(handler).transcribe(audio)
    assert seen["url"] == DEEPGRAM_URL
    assert seen["params"] == {"model": "nova-3", "diarize": "true", "utterances": "true", "smart_format": "true"}
    assert seen["auth"] == f"Token {API_KEY}"
    assert seen["type"] == "audio/wav"
    assert seen["body"] == b"RIFF fake wav bytes"
    assert len(transcript.turns) == 5


def test_cache_identity_names_model_and_options():
    assert DeepgramTranscriber(API_KEY).cache_identity == "deepgram:nova-3:diarize,smart_format,utterances"


@pytest.mark.parametrize(
    ("status_code", "reason"),
    [
        (401, "Deepgram rejected the API key"),
        (403, "Deepgram rejected the API key"),
        (402, "Deepgram account has no credit"),
        (429, "Deepgram rate limit reached; please retry later"),
        (503, "Deepgram unavailable (HTTP 503)"),
        (400, "Deepgram could not process the audio (HTTP 400)"),
    ],
)
def test_http_errors_become_short_reasons_without_key(audio, caplog, status_code, reason):
    def handler(request):
        return httpx.Response(status_code, json={"err_msg": f"bad key {API_KEY}"})

    with pytest.raises(TranscriptionError) as excinfo:
        transcriber_with(handler).transcribe(audio)
    assert excinfo.value.reason == reason
    assert API_KEY not in str(excinfo.value) and API_KEY not in caplog.text


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (httpx.ReadTimeout("slow"), "Deepgram request timed out"),
        (httpx.ConnectError("dns"), "Could not reach Deepgram (ConnectError)"),
    ],
)
def test_network_errors(audio, exc, reason):
    def handler(request):
        raise exc

    with pytest.raises(TranscriptionError) as excinfo:
        transcriber_with(handler).transcribe(audio)
    assert excinfo.value.reason == reason


def test_invalid_json_body(audio):
    with pytest.raises(TranscriptionError, match="invalid response"):
        transcriber_with(lambda r: httpx.Response(200, content=b"<html>")).transcribe(audio)


def test_transcript_text_is_never_logged(response_json, audio, caplog):
    caplog.set_level("DEBUG")
    transcriber_with(lambda r: httpx.Response(200, json=response_json)).transcribe(audio)
    assert "Robin" not in caplog.text and "garden club" not in caplog.text
    assert API_KEY not in caplog.text
