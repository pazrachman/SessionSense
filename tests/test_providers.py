import pytest

from shared.analysis import Analyzer, AnalyzerStub, LLMAnalyzer, create_analyzer
from shared.config import Settings
from shared.transcription import (
    DeepgramTranscriber,
    Transcriber,
    TranscriberStub,
    Transcript,
    create_transcriber,
)


def test_default_transcriber_is_stub_and_returns_fixed_diarized_data(tmp_path):
    transcriber = create_transcriber(Settings())
    assert isinstance(transcriber, TranscriberStub) and isinstance(transcriber, Transcriber)
    first = transcriber.transcribe(tmp_path / "a.wav")
    assert first == transcriber.transcribe(tmp_path / "b.wav")
    assert first.speakers == ["Speaker 0", "Speaker 1"]
    assert transcriber.cache_identity == "stub:v1"


def test_deepgram_transcriber_requires_key():
    with pytest.raises(ValueError):
        create_transcriber(Settings(transcriber="deepgram"))
    assert isinstance(
        create_transcriber(Settings(transcriber="deepgram", deepgram_api_key="dg-key-123")),
        DeepgramTranscriber,
    )


def test_transcript_round_trips_through_dict():
    transcript = TranscriberStub().transcribe(None)
    assert Transcript.from_dict(transcript.to_dict()) == transcript


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"turns": []},
        {"turns": [{"speaker": "", "start": 0, "end": 1, "text": "x"}]},
        {"turns": [{"speaker": "A", "start": 2, "end": 1, "text": "x"}]},
        {"turns": [{"speaker": "A", "start": 0, "end": "nan", "text": "x"}]},
        {"turns": [{"speaker": "A", "start": 0, "end": 1}]},
    ],
)
def test_transcript_from_dict_rejects_malformed(data):
    with pytest.raises(ValueError):
        Transcript.from_dict(data)


def test_default_analyzer_is_stub_and_returns_fixed_data():
    analyzer = create_analyzer(Settings())
    assert isinstance(analyzer, AnalyzerStub) and isinstance(analyzer, Analyzer)
    result = analyzer.analyze("any text")
    assert result.summary and result.themes


def test_llm_analyzer_requires_key():
    with pytest.raises(ValueError):
        create_analyzer(Settings(analyzer="llm"))
    analyzer = create_analyzer(Settings(analyzer="llm", llm_api_key="llm-key-123"))
    assert isinstance(analyzer, LLMAnalyzer)
    with pytest.raises(NotImplementedError):
        analyzer.analyze("text")


def test_missing_key_error_does_not_contain_other_secrets():
    settings = Settings(transcriber="deepgram", llm_api_key="llm-key-123")
    with pytest.raises(ValueError) as excinfo:
        create_transcriber(settings)
    assert "llm-key-123" not in str(excinfo.value)
