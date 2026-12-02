import pytest

from shared.analysis import Analyzer, AnalyzerStub, LLMAnalyzer, create_analyzer
from shared.config import Settings
from shared.transcription import DeepgramTranscriber, Transcriber, TranscriberStub, create_transcriber


def test_default_transcriber_is_stub_and_returns_fixed_data():
    transcriber = create_transcriber(Settings())
    assert isinstance(transcriber, TranscriberStub)
    assert isinstance(transcriber, Transcriber)
    first = transcriber.transcribe("s3://bucket/a.wav")
    assert first == transcriber.transcribe("s3://bucket/b.wav")
    assert first.segments and first.text


def test_deepgram_transcriber_requires_key():
    with pytest.raises(ValueError):
        create_transcriber(Settings(transcriber="deepgram"))
    transcriber = create_transcriber(Settings(transcriber="deepgram", deepgram_api_key="dg-key-123"))
    assert isinstance(transcriber, DeepgramTranscriber)
    with pytest.raises(NotImplementedError):
        transcriber.transcribe("s3://bucket/a.wav")


def test_default_analyzer_is_stub_and_returns_fixed_data():
    analyzer = create_analyzer(Settings())
    assert isinstance(analyzer, AnalyzerStub)
    assert isinstance(analyzer, Analyzer)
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
