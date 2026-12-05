import json

import httpx
import pytest

from shared.analysis import (
    OPENROUTER_URL,
    AnalysisError,
    AnalyzerStub,
    ExchangeTurn,
    OpenRouterAnalyzer,
    build_exchanges,
    create_analyzer,
)
from shared.analysis_prompt import PROMPT_VERSION, RESPONSE_SCHEMA, SYSTEM_PROMPT
from shared.citations import check_items
from shared.config import Settings

API_KEY = "sk-or-test-key-0123456789"


def turns(n):
    return [ExchangeTurn(f"t{i}", "therapist" if i % 2 else "client", f"Fictional line {i}")
            for i in range(1, n + 1)]


@pytest.mark.parametrize(
    ("n", "windows"),
    [
        (0, []),
        (3, [[1, 2, 3]]),
        (4, [[1, 2, 3, 4]]),
        (5, [[1, 2, 3, 4], [4, 5]]),
        (7, [[1, 2, 3, 4], [4, 5, 6, 7]]),
        (10, [[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]]),
    ],
)
def test_exchanges_overlap_by_one_turn(n, windows):
    result = build_exchanges(turns(n))
    assert [[int(t.turn_id[1:]) for t in w] for w in result] == windows


@pytest.mark.parametrize("n", range(2, 30))
def test_every_adjacent_pair_shares_a_window(n):
    windows = [[t.turn_id for t in w] for w in build_exchanges(turns(n))]
    for i in range(1, n):
        assert any(f"t{i}" in w and f"t{i + 1}" in w for w in windows)


def test_prompt_states_the_rules():
    assert "No, mostly frustrated" in SYSTEM_PROMPT
    assert "client's own words" in SYSTEM_PROMPT
    assert "at most 3" in SYSTEM_PROMPT and '"unclear"' in SYSTEM_PROMPT
    assert "Clinical decisions" in SYSTEM_PROMPT


def test_stub_output_has_one_deliberate_bad_citation():
    session = turns(6)
    output = AnalyzerStub().analyze(build_exchanges(session))
    assert output.calls == 1
    checked = check_items(output.to_dict(), {t.turn_id: t.role for t in session})
    assert len(checked.rejected) == 1
    assert checked.rejected[0]["reasons"] == ["cites therapist turns as client evidence: t1"]
    assert checked.findings and checked.follow_up_questions


def test_default_analyzer_settings():
    settings = Settings()
    assert isinstance(create_analyzer(settings), AnalyzerStub)
    assert settings.llm_model == "google/gemini-2.5-flash-lite"
    with pytest.raises(ValueError):
        create_analyzer(Settings(analyzer="llm"))


# ---- OpenRouter ----------------------------------------------------------

def completion(content, finish_reason="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}]}


GOOD = json.dumps({"findings": [{"topic": "work", "feeling": "frustration", "client_turn_ids": ["t2"],
                                 "explanation": "x"}],
                   "follow_up_questions": [], "insufficient_evidence": False})


def analyzer_with(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterAnalyzer(API_KEY, "google/gemini-2.5-flash-lite", 2000, client=client, **kwargs)


def test_request_body_and_headers():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=completion(GOOD))

    output = analyzer_with(handler).analyze(build_exchanges(turns(6)))
    (request,) = seen
    body = json.loads(request.content)
    assert str(request.url) == OPENROUTER_URL
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert body["model"] == "google/gemini-2.5-flash-lite"
    assert body["max_tokens"] == 2000 and body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = body["messages"][1]["content"]
    assert '"turn_id": "t1"' in user and '"role": "therapist"' in user
    assert output.calls == 1 and output.findings[0]["topic"] == "work"


def test_cache_identity_includes_model_prompt_and_settings():
    identity = analyzer_with(lambda r: None).cache_identity
    assert "google/gemini-2.5-flash-lite" in identity and f"prompt-{PROMPT_VERSION}" in identity
    assert "max_tokens-2000" in identity and "window-4-3" in identity


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(401, json={"error": {"message": f"bad key {API_KEY}"}}), "LLM provider rejected the API key"),
        (httpx.Response(402, json={}), "LLM account has no credit"),
        (httpx.Response(429, json={}), "LLM rate limit reached; please retry later"),
        (httpx.Response(503, json={}), "LLM provider unavailable (HTTP 503)"),
        (httpx.Response(400, json={}), "LLM request was rejected (HTTP 400)"),
        (httpx.Response(200, json={"error": {"code": 502, "message": "upstream"}}), "LLM provider error (502)"),
        (httpx.Response(200, content=b"<html>"), "LLM provider returned an invalid response"),
    ],
)
def test_provider_errors_become_short_reasons_without_key(caplog, response, reason):
    with pytest.raises(AnalysisError) as excinfo:
        analyzer_with(lambda r: response).analyze(build_exchanges(turns(4)))
    assert excinfo.value.reason == reason
    assert excinfo.value.calls == 1
    assert API_KEY not in str(excinfo.value) and API_KEY not in caplog.text


@pytest.mark.parametrize(
    ("exc", "reason"),
    [(httpx.ReadTimeout("slow"), "LLM request timed out"),
     (httpx.ConnectError("dns"), "Could not reach the LLM provider (ConnectError)")],
)
def test_network_errors(exc, reason):
    def handler(request):
        raise exc

    with pytest.raises(AnalysisError, match=reason.replace("(", r"\(").replace(")", r"\)")):
        analyzer_with(handler).analyze(build_exchanges(turns(4)))


@pytest.mark.parametrize(
    "bad",
    [completion("not json"), completion(GOOD[:30], finish_reason="length"), completion("[1, 2]"),
     {"choices": []}],
)
def test_unusable_output_is_retried_once(bad):
    responses = [httpx.Response(200, json=bad), httpx.Response(200, json=completion(GOOD))]
    output = analyzer_with(lambda r: responses.pop(0)).analyze(build_exchanges(turns(4)))
    assert output.calls == 2 and output.findings


def test_unusable_output_twice_fails_with_reason():
    analyzer = analyzer_with(lambda r: httpx.Response(200, json=completion("nope")), max_calls=2)
    with pytest.raises(AnalysisError) as excinfo:
        analyzer.analyze(build_exchanges(turns(4)))
    assert excinfo.value.reason == "Model returned invalid JSON after 2 attempts"
    assert excinfo.value.calls == 2


def test_fenced_json_is_accepted():
    output = analyzer_with(lambda r: httpx.Response(200, json=completion(f"```json\n{GOOD}\n```"))).analyze(
        build_exchanges(turns(4)))
    assert output.findings


def test_long_transcript_is_split_but_capped_at_max_calls():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=completion(GOOD))

    exchanges = build_exchanges(turns(30))  # 10 windows
    output = analyzer_with(handler, max_input_chars=1200, max_calls=3).analyze(exchanges)
    assert 1 < output.calls <= 3 and len(calls) == output.calls
    assert len(output.findings) == output.calls  # merged

    with pytest.raises(AnalysisError, match="Transcript too long"):
        analyzer_with(handler, max_input_chars=100, max_calls=3).analyze(exchanges)


def test_transcript_text_is_not_logged(caplog):
    caplog.set_level("DEBUG")
    analyzer_with(lambda r: httpx.Response(200, json=completion(GOOD))).analyze(build_exchanges(turns(4)))
    assert "Fictional line" not in caplog.text and API_KEY not in caplog.text


def test_prompt_v2_asks_for_broad_topic_labels():
    assert PROMPT_VERSION == "v2"  # part of the analysis cache key: v1 results miss
    for label in ("work", "relationships", "family", "self-worth", "health", "anger", "coping", "daily life"):
        assert label in SYSTEM_PROMPT
    assert "put the specific detail in the explanation" in SYSTEM_PROMPT


def test_cache_identity_changes_with_prompt_version():
    assert "prompt-v2" in AnalyzerStub().cache_identity
