import json
import uuid

import pytest

from analysis_worker.handler import AnalysisJobHandler, analysis_cache_key, result_key
from shared.analysis import AnalysisError, AnalyzerStub, ModelOutput
from shared.storage import StorageError, StorageStub
from tests.stubs import PublisherStub

TURNS = [
    {"turn_id": "t1", "speaker": "therapist", "start": 0.0, "end": 3.0, "text": "Were you sad when it was cancelled?"},
    {"turn_id": "t2", "speaker": "client", "start": 3.5, "end": 8.0, "text": "No, mostly frustrated."},
    {"turn_id": "t3", "speaker": "therapist", "start": 8.5, "end": 10.0, "text": "Frustrated with whom?"},
    {"turn_id": "t4", "speaker": "client", "start": 10.5, "end": 15.0, "text": "With myself, if I'm honest."},
    {"turn_id": "t5", "speaker": "therapist", "start": 15.5, "end": 17.0, "text": "Say more."},
]


class CountingAnalyzer(AnalyzerStub):
    def __init__(self, identity="stub:test", error=None, output=None):
        self.identity, self.error, self.output = identity, error, output
        self.calls = 0

    @property
    def cache_identity(self):
        return self.identity

    def analyze(self, exchanges):
        self.calls += 1
        if self.error:
            raise self.error
        return self.output or super().analyze(exchanges)


@pytest.fixture
def storage(tmp_path):
    stub = StorageStub(tmp_path / "s3")
    stub.ensure_bucket()
    return stub


@pytest.fixture
def publisher():
    return PublisherStub()


def new_job(storage, turns=TURNS):
    job_id = str(uuid.uuid4())
    key = f"transcripts/{job_id}.confirmed.json"
    storage.put_json(key, {"job_id": job_id, "turns": turns})
    return job_id, json.dumps({"job_id": job_id, "transcript_key": key}).encode()


def events(publisher, job_id):
    return [m for q, m in publisher.messages if q == "job.events" and m["job_id"] == job_id]


def test_success_saves_result_with_kept_and_rejected_items(storage, publisher, caplog):
    caplog.set_level("INFO")
    handler = AnalysisJobHandler(storage, publisher, CountingAnalyzer())
    job_id, body = new_job(storage)
    handler(body)

    running, finished = events(publisher, job_id)
    assert (running["stage"], running["status"]) == ("analysis", "running")
    assert finished["status"] == "finished" and finished["result_key"] == result_key(job_id)
    assert (finished["cache_hit"], finished["llm_calls"], finished["analyzer"]) == (False, 1, "stub")
    assert "1 items rejected by the citation check" in finished["reason"]

    result = storage.get_json(result_key(job_id))
    assert result["source"] == "llm" and result["prompt_version"] == "v2"
    assert all(set(f["client_turn_ids"]) <= {"t2", "t4"} for f in result["findings"])
    assert result["rejected"][0]["reasons"] == ["cites therapist turns as client evidence: t1"]
    assert "frustrated" not in caplog.text  # no transcript text in logs


def test_same_turns_twice_calls_the_model_once(storage, publisher):
    analyzer = CountingAnalyzer()
    handler = AnalysisJobHandler(storage, publisher, analyzer)
    first, first_body = new_job(storage)
    second, second_body = new_job(storage)  # a resubmission with identical confirmed turns
    handler(first_body)
    handler(second_body)

    assert analyzer.calls == 1
    assert (handler.llm_calls, handler.cache_hits) == (1, 1)
    hit = events(publisher, second)[-1]
    assert (hit["cache_hit"], hit["llm_calls"]) == (True, 0)
    assert storage.get_json(result_key(second))["source"] == "cache"
    assert storage.get_json(result_key(second))["findings"] == storage.get_json(result_key(first))["findings"]


def swapped_roles(turns):
    swap = {"therapist": "client", "client": "therapist"}
    return [t | {"speaker": swap[t["speaker"]]} for t in turns]


@pytest.mark.parametrize(
    ("second_turns", "second_identity"),
    [(swapped_roles(TURNS), "stub:test"),  # only roles changed
     (TURNS, "stub:test-prompt-v2")],      # only prompt version / settings changed
)
def test_roles_or_prompt_change_misses_the_cache(storage, publisher, second_turns, second_identity):
    first = CountingAnalyzer()
    AnalysisJobHandler(storage, publisher, first)(new_job(storage)[1])
    second = CountingAnalyzer(identity=second_identity)
    AnalysisJobHandler(storage, publisher, second)(new_job(storage, second_turns)[1])
    assert (first.calls, second.calls) == (1, 1)


def test_cache_key_depends_on_roles_and_identity():
    base = analysis_cache_key(TURNS, "x")
    assert base.startswith("results/cache/")
    assert analysis_cache_key(TURNS, "x") == base
    assert analysis_cache_key(swapped_roles(TURNS), "x") != base
    assert analysis_cache_key(TURNS, "y") != base


def test_duplicates_from_overlap_are_removed_before_saving(storage, publisher):
    dup = {"topic": "work", "feeling": "frustration", "client_turn_ids": ["t4"], "explanation": "x"}
    analyzer = CountingAnalyzer(output=ModelOutput([dup, dict(dup)], [], False, calls=1))
    job_id, body = new_job(storage)
    AnalysisJobHandler(storage, publisher, analyzer)(body)
    result = storage.get_json(result_key(job_id))
    assert len(result["findings"]) == 1 and result["duplicates_removed"] == 1


@pytest.mark.parametrize(
    ("analyzer", "turns", "upload", "reason", "llm_calls"),
    [
        (CountingAnalyzer(), TURNS, False, "Confirmed transcript not found in storage", None),
        (CountingAnalyzer(), [t | {"speaker": "therapist"} for t in TURNS], True, "Transcript has no client turns", None),
        (CountingAnalyzer(), [TURNS[0] | {"speaker": "Speaker 0"}], True,
         "Confirmed transcript has unconfirmed speaker roles", None),
        (CountingAnalyzer(), [{"turn_id": "t1"}], True, "Confirmed transcript is invalid", None),
        (CountingAnalyzer(error=AnalysisError("LLM provider rejected the API key", calls=1)), TURNS, True,
         "LLM provider rejected the API key", 1),
        (CountingAnalyzer(error=AnalysisError("Model returned invalid JSON after 2 attempts", calls=2)), TURNS, True,
         "Model returned invalid JSON after 2 attempts", 2),
        (CountingAnalyzer(error=StorageError("S3 x")), TURNS, True, "Storage error while analyzing; please retry", None),
        (CountingAnalyzer(error=KeyError("secret text")), TURNS, True, "Internal error while analyzing (KeyError)", None),
    ],
)
def test_failures_publish_short_reason(storage, publisher, analyzer, turns, upload, reason, llm_calls):
    handler = AnalysisJobHandler(storage, publisher, analyzer)
    if upload:
        job_id, body = new_job(storage, turns)
    else:
        job_id = str(uuid.uuid4())
        body = json.dumps({"job_id": job_id, "transcript_key": f"transcripts/{job_id}.confirmed.json"}).encode()
    handler(body)
    last = events(publisher, job_id)[-1]
    assert (last["status"], last["reason"]) == ("failed", reason)
    assert last.get("llm_calls") == llm_calls
    assert "result_key" not in last
    assert not storage.exists(result_key(job_id))


def test_failed_analysis_is_not_cached(storage, publisher):
    AnalysisJobHandler(storage, publisher, CountingAnalyzer(error=AnalysisError("x", calls=1)))(new_job(storage)[1])
    working = CountingAnalyzer()
    AnalysisJobHandler(storage, publisher, working)(new_job(storage)[1])
    assert working.calls == 1


@pytest.mark.parametrize("body", [b"nope", b"{}", json.dumps({"transcript_key": "x"}).encode()])
def test_message_without_job_id_is_dropped(storage, publisher, body, caplog):
    AnalysisJobHandler(storage, publisher, CountingAnalyzer())(body)
    assert publisher.messages == [] and "without a job_id" in caplog.text
