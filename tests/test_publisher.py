import pytest

from shared.publisher import PublishError
from tests.stubs import PublisherStub


def test_publish_encodes_json_and_records_queue():
    publisher = PublisherStub()
    publisher.publish("media.jobs", {"job_id": "abc", "stage": "media"})
    assert publisher.messages == [("media.jobs", {"job_id": "abc", "stage": "media"})]


@pytest.mark.parametrize("payload", [{}, {"job_id": ""}, {"stage": "media"}])
def test_publish_requires_job_id(payload):
    publisher = PublisherStub()
    with pytest.raises(ValueError):
        publisher.publish("media.jobs", payload)
    assert publisher.attempts == 0


def test_publish_retries_once_after_a_failure():
    publisher = PublisherStub(fail_times=1)
    publisher.publish("media.jobs", {"job_id": "abc"})
    assert publisher.attempts == 2
    assert len(publisher.messages) == 1


def test_publish_raises_after_two_failures():
    publisher = PublisherStub(fail_times=2)
    with pytest.raises(PublishError):
        publisher.publish("media.jobs", {"job_id": "abc"})
    assert publisher.messages == []
