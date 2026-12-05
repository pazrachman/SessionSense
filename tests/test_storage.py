import io
from urllib.parse import parse_qs, urlparse

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from shared.config import Settings
from shared.storage import ObjectNotFound, Storage, StorageError, StorageStub

SETTINGS = Settings(
    s3_endpoint_url="http://seaweedfs:8333",
    s3_public_endpoint_url="http://localhost:8333",
    s3_access_key="test-access-key",
    s3_secret_key="test-secret-key-123",
    s3_bucket="sessionsense",
)


@pytest.fixture
def stub(tmp_path) -> StorageStub:
    storage = StorageStub(tmp_path)
    storage.ensure_bucket()
    return storage


def test_stub_round_trip(stub, tmp_path):
    source = tmp_path / "in.bin"
    source.write_bytes(b"hello")
    stub.upload_file(source, "originals/job/in.bin")
    stub.upload_fileobj(io.BytesIO(b"world"), "clips/job/audio.wav")

    assert stub.exists("originals/job/in.bin") and stub.exists("clips/job/audio.wav")
    target = tmp_path / "out.bin"
    stub.download_file("originals/job/in.bin", target)
    assert target.read_bytes() == b"hello"

    stub.delete("originals/job/in.bin")
    assert not stub.exists("originals/job/in.bin")
    with pytest.raises(ObjectNotFound):
        stub.download_file("originals/job/in.bin", target)


@pytest.mark.parametrize("key", ["", "/abs", "a/../b", "..", "a\\b"])
def test_invalid_keys_are_rejected(stub, key):
    with pytest.raises(ValueError):
        stub.exists(key)


def test_storage_requires_credentials():
    with pytest.raises(ValueError):
        Storage(Settings())


def test_presigned_url_uses_public_endpoint_and_expires():
    # boto3 signs locally; no network needed.
    url = Storage(SETTINGS).presigned_url("clips/job/clip.mp4", expires_seconds=120)
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert f"{parsed.scheme}://{parsed.netloc}" == "http://localhost:8333"
    assert parsed.path == "/sessionsense/clips/job/clip.mp4"
    assert query["X-Amz-Expires"] == ["120"]
    assert "X-Amz-Signature" in query
    assert "test-secret-key-123" not in url


@pytest.mark.parametrize("expires", [0, 7 * 24 * 3600 + 1])
def test_presigned_url_rejects_bad_expiry(stub, expires):
    with pytest.raises(ValueError):
        stub.presigned_url("a/b", expires_seconds=expires)
    with pytest.raises(ValueError):
        Storage(SETTINGS).presigned_url("a/b", expires_seconds=expires)


def _client_error(code, operation="HeadBucket"):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, operation)


class FakeS3Client:
    """Scripted head_bucket outcomes; records create_bucket calls."""

    def __init__(self, head_outcomes, create_error=None):
        self.head_outcomes = list(head_outcomes)
        self.create_error = create_error
        self.created = []

    def head_bucket(self, Bucket):
        outcome = self.head_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

    def create_bucket(self, Bucket):
        if self.create_error:
            raise self.create_error
        self.created.append(Bucket)

    def head_object(self, Bucket, Key):
        raise _client_error("404", "HeadObject")


def test_ensure_bucket_retries_until_s3_is_up_then_creates_it(caplog):
    caplog.set_level("INFO")
    client = FakeS3Client(
        [EndpointConnectionError(endpoint_url="http://seaweedfs:8333"), _client_error("503"),
         _client_error("404")]
    )
    sleeps = []
    Storage(SETTINGS, client=client).ensure_bucket(sleep=sleeps.append)
    assert client.created == ["sessionsense"]
    assert sleeps == [1.0, 2.0]
    assert "test-secret-key-123" not in caplog.text and "test-access-key" not in caplog.text


def test_ensure_bucket_accepts_existing_bucket():
    client = FakeS3Client([None])
    Storage(SETTINGS, client=client).ensure_bucket(sleep=lambda _: None)
    assert client.created == []


def test_ensure_bucket_tolerates_creation_race():
    client = FakeS3Client([_client_error("NoSuchBucket")], create_error=_client_error("BucketAlreadyOwnedByYou"))
    Storage(SETTINGS, client=client).ensure_bucket(sleep=lambda _: None)


@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ([_client_error("403")], "credentials"),
        ([EndpointConnectionError(endpoint_url="x")] * 3, "after 3 attempts"),
    ],
)
def test_ensure_bucket_gives_up(outcomes, message):
    with pytest.raises(StorageError, match=message):
        Storage(SETTINGS, client=FakeS3Client(outcomes)).ensure_bucket(
            max_attempts=3, sleep=lambda _: None
        )


def test_exists_maps_404_to_false():
    assert Storage(SETTINGS, client=FakeS3Client([])).exists("clips/x/clip.mp4") is False
