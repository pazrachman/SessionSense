"""Object storage on SeaweedFS through its S3 API (boto3), plus a local stub for tests."""

from __future__ import annotations

import io
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from shared.config import MAX_PRESIGN_SECONDS, Settings

logger = logging.getLogger(__name__)

NOT_FOUND_CODES = {"404", "NoSuchKey", "NoSuchBucket", "NotFound"}
BUCKET_EXISTS_CODES = {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}


class StorageError(Exception):
    """A storage operation failed. Messages never contain credentials."""


class ObjectNotFound(StorageError):
    pass


def validate_key(key: str) -> str:
    if not key or key.startswith("/") or "\\" in key or ".." in key.split("/"):
        raise ValueError("invalid object key")
    return key


def clip_key(job_id: str) -> str:
    """Key of the cut excerpt video the media worker stores for a media job."""
    return f"clips/{job_id}/clip.mp4"


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _make_client(settings: Settings, endpoint_url: str) -> Any:
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},  # SeaweedFS uses path-style buckets
            retries={"max_attempts": 3, "mode": "standard"},
            connect_timeout=5,
            read_timeout=120,
        ),
    )


class Storage:
    """Bucket-scoped wrapper around a boto3 S3 client."""

    def __init__(self, settings: Settings, client: Any = None, public_client: Any = None) -> None:
        if client is None and not (settings.s3_access_key and settings.s3_secret_key):
            raise ValueError("S3_ACCESS_KEY and S3_SECRET_KEY are required")
        self.bucket = settings.s3_bucket
        self._client = client if client is not None else _make_client(settings, settings.s3_endpoint_url)
        if public_client is None:
            public_client = (
                client if client is not None
                else _make_client(settings, settings.s3_public_endpoint_url)
            )
        self._public_client = public_client

    def ensure_bucket(
        self,
        *,
        max_attempts: int = 30,
        initial_delay: float = 1.0,
        max_delay: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the bucket if missing, retrying while the S3 gateway is starting."""
        delay = initial_delay
        for attempt in range(1, max_attempts + 1):
            try:
                self._client.head_bucket(Bucket=self.bucket)
                logger.info("Bucket '%s' is ready", self.bucket)
                return
            except ClientError as exc:
                code = _error_code(exc)
                if code in NOT_FOUND_CODES:
                    self._create_bucket()
                    return
                if code in {"403", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch"}:
                    raise StorageError(
                        "S3 refused the credentials; check S3_ACCESS_KEY and S3_SECRET_KEY"
                    ) from None
                reason = code or "ClientError"
            except BotoCoreError as exc:
                reason = type(exc).__name__
            if attempt == max_attempts:
                raise StorageError(f"S3 not available after {attempt} attempts ({reason})")
            logger.warning(
                "S3 not ready (attempt %d, %s); retrying in %.1fs", attempt, reason, delay
            )
            sleep(delay)
            delay = min(delay * 2, max_delay)

    def _create_bucket(self) -> None:
        try:
            self._client.create_bucket(Bucket=self.bucket)
            logger.info("Created bucket '%s'", self.bucket)
        except ClientError as exc:
            if _error_code(exc) not in BUCKET_EXISTS_CODES:  # another service won the race
                raise StorageError(f"Could not create bucket ({_error_code(exc)})") from None
            logger.info("Bucket '%s' is ready", self.bucket)

    def upload_file(self, path: str | Path, key: str, content_type: str | None = None) -> None:
        extra = {"ContentType": content_type} if content_type else None
        self._call("upload", self._client.upload_file, str(path), self.bucket, validate_key(key),
                   ExtraArgs=extra)

    def upload_fileobj(self, fileobj: BinaryIO, key: str, content_type: str | None = None) -> None:
        extra = {"ContentType": content_type} if content_type else None
        self._call("upload", self._client.upload_fileobj, fileobj, self.bucket, validate_key(key),
                   ExtraArgs=extra)

    def download_file(self, key: str, path: str | Path) -> None:
        self._call("download", self._client.download_file, self.bucket, validate_key(key), str(path))

    def upload_bytes(self, data: bytes, key: str, content_type: str | None = None) -> None:
        self.upload_fileobj(io.BytesIO(data), key, content_type)

    def download_bytes(self, key: str) -> bytes:
        buffer = io.BytesIO()
        self._call("download", self._client.download_fileobj, self.bucket, validate_key(key), buffer)
        return buffer.getvalue()

    def put_json(self, key: str, document: Any) -> None:
        data = json.dumps(document, ensure_ascii=False).encode("utf-8")
        self.upload_bytes(data, key, "application/json")

    def get_json(self, key: str) -> Any:
        """Raises ObjectNotFound, StorageError, or ValueError for invalid JSON."""
        return json.loads(self.download_bytes(key))

    def exists(self, key: str) -> bool:
        try:
            self._call("head", self._client.head_object, Bucket=self.bucket, Key=validate_key(key))
        except ObjectNotFound:
            return False
        return True

    def delete(self, key: str) -> None:
        self._call("delete", self._client.delete_object, Bucket=self.bucket, Key=validate_key(key))

    def presigned_url(self, key: str, expires_seconds: int = 900) -> str:
        """Time-limited GET URL signed for S3_PUBLIC_ENDPOINT_URL. Never log it."""
        if not 1 <= expires_seconds <= MAX_PRESIGN_SECONDS:
            raise ValueError(f"expires_seconds must be between 1 and {MAX_PRESIGN_SECONDS}")
        return self._public_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": validate_key(key)},
            ExpiresIn=expires_seconds,
        )

    @staticmethod
    def _call(action: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ClientError as exc:
            code = _error_code(exc)
            if code in NOT_FOUND_CODES:
                raise ObjectNotFound(f"S3 {action}: object not found") from None
            raise StorageError(f"S3 {action} failed ({code or 'ClientError'})") from None
        except BotoCoreError as exc:
            raise StorageError(f"S3 {action} failed ({type(exc).__name__})") from None


class StorageStub(Storage):
    """Keeps objects in a local directory; for tests and offline development."""

    def __init__(self, root: str | Path | None = None, bucket: str = "sessionsense") -> None:
        self.bucket = bucket
        self.root = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="storage-stub-"))
        self.bucket_created = False

    def _path(self, key: str) -> Path:
        return self.root / self.bucket / validate_key(key)

    def ensure_bucket(self, **_kwargs: Any) -> None:
        (self.root / self.bucket).mkdir(parents=True, exist_ok=True)
        self.bucket_created = True

    def upload_file(self, path: str | Path, key: str, content_type: str | None = None) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def upload_fileobj(self, fileobj: BinaryIO, key: str, content_type: str | None = None) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            shutil.copyfileobj(fileobj, out)

    def download_file(self, key: str, path: str | Path) -> None:
        source = self._path(key)
        if not source.is_file():
            raise ObjectNotFound("stub download: object not found")
        shutil.copyfile(source, path)

    def download_bytes(self, key: str) -> bytes:
        source = self._path(key)
        if not source.is_file():
            raise ObjectNotFound("stub download: object not found")
        return source.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def presigned_url(self, key: str, expires_seconds: int = 900) -> str:
        if not 1 <= expires_seconds <= MAX_PRESIGN_SECONDS:
            raise ValueError(f"expires_seconds must be between 1 and {MAX_PRESIGN_SECONDS}")
        return f"stub://{self.bucket}/{validate_key(key)}?expires={expires_seconds}"

    def read_bytes(self, key: str) -> bytes:
        """Test helper."""
        return self._path(key).read_bytes()
