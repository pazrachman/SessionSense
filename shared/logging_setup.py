"""Logging configuration shared by all services.

As a safety net, the formatter masks any known secret value that ends up in a
log line (message or traceback). Code should still never log secrets on purpose.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable

REDACTED = "***"
# Very short values would cause false positives when masking.
MIN_SECRET_LENGTH = 4

LOG_FORMAT = "%(asctime)s %(levelname)s [{service}] %(name)s: %(message)s"


class RedactingFormatter(logging.Formatter):
    """Formatter that replaces known secret values with '***'."""

    def __init__(self, fmt: str, secrets: Iterable[str] = ()) -> None:
        super().__init__(fmt)
        # Longest first so a secret containing another one is fully masked.
        self._secrets = sorted(
            {s for s in secrets if s and len(s) >= MIN_SECRET_LENGTH}, key=len, reverse=True
        )

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return text


def setup_logging(service_name: str, level: str = "INFO", secrets: Iterable[str] = ()) -> None:
    """Configure the root logger to write to stdout with secret redaction."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(RedactingFormatter(LOG_FORMAT.format(service=service_name), secrets))

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())

    # pika is very chatty at INFO level; botocore DEBUG output can include request headers.
    # httpx logs request URLs at INFO.
    for noisy in ("pika", "boto3", "botocore", "s3transfer", "urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
