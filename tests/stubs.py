"""Test doubles shared by the test suite."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pika.exceptions import AMQPConnectionError

from shared.config import Settings
from shared.publisher import RabbitPublisher


class PublisherStub(RabbitPublisher):
    """Real publisher logic (job_id check, JSON encoding, retry) without a broker.

    ``fail_times`` makes the next N sends fail as if the broker were down.
    """

    def __init__(self, settings: Settings | None = None, fail_times: int = 0) -> None:
        super().__init__(settings or Settings())
        self.messages: list[tuple[str, dict[str, Any]]] = []
        self.headers: list[dict[str, str]] = []  # AMQP headers sent with each message
        self.fail_times = fail_times
        self.attempts = 0

    def _send(self, queue: str, body: bytes, headers: Mapping[str, str] | None = None) -> None:
        self.attempts += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise AMQPConnectionError("broker down (stub)")
        self.messages.append((queue, json.loads(body)))
        self.headers.append(dict(headers or {}))
