import json
from types import SimpleNamespace

import pika
import pytest
from pika.exceptions import AMQPConnectionError

from shared.config import Settings
from shared.rabbitmq import connect_with_retry, consume, declare_queues, publish_json


class FakeChannel:
    def __init__(self, deliveries=()):
        self.deliveries = list(deliveries)
        self.declared = []
        self.acked = []
        self.nacked = []
        self.published = []
        self.prefetch = None

    def queue_declare(self, queue, durable):
        self.declared.append((queue, durable))

    def basic_qos(self, prefetch_count):
        self.prefetch = prefetch_count

    def consume(self, queue, inactivity_timeout):
        yield from self.deliveries

    def basic_ack(self, delivery_tag):
        self.acked.append(delivery_tag)

    def basic_nack(self, delivery_tag, requeue):
        self.nacked.append((delivery_tag, requeue))

    def basic_publish(self, exchange, routing_key, body, properties):
        self.published.append((exchange, routing_key, body, properties))


def _delivery(tag, body=b"{}"):
    return SimpleNamespace(delivery_tag=tag), None, body


SETTINGS = Settings(rabbitmq_host="broker", rabbitmq_password="super-secret-pw")


def test_connect_retries_until_broker_is_up():
    attempts = []
    sleeps = []
    connection = object()

    def factory(params):
        attempts.append(params)
        if len(attempts) < 3:
            raise AMQPConnectionError("down")
        return connection

    result = connect_with_retry(SETTINGS, sleep=sleeps.append, connection_factory=factory)
    assert result is connection
    assert len(attempts) == 3
    assert sleeps == [1.0, 2.0]
    assert attempts[0].host == "broker"


def test_connect_backoff_is_capped():
    sleeps = []

    def factory(params):
        if len(sleeps) < 6:
            raise AMQPConnectionError("down")
        return object()

    connect_with_retry(
        SETTINGS, initial_delay=1, max_delay=5, sleep=sleeps.append, connection_factory=factory
    )
    assert sleeps == [1, 2, 4, 5, 5, 5]


def test_connect_gives_up_after_max_attempts():
    def factory(params):
        raise AMQPConnectionError("down")

    with pytest.raises(AMQPConnectionError):
        connect_with_retry(SETTINGS, max_attempts=2, sleep=lambda _: None, connection_factory=factory)


def test_connect_does_not_log_password(caplog):
    caplog.set_level("DEBUG")

    def factory(params):
        raise AMQPConnectionError("down")

    with pytest.raises(AMQPConnectionError):
        connect_with_retry(SETTINGS, max_attempts=3, sleep=lambda _: None, connection_factory=factory)
    assert "super-secret-pw" not in caplog.text
    assert "broker" in caplog.text


def test_declare_queues_are_durable():
    channel = FakeChannel()
    declare_queues(channel, ["a", "b"])
    assert channel.declared == [("a", True), ("b", True)]


def test_publish_json_is_persistent():
    channel = FakeChannel()
    publish_json(channel, "jobs", {"session_id": 1})
    exchange, routing_key, body, properties = channel.published[0]
    assert (exchange, routing_key) == ("", "jobs")
    assert json.loads(body) == {"session_id": 1}
    assert properties.delivery_mode == pika.DeliveryMode.Persistent.value


def test_consume_acks_handled_messages_and_ticks_when_idle():
    channel = FakeChannel([_delivery(1, b"x"), (None, None, None), _delivery(2, b"y")])
    received, ticks = [], []
    consume(channel, "jobs", received.append, on_tick=lambda: ticks.append(1))
    assert received == [b"x", b"y"]
    assert channel.acked == [1, 2]
    assert channel.nacked == []
    assert len(ticks) == 3
    assert channel.prefetch == 1


def test_consume_rejects_messages_whose_handler_fails():
    channel = FakeChannel([_delivery(7), _delivery(8)])

    def handler(body):
        if not channel.nacked:
            raise RuntimeError("boom")

    consume(channel, "jobs", handler)
    assert channel.nacked == [(7, False)]
    assert channel.acked == [8]


class CancellableChannel(FakeChannel):
    cancelled = False

    def cancel(self):
        self.cancelled = True


def test_consume_stops_when_stop_event_is_set():
    import threading

    stop = threading.Event()
    channel = CancellableChannel([_delivery(1), _delivery(2), _delivery(3)])

    def handler(body):
        stop.set()

    consume(channel, "jobs", handler, stop_event=stop)
    assert channel.acked == [1]
    assert channel.cancelled
