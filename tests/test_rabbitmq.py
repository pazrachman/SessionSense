import json
import threading
from types import SimpleNamespace

import pika
import pytest
from pika.exceptions import AMQPConnectionError

from shared.config import Settings
from shared.rabbitmq import connect_with_retry, consume, declare_queues, publish_json


class FakeConnection:
    def __init__(self, channel):
        self._channel = channel
        self.events_processed = 0

    def process_data_events(self, time_limit):
        self._channel.check_thread("process_data_events")
        self.events_processed += 1


class FakeChannel:
    """Records calls and the thread each one came from (pika channels are not thread-safe)."""

    def __init__(self, deliveries=()):
        self.deliveries = list(deliveries)
        self.declared = []
        self.acked = []
        self.nacked = []
        self.published = []
        self.prefetch = None
        self.owner_thread = threading.get_ident()
        self.ack_threads = []
        self.wrong_thread_calls = []
        self.connection = FakeConnection(self)

    def check_thread(self, name):
        if threading.get_ident() != self.owner_thread:
            self.wrong_thread_calls.append(name)

    def queue_declare(self, queue, durable):
        self.declared.append((queue, durable))

    def basic_qos(self, prefetch_count):
        self.check_thread("basic_qos")
        self.prefetch = prefetch_count

    def consume(self, queue, inactivity_timeout):
        yield from self.deliveries

    def basic_ack(self, delivery_tag):
        self.check_thread("basic_ack")
        self.ack_threads.append(threading.get_ident())
        self.acked.append(delivery_tag)

    def basic_nack(self, delivery_tag, requeue):
        self.check_thread("basic_nack")
        self.ack_threads.append(threading.get_ident())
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


def test_consume_rejects_messages_whose_handler_fails(caplog):
    channel = FakeChannel([_delivery(7), _delivery(8)])
    calls = []

    def handler(body):
        calls.append(body)
        if len(calls) == 1:
            raise RuntimeError("boom")

    consume(channel, "jobs", handler)
    assert channel.nacked == [(7, False)]
    assert channel.acked == [8]
    assert "rejecting it" in caplog.text and "RuntimeError: boom" in caplog.text


def test_handler_runs_in_another_thread_and_ack_comes_from_consumer_thread():
    consumer_thread = threading.get_ident()
    channel = FakeChannel([_delivery(1), _delivery(2)])
    handler_threads = []

    def handler(body):
        handler_threads.append(threading.get_ident())
        if body == b"fail":
            raise ValueError

    channel.deliveries.append(_delivery(3, b"fail"))
    consume(channel, "jobs", handler)

    assert channel.acked == [1, 2] and channel.nacked == [(3, False)]
    assert all(t != consumer_thread for t in handler_threads)
    assert channel.ack_threads == [consumer_thread] * 3
    assert channel.wrong_thread_calls == []


def test_consumer_services_heartbeats_while_a_slow_handler_runs():
    channel = FakeChannel([_delivery(1)])
    ticks = []

    def slow_handler(body):
        # Finishes only once the consumer thread has pumped events a few times.
        while channel.connection.events_processed < 3:
            threading.Event().wait(0.005)

    consume(channel, "jobs", slow_handler, on_tick=lambda: ticks.append(1), poll_interval=0.01)
    assert channel.connection.events_processed >= 3
    assert len(ticks) >= 3
    assert channel.acked == [1]
    assert channel.wrong_thread_calls == []


class CancellableChannel(FakeChannel):
    cancelled = False

    def cancel(self):
        self.cancelled = True


def test_consume_stops_when_stop_event_is_set():
    stop = threading.Event()
    channel = CancellableChannel([_delivery(1), _delivery(2), _delivery(3)])

    def handler(body):
        stop.set()

    consume(channel, "jobs", handler, stop_event=stop)
    assert channel.acked == [1]
    assert channel.cancelled
