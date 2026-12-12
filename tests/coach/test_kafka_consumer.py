"""Unit tests for SignalsKafkaConsumer. Uses a fake consumer (no broker)."""

import json
from collections import namedtuple
from unittest.mock import MagicMock

import pytest

from banko_ai.coach.kafka_consumer import SignalsKafkaConsumer
from banko_ai.coach.signals import Signal, SignalType

_FakeMsg = namedtuple("Msg", ["value", "key", "offset", "partition"])


def _fake_msg(payload: dict, offset: int = 0):
    return _FakeMsg(value=json.dumps(payload).encode(), key=b"key", offset=offset,
                    partition=0)


def _valid_signal_payload(idem: str = "k-1") -> dict:
    return {
        "signal_id": "ee111111-1111-1111-1111-111111111111",
        "user_id":   "ee222222-2222-2222-2222-222222222222",
        "signal_type": "budget_threshold",
        "severity": "warn",
        "payload": {"category": "dining", "pct_used": 0.5},
        "idempotency_key": idem,
    }


def test_consumer_normalizes_and_calls_handler():
    handler = MagicMock()
    fake_consumer = iter([_fake_msg(_valid_signal_payload("k-good"))])
    consumer = SignalsKafkaConsumer(
        handler=handler,
        kafka_consumer_factory=lambda: fake_consumer,
        commit_fn=MagicMock(),
    )
    consumer.run_once()
    assert handler.handle.call_count == 1
    sig = handler.handle.call_args[0][0]
    assert isinstance(sig, Signal)
    assert sig.signal_type == SignalType.BUDGET_THRESHOLD


def test_consumer_skips_poison_and_records_dlq():
    handler = MagicMock()
    bad = _FakeMsg(value=b"not json at all", key=b"k", offset=1, partition=0)
    fake_consumer = iter([bad])
    dlq = MagicMock()
    consumer = SignalsKafkaConsumer(
        handler=handler,
        kafka_consumer_factory=lambda: fake_consumer,
        commit_fn=MagicMock(),
        dlq_send_fn=dlq,
    )
    consumer.run_once()
    assert handler.handle.call_count == 0
    assert dlq.call_count == 1


def test_consumer_commits_only_after_handler_success():
    handler = MagicMock()
    commit = MagicMock()
    fake_consumer = iter([_fake_msg(_valid_signal_payload("k-commit"))])
    consumer = SignalsKafkaConsumer(
        handler=handler,
        kafka_consumer_factory=lambda: fake_consumer,
        commit_fn=commit,
    )
    consumer.run_once()
    assert commit.call_count == 1


class _Handler:
    """A handler that does what the script says, per signal key: an exception
    is raised, anything else returned. `gives_up_after` is how many failures
    of one signal make it say it has given up, as the real one does."""

    def __init__(self, script: dict[str, list] | None = None, gives_up_after: int | None = None):
        self.script = {key: list(outcomes) for key, outcomes in (script or {}).items()}
        self.gives_up_after = gives_up_after
        self.failures: dict[str, int] = {}
        self.handled: list[str] = []

    def handle(self, signal):
        key = signal.idempotency_key
        self.handled.append(key)
        outcomes = self.script.get(key)
        outcome = outcomes.pop(0) if outcomes else {"status": "delivered"}
        if isinstance(outcome, Exception):
            self.failures[key] = self.failures.get(key, 0) + 1
            raise outcome
        return outcome

    def given_up(self, signal) -> bool:
        return (self.gives_up_after is not None
                and self.failures.get(signal.idempotency_key, 0) >= self.gives_up_after)


def _run(messages, handler, commit=None):
    """run_once over these messages. Returns the commits, the DLQ and the pauses taken."""
    commit = commit or MagicMock()
    dlq = MagicMock()
    pauses: list[float] = []
    consumer = SignalsKafkaConsumer(handler=handler, kafka_consumer_factory=lambda: iter(messages),
                                    commit_fn=commit, dlq_send_fn=dlq, sleep_fn=pauses.append)
    consumer.run_once()
    return commit, dlq, pauses


def test_a_signal_whose_parent_row_vanished_is_committed_without_a_word():
    # A signal deleted between the changefeed capturing it and banko reading
    # it: the handler finds no row to claim and answers "stale".
    handler = _Handler({"k-gone": [{"status": "stale"}]})
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-gone"), offset=5)], handler)
    assert commit.call_count == 1 and dlq.call_count == 0 and pauses == []


# --- what the real pipeline puts on the topic -----------------------------
# Debezium's unwrap turns a deleted row into a message whose value is the
# JSON literal null. Banko deletes signal rows itself (delete_users, the idle
# account expiry) and so does row-level TTL, so these are ordinary traffic.

def _raw(value, offset: int = 0):
    return _FakeMsg(value=value, key=b"key", offset=offset, partition=0)


def _consumer(messages, handler=None, **more):
    handler = handler or MagicMock()
    commit, dlq = MagicMock(), MagicMock()
    consumer = SignalsKafkaConsumer(handler=handler, kafka_consumer_factory=lambda: iter(messages),
                                    commit_fn=commit, dlq_send_fn=dlq, **more)
    return consumer, handler, commit, dlq


def test_a_deleted_row_is_passed_over_quietly():
    consumer, handler, commit, dlq = _consumer([_raw(b"null", offset=7)])
    consumer.run_once()
    assert handler.handle.call_count == 0
    assert dlq.call_count == 0, "a delete is not a poison message"
    assert commit.call_count == 1


def test_a_tombstone_is_passed_over_quietly():
    consumer, handler, commit, dlq = _consumer([_raw(None, offset=8)])
    consumer.run_once()
    assert handler.handle.call_count == 0
    assert dlq.call_count == 0
    assert commit.call_count == 1


@pytest.mark.parametrize("value", [b"123", b"true", b'"a string"', b"[]", b"[1, 2]", b"{}", b"\xff\xfe",
                                   b"not json at all"])
def test_a_value_that_is_no_signal_goes_to_the_dlq(value):
    consumer, handler, commit, dlq = _consumer([_raw(value)])
    consumer.run_once()  # must not raise: one bad message never stops the loop
    assert handler.handle.call_count == 0
    assert dlq.call_count == 1
    assert dlq.call_args[0][0] == value
    assert commit.call_count == 1


@pytest.mark.parametrize("field, bad", [("signal_id", "x"), ("user_id", "not-a-uuid"), ("signal_id", 1),
                                        ("user_id", None), ("severity", None), ("severity", 5),
                                        ("idempotency_key", None), ("idempotency_key", ""),
                                        ("idempotency_key", 7), ("payload", 5)])
def test_a_row_the_database_would_refuse_goes_to_the_dlq_before_the_handler(field, bad):
    payload = _valid_signal_payload("k-bad") | {field: bad}
    consumer, handler, commit, dlq = _consumer([_fake_msg(payload)])
    consumer.run_once()
    assert handler.handle.call_count == 0, "no claim and no model call for a row that cannot be a signal"
    assert dlq.call_count == 1
    assert commit.call_count == 1


def test_the_messages_after_a_delete_are_still_handled():
    consumer, handler, commit, dlq = _consumer([
        _raw(b"null", offset=1), _raw(None, offset=2), _raw(b"7", offset=3),
        _fake_msg(_valid_signal_payload("k-after"), offset=4)])
    consumer.run_once()
    assert handler.handle.call_count == 1
    assert handler.handle.call_args[0][0].idempotency_key == "k-after"
    assert commit.call_count == 4


# --- a signal the handler fails on -----------------------------------------
# Kafka does not send a message again while the process lives, so a message
# that is passed without being finished is lost: the next commit moves the
# group past it. The consumer therefore stays on a message until the handler
# has answered or has given up on the signal, pausing between tries. The
# handler keeps the count (it is where the webhook and the boot replay come
# through as well), and the consumer asks it.

def test_a_failure_is_tried_again_in_place_after_a_pause():
    handler = _Handler({"k-blip": [RuntimeError("blip"), RuntimeError("blip")]}, gives_up_after=3)
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-blip"), offset=3),
                                _fake_msg(_valid_signal_payload("k-next"), offset=4)], handler)
    assert handler.handled == ["k-blip", "k-blip", "k-blip", "k-next"]
    assert pauses == [1, 2]
    assert dlq.call_count == 0
    assert [c[0][0].offset for c in commit.call_args_list] == [3, 4], "committed once it went through, in order"


def test_a_signal_the_handler_gave_up_on_goes_to_the_dlq_once():
    handler = _Handler({"k-never": [RuntimeError("the nudge could not be stored")] * 9}, gives_up_after=3)
    message = _fake_msg(_valid_signal_payload("k-never"), offset=6)
    commit, dlq, pauses = _run([message, _fake_msg(_valid_signal_payload("k-next"), offset=7)], handler)
    assert handler.handled == ["k-never"] * 3 + ["k-next"], "three tries, then on to the next message"
    assert pauses == [1, 2]
    assert dlq.call_count == 1 and dlq.call_args[0][0] == message.value
    assert [c[0][0].offset for c in commit.call_args_list] == [6, 7]


def test_what_the_database_refuses_goes_to_the_dlq_at_the_first_try():
    from sqlalchemy.exc import DataError
    handler = _Handler({"k-data": [DataError("stmt", {}, Exception("could not parse"))]}, gives_up_after=1)
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-data"))], handler)
    assert handler.handled == ["k-data"] and pauses == []
    assert dlq.call_count == 1 and commit.call_count == 1


def test_what_still_arrives_of_a_signal_given_up_on_is_passed_over():
    # The claims it released come back as messages, each one the same row.
    handler = _Handler({"k-over": [RuntimeError("the nudge could not be stored"),
                                   {"status": "given_up"}, {"status": "given_up"}]}, gives_up_after=1)
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-over"), offset=n) for n in (1, 2, 3)], handler)
    assert commit.call_count == 3 and pauses == []
    assert dlq.call_count == 1, "once, when it was given up on"


def test_a_signal_given_up_on_elsewhere_goes_to_the_dlq_once_too():
    """With both transports on, the tries of one signal are shared out: the
    webhook's task takes the last failure and only logs it, and all the
    consumer ever hears is "given_up". Whether the DLQ got the signal used
    to depend on which thread failed last."""
    handler = _Handler({"k-elsewhere": [{"status": "given_up"}, {"status": "given_up"}]})
    messages = [_fake_msg(_valid_signal_payload("k-elsewhere"), offset=n) for n in (1, 2)]
    commit, dlq, pauses = _run(messages, handler)
    assert dlq.call_count == 1 and dlq.call_args[0][0] == messages[0].value
    assert commit.call_count == 2 and pauses == []


def test_a_signal_that_went_through_after_all_can_be_given_up_on_again():
    # An hour on the handler tries a signal again. If that ends as it did before, the DLQ hears of it again.
    handler = _Handler({"k-twice": [{"status": "given_up"}, {"status": "replayed"}, {"status": "given_up"}]})
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-twice"), offset=n) for n in (1, 2, 3)], handler)
    assert dlq.call_count == 2


def test_a_poison_message_read_again_is_not_written_to_the_dlq_again():
    """A commit the broker refused means the same messages are read again
    after the next poll, the poison one among them."""
    bad = _FakeMsg(value=b"not json at all", key=b"k", offset=5, partition=0)
    commit, dlq, pauses = _run([bad, bad, _FakeMsg(value=b"not json either", key=b"k", offset=6, partition=0)],
                               _Handler())
    assert dlq.call_count == 2, "once for each message, however often it is read"
    assert commit.call_count == 3


def test_a_message_is_committed_only_once_the_handler_is_through_with_it():
    """Kafka sends nothing again while the process lives: a commit that went
    out before the handler had answered would lose the signal to a crash in
    between. Nothing held this in place before."""
    events: list[str] = []

    class Slow(_Handler):
        def handle(self, signal):
            events.append(f"handle {signal.idempotency_key}")
            return super().handle(signal)
    handler = Slow({"k-first": [RuntimeError("blip")]}, gives_up_after=3)
    commit = MagicMock(side_effect=lambda msg: events.append(f"commit {msg.offset}"))
    _run([_fake_msg(_valid_signal_payload("k-first"), offset=1), _fake_msg(_valid_signal_payload("k-second"), offset=2)],
         handler, commit=commit)
    assert events == ["handle k-first", "handle k-first", "commit 1", "handle k-second", "commit 2"]


def test_a_database_that_is_away_holds_the_consumer_on_its_message():
    # Nothing was claimed, so the handler counts no try and never gives up:
    # the next message would fail the same way, and sending every signal of
    # an outage to the DLQ would lose them all.
    away = [ConnectionError("the database is away")] * 8
    handler = _Handler({"k-away": away})
    commit, dlq, pauses = _run([_fake_msg(_valid_signal_payload("k-away"), offset=1),
                                _fake_msg(_valid_signal_payload("k-next"), offset=2)], handler)
    assert pauses == [1, 2, 5, 10, 30, 30, 30, 30]
    assert handler.handled == ["k-away"] * 9 + ["k-next"]
    assert dlq.call_count == 0
    assert [c[0][0].offset for c in commit.call_args_list] == [1, 2]


def test_a_commit_the_broker_refuses_stops_nothing():
    # A consumer that was slow enough to be put out of its group has every
    # commit refused until its next poll brings it back in, and then reads
    # from the last commit again. Each refusal used to be a crash and a
    # pause of up to 30 s, for every message still in the batch.
    def commit(msg):
        if msg.offset in (0, 1):
            raise RuntimeError("CommitFailedError")
    handler = _Handler()
    refused = MagicMock(side_effect=commit)
    _, dlq, pauses = _run([_fake_msg(_valid_signal_payload(f"k-{n}"), offset=n) for n in range(3)], handler,
                          commit=refused)
    assert handler.handled == ["k-0", "k-1", "k-2"]
    assert pauses == [] and dlq.call_count == 0
    assert refused.call_count == 3


def test_a_dlq_that_cannot_be_written_stops_nothing():
    handler = _Handler()
    commit = MagicMock()
    consumer = SignalsKafkaConsumer(handler=handler, kafka_consumer_factory=lambda: iter([
        _raw(b"not a signal", offset=1), _fake_msg(_valid_signal_payload("k-after"), offset=2)]),
        commit_fn=commit, dlq_send_fn=MagicMock(side_effect=RuntimeError("no broker")), sleep_fn=lambda s: None)
    consumer.run_once()
    assert handler.handled == ["k-after"]
    assert commit.call_count == 2


# --- the outer loop -----------------------------------------------------------

class _Stop(BaseException):
    """Ends run_forever from inside a test."""


def _forever(steps):
    """run_forever over these steps: a message is delivered, an exception is
    what reading the broker raises. Returns the pauses it took."""
    pauses: list[float] = []
    source = iter(steps)

    class Broker:
        def __iter__(self):
            return self

        def __next__(self):
            try:
                step = next(source)
            except StopIteration:
                raise _Stop from None
            if isinstance(step, Exception):
                raise step
            return step

    broker = Broker()
    consumer = SignalsKafkaConsumer(handler=_Handler(), kafka_consumer_factory=lambda: broker,
                                    commit_fn=MagicMock(), sleep_fn=pauses.append)
    with pytest.raises(_Stop):
        consumer.run_forever()
    return pauses


def test_the_pause_after_a_crash_starts_over_once_a_message_went_through():
    lost = RuntimeError("the broker is gone")
    message = _fake_msg(_valid_signal_payload("k-through"), offset=1)
    assert _forever([lost, lost, lost, message, lost]) == [1, 2, 5, 1]


def test_a_broker_that_is_out_of_reach_is_said_in_one_line_and_is_no_crash(caplog):
    """Seen on a real broker stopped for a minute: every failed read was
    logged as "kafka consumer crashed" with ninety lines of kafka-python's
    own traceback, six times in that minute. Nothing had crashed: the loop
    pauses and reads again, and that is all there is to say."""
    import logging

    from kafka.errors import KafkaConnectionError
    away = KafkaConnectionError("[Errno 61] Connection refused")
    with caplog.at_level(logging.INFO, logger="banko.coach.kafka"):
        assert _forever([away, away, _fake_msg(_valid_signal_payload("k-back"), offset=1)]) == [1, 2]
    said = [r for r in caplog.records if r.name == "banko.coach.kafka"]
    assert [r.levelname for r in said] == ["WARNING", "WARNING"]
    assert all(r.exc_info is None for r in said), "no traceback"
    assert all("crashed" not in r.getMessage() and "Connection refused" in r.getMessage() for r in said)


def test_anything_else_the_loop_dies_of_is_still_a_crash_with_its_traceback(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="banko.coach.kafka"):
        assert _forever([TypeError("a bug of ours")]) == [1]
    said = [r for r in caplog.records if r.name == "banko.coach.kafka"]
    assert [r.levelname for r in said] == ["ERROR"] and said[0].exc_info is not None
    assert "kafka consumer crashed" in said[0].getMessage()


def test_a_dlq_entry_that_could_not_be_written_is_written_when_the_message_is_read_again():
    """The DLQ is told once, and "told" is when the write went through. It
    was taken as told before the write: a write that failed was never made
    up for."""
    bad = _FakeMsg(value=b"not json at all", key=b"k", offset=5, partition=0)
    dlq = MagicMock(side_effect=[RuntimeError("the broker is busy"), None, None])
    consumer = SignalsKafkaConsumer(handler=_Handler(), kafka_consumer_factory=lambda: iter([bad, bad, bad]),
                                    commit_fn=MagicMock(), dlq_send_fn=dlq, sleep_fn=lambda s: None)
    consumer.run_once()
    assert dlq.call_count == 2, "the failed write, then one that went through, then no more"


def test_another_poison_message_at_the_same_place_is_another_message():
    # A topic made again under the running app starts its offsets over.
    first = _FakeMsg(value=b"not json at all", key=b"k", offset=5, partition=0)
    second = _FakeMsg(value=b"no json either", key=b"k", offset=5, partition=0)
    commit, dlq, pauses = _run([first, second], _Handler())
    assert dlq.call_count == 2


def test_a_delete_costs_no_pause_at_all():
    assert _forever([_raw(b"null", offset=n) for n in range(6)]) == []


# --- the consumer banko builds ---------------------------------------------

def test_the_production_consumer_reads_one_record_per_poll(monkeypatch):
    """Measured on a real broker: with the default 500 records a poll, a few
    slow nudges in one batch outlast the poll interval, the group puts the
    consumer out and every commit is refused until the batch is through.
    With one record a poll each message starts the interval again."""
    import kafka

    from banko_ai.coach.kafka_consumer import build_production_consumer
    built: dict = {}

    def consumer(*topics, **options):
        built.update(options, topics=topics)
        return MagicMock()
    monkeypatch.setattr(kafka, "KafkaConsumer", consumer)
    monkeypatch.setattr(kafka, "KafkaProducer", lambda **options: MagicMock())
    build_production_consumer(handler=_Handler(), bootstrap_servers="broker:9092", topic="banko.spending_signals")
    assert built["topics"] == ("banko.spending_signals",)
    assert built["max_poll_records"] == 1
    assert built["enable_auto_commit"] is False and built["group_id"] == "banko-coach-v1"
    assert "value_deserializer" not in built, "the bytes are read as they are; a bare function here is deprecated"


def test_a_group_with_no_position_yet_reads_the_topic_from_its_start(monkeypatch):
    """Seen with the image started before its pipeline, as the hosted VM
    does it: the first signal's message was on the topic a moment before the
    group had its partition, the group began at the end, and that signal
    never got a nudge. Nothing else picks its row up. The same goes for
    whatever arrives while the app is down before its first commit. Reading
    from the start costs a claim that fails for every row already handled."""
    import kafka

    from banko_ai.coach.kafka_consumer import build_production_consumer
    built: dict = {}

    def consumer(*topics, **options):
        built.update(options)
        return MagicMock()
    monkeypatch.setattr(kafka, "KafkaConsumer", consumer)
    monkeypatch.setattr(kafka, "KafkaProducer", lambda **options: MagicMock())
    build_production_consumer(handler=_Handler(), bootstrap_servers="broker:9092", topic="banko.spending_signals")
    assert built["auto_offset_reset"] == "earliest"
