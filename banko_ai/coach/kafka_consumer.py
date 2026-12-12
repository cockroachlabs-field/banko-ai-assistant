"""SignalsKafkaConsumer — prod-mode signal transport.

Polls the `banko.spending_signals` topic (value = the signal row as JSON,
the same shape as the webhook envelope's `after` row). Normalizes to
`Signal` and hands to `SignalHandler` — identical contract to the webhook
receiver, so the Coach can't tell which transport produced the event.

What arrives is every change to a row of spending_signals, not only new
signals. The handler's own claim is a change and comes back as a message
(the handler answers "replayed"). A deleted row comes as a message whose
value is the JSON literal null, or as one with no value at all, depending
on how the connector is set up: banko deletes signal rows itself
(delete_users, the idle account expiry) and so does row-level TTL, so both
are ordinary traffic and are passed over.

Kafka does not send a message again while this process lives, and the next
commit moves the group past whatever came before it. So a message is never
left behind unfinished: the consumer stays on it until it is handled or
given up on, and commits it then.

Failure modes:
  - poison message (anything that is not a signal row): publish to
    `<topic>.dlq` and commit (otherwise we'd block the partition forever).
  - the handler fails: tried again in place, after a pause
    (`handle_until_done`). The handler counts the tries that cost a model
    call and gives up after three, or at once on what the database refuses;
    the message then goes to the DLQ and is committed. What still arrives
    of that signal (the claims it released come back as messages) the
    handler answers "given_up", with no model call. The DLQ gets a signal
    once for each time it is given up on, whoever took the last failure:
    with the webhook on as well, that may have been its task, and all this
    consumer hears is "given_up".
  - the database is away: no claim was taken, so no try is counted and the
    consumer waits on the message, a pause of up to 30 s between tries. The
    next message would fail the same way.
  - a commit the broker refuses: logged, and on with the next message. It
    is what a consumer gets that was put out of its group for being slow;
    the next poll brings it back in and reads from the last commit again,
    and the handler answers what it has seen before "replayed".
  - reading the broker raises: the run loop pauses, longer each time in a
    row. One message that went through ends the row. A broker that is out
    of reach (down, restarting, a leader moving) is one warning line a
    try; only what is none of that is logged as a crash, with its
    traceback.
  - the DLQ cannot be written: the message is passed over all the same,
    and the entry is made up for when the message or the signal is read
    again. The DLQ counts as told once a write went through.

Testability: the constructor takes `kafka_consumer_factory`, `commit_fn`,
`dlq_send_fn` and `sleep_fn` callables so tests can inject fakes (see
tests/coach/test_kafka_consumer.py).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .handler import SignalHandler, handle_until_done
from .signals import Signal

log = logging.getLogger("banko.coach.kafka")


@dataclass
class SignalsKafkaConsumer:
    handler: SignalHandler
    kafka_consumer_factory: Callable[[], Iterable[Any]]
    commit_fn: Callable[[Any], None]
    dlq_send_fn: Callable[[bytes, str], None] | None = None
    backoff_seconds: tuple[int, ...] = (1, 2, 5, 10, 30)
    sleep_fn: Callable[[float], None] = time.sleep
    _crashes: int = field(default=0, init=False, repr=False)
    # What the DLQ has been told: a signal given up on (by its id) and a
    # poison message (by where it is on the topic). A message is read again
    # after a refused commit, and a signal comes more than once anyway.
    _told: dict[Any, None] = field(default_factory=dict, init=False, repr=False)

    def run_forever(self) -> None:
        """Outer loop: pauses after a read that failed, longer for each one
        in a row. Inner loop is `run_once`."""
        while True:
            try:
                self.run_once()
                self._crashes = 0
            except Exception as e:
                wait = self.backoff_seconds[min(self._crashes,
                                                 len(self.backoff_seconds) - 1)]
                if _out_of_reach(e):
                    # Nothing crashed: the loop pauses and reads again. One
                    # line, then. With a broker stopped for a minute this
                    # was "kafka consumer crashed" and ninety lines of
                    # kafka-python's own stack, six times over.
                    said = str(e)
                    if not said.startswith(type(e).__name__):
                        said = f"{type(e).__name__}: {said}"
                    log.warning("the broker is out of reach (%s); reading again in %ss", said, wait)
                else:
                    log.exception("kafka consumer crashed; backing off %ss", wait)
                self.sleep_fn(wait)
                self._crashes += 1

    def run_once(self) -> None:
        """Reads the broker (or fake) until it has nothing more. The real
        consumer never runs out, so production stays in here: a message
        that went through is what ends a row of crashes, not this
        returning. Exposed for tests; production calls `run_forever`."""
        consumer = self.kafka_consumer_factory()
        for msg in consumer:
            self._process_one(msg)
            self._crashes = 0

    def _process_one(self, msg: Any) -> None:
        raw = msg.value
        offset = getattr(msg, "offset", "?")
        if raw is None:
            # A tombstone: the row is gone, and so is whatever it asked for.
            self._commit(msg)
            return
        try:
            data = json.loads(raw.decode("utf-8"))
            signal = None if data is None else Signal.from_dict(data)
        except Exception as e:  # noqa: BLE001 - whatever cannot be read is poison, whatever it raised
            log.error("poison message at offset=%s: %s", offset, e)
            at = (getattr(msg, "partition", None), getattr(msg, "offset", None))
            # Known by where it is and by what it is: a topic made again
            # under the running app starts its offsets over.
            self._tell(None if None in at else ("at", *at, hash(raw)), raw, str(e))
            self._commit(msg)
            return
        if signal is None:
            # The JSON literal null: the row was deleted.
            self._commit(msg)
            return

        try:
            result = handle_until_done(self.handler, signal, pauses=self.backoff_seconds, sleep_fn=self.sleep_fn)
        except Exception as e:
            # The handler has given up on the signal: it had its tries, or
            # the database refused it, which it would again.
            log.exception("giving up on signal %s at offset=%s, sending to DLQ", signal.signal_id, offset)
            self._told.pop(signal.signal_id, None)
            self._tell(signal.signal_id, raw, str(e))
        else:
            status = result.get("status") if isinstance(result, dict) else None
            if status != "given_up":
                # Handled, or with somebody: should it be given up on
                # later, that is news again.
                self._told.pop(signal.signal_id, None)
            elif signal.signal_id not in self._told:
                # Given up on by another caller of the handler (the
                # webhook's task), which has no DLQ to write to, or by this
                # one when its own entry could not be written.
                log.error("signal %s was given up on, sending to DLQ (offset=%s)", signal.signal_id, offset)
                self._tell(signal.signal_id, raw, "given up on after its tries")
        self._commit(msg)

    def _commit(self, msg: Any) -> None:
        try:
            self.commit_fn(msg)
        except Exception as e:
            log.warning("offset %s was not committed (%s: %s); it is read again after the next poll",
                        getattr(msg, "offset", "?"), type(e).__name__, e)

    def _tell(self, what: Any, raw: bytes, error: str) -> None:
        """Write the DLQ what it has not been told of yet (`what` is how it
        is known again; None for what cannot be, which is always written).
        Told is when the write went through: taken as told before it, an
        entry whose write failed was never made up for."""
        if what is not None and what in self._told:
            return
        if not self._to_dlq(raw, error) or what is None:
            return
        self._told[what] = None
        while len(self._told) > _TOLD:
            self._told.pop(next(iter(self._told)))

    def _to_dlq(self, raw: bytes, error: str) -> bool:
        """Whether the entry is written (or there is no DLQ to write)."""
        if self.dlq_send_fn is None:
            return True
        try:
            self.dlq_send_fn(raw, error)
        except Exception:
            log.exception("could not write to the DLQ; the message is passed over all the same")
            return False
        return True


# How many DLQ entries are remembered, so that none is written twice.
_TOLD = 1000


def _out_of_reach(exc: BaseException) -> bool:
    """Whether a read failed because the broker could not be reached, or
    asked for the read again: a refused or lost connection, a timeout, a
    partition whose leader is moving. kafka-python says of its own errors
    which pass by themselves (`retriable`). Anything else (a refused
    authorization, a bug of ours) is a crash and keeps its traceback."""
    if isinstance(exc, OSError):
        return True
    try:
        from kafka.errors import KafkaError
    except ImportError:
        return False
    return isinstance(exc, KafkaError) and bool(getattr(exc, "retriable", False))


def build_production_consumer(handler: SignalHandler,
                               bootstrap_servers: str,
                               topic: str,
                               group_id: str = "banko-coach-v1"
                               ) -> SignalsKafkaConsumer:
    """Builds a SignalsKafkaConsumer wired to a real kafka-python broker
    consumer. Kept out of the dataclass so tests don't need a broker."""
    import kafka
    kc = kafka.KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        enable_auto_commit=False,
        # A group that has no position yet reads the topic from its start.
        # From the end, whatever was on the topic before the group had its
        # partition was never read: the first signal after a fresh start
        # (the image is up before its pipeline), and everything that came
        # while the app was down before its first commit. No row is handled
        # twice for it: the claim fails for what was handled.
        auto_offset_reset="earliest",
        # One record a poll: a nudge takes seconds (two model calls), and
        # the group puts out a consumer that does not poll for five
        # minutes. With the default 500 a poll, a burst of signals on a
        # slow model was one batch that outlasted that, and every commit
        # after it was refused until the batch was through.
        max_poll_records=1,
    )
    producer = kafka.KafkaProducer(bootstrap_servers=bootstrap_servers)
    dlq_topic = f"{topic}.dlq"

    def commit_fn(msg):
        from kafka import OffsetAndMetadata, TopicPartition
        tp = TopicPartition(msg.topic, msg.partition)
        # kafka-python 2.3 added a required leader_epoch field; -1 means
        # unknown, which the broker accepts for plain offset commits.
        kc.commit({tp: OffsetAndMetadata(msg.offset + 1, None, -1)})

    def dlq_send_fn(raw_value: bytes, error: str):
        producer.send(dlq_topic, raw_value,
                      headers=[("error", error.encode())])
        producer.flush()

    return SignalsKafkaConsumer(
        handler=handler,
        kafka_consumer_factory=lambda: kc,
        commit_fn=commit_fn,
        dlq_send_fn=dlq_send_fn,
    )
