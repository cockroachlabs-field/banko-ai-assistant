"""SignalHandler — the transport-agnostic boundary between webhook/Kafka
adapters and the Coach.

Responsibilities:
  - idempotency dedup (per `idempotency_key`)
  - user-pref suppression (opted-out signal types)
  - invoke `coach.react(signal)`
  - persist the nudge to `coach_nudges`
  - mark `spending_signals.consumed_at`
  - emit `coach.nudge` over the supplied emitter (SocketIO in prod;
    StubEmitter in tests)

The handler is intentionally synchronous. The webhook route hands off via
a thread or queue so the HTTP ack returns fast; the handler itself is
straight-line so its failure modes are obvious.

It is also the one place that knows how often a signal has been tried.
Both transports and the boot replay come through here, and a try costs two
model calls, so the count is kept here and not by whoever is asking: see
`given_up` and `handle_until_done`.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.exc import DataError, DBAPIError, IntegrityError

from ..ai_providers.display import display_label
from ..config.settings import get_config
from .signals import Signal, SignalType

log = logging.getLogger("banko.coach.handler")


class CoachProtocol(Protocol):
    def react(self, signal: Signal) -> dict[str, Any]: ...


class EmitterProtocol(Protocol):
    def emit(self, event: str, payload: dict[str, Any],
             room: str | None = None) -> None: ...


@dataclass
class SignalHandler:
    coach: CoachProtocol
    emitter: EmitterProtocol
    database_url: str
    suppressed_types: Iterable[SignalType] = field(default_factory=tuple)
    socketio_room_prefix: str = "coach:"
    # A signal whose nudge could not be written gets this many tries, each
    # two model calls, and is then left alone for `forget_after` seconds.
    max_attempts: int = 3
    forget_after: float = 3600.0
    clock: Callable[[], float] = time.monotonic
    _failures: dict[str, tuple[int, float]] = field(default_factory=dict, init=False, repr=False)
    # The claims this handler has on a signal right now, and the ones it
    # could not release: by the row's id, what it set consumed_at to.
    _claims: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _held: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _written: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def handle(self, signal: Signal) -> dict[str, Any]:
        """Process one signal, once. Returns a status dict and never raises
        for an expected outcome (already handled, suppressed, the row gone,
        the model out of reach, given up on). What the database refuses or
        cannot do right now is raised, to whoever decides whether to try
        again: `handle_until_done` is that decision for both transports.

        Every failure counts as a try except the database being away, which
        says nothing about the signal. The model is asked once: a nudge the
        database could not store is kept for the next try. And a signal
        has one nudge: one that has its nudge already is not given another,
        whoever brings it and whatever its row says about a claim."""
        log.info("handling signal", extra={"signal_id": signal.signal_id,
                                            "type": signal.signal_type.value,
                                            "user_id": signal.user_id})

        if self._is_load_customer(signal):
            # Nobody reads a simulated customer's nudge, and with the
            # pipeline attached to a load run each one costs two model
            # calls. Asked before the claim, so the signal stays unclaimed:
            # a claimed signal with no nudge is what the boot replay looks
            # for, and it would go through every one of these again.
            return {"status": "suppressed", "signal_id": signal.signal_id}

        if self.given_up(signal):
            # It has had its tries. Asked before the claim, so the row is
            # left as it is and no model is called.
            return {"status": "given_up", "signal_id": signal.signal_id}

        # Atomic claim: set consumed_at up front with a compare-and-set.
        # Both transports share this handler, and the same signal arrives
        # on both within a second (the webhook claim INSERTs the row, the
        # changefeed ships that insert to Kafka). Marking consumed only
        # after the LLM finished left a window the width of a model call
        # in which the other transport double-processed the signal.
        # A claim this handler took and could not release is still its own.
        try:
            claimed = self._take_held(signal) or self._try_claim(signal)
            there = claimed or self._signal_row_exists(signal)
        except Exception as e:
            # A database that is away is waited for: nothing was claimed
            # and nothing spent, so there is nothing to ration. Anything
            # else is a try, and what the database refuses is the last one,
            # or a caller that waits would wait on this signal for good.
            if not _away(e):
                self._count_failure(signal, final=isinstance(e, (IntegrityError, DataError)))
            raise
        if not claimed:
            if there:
                log.info("signal already claimed or consumed, skipping",
                         extra={"signal_id": signal.signal_id})
                return {"status": "replayed", "signal_id": signal.signal_id}
            # A Kafka event can outlive its source row (test cleanup,
            # TTL, clear-demo-users): nothing to claim, nothing to nudge.
            log.info("signal row no longer exists, skipping stale event",
                     extra={"signal_id": signal.signal_id})
            return {"status": "stale", "signal_id": signal.signal_id}

        with self._lock:
            mine = self._claims.get(signal.signal_id)
        try:
            return self._nudge(signal)
        finally:
            # Its own mark only: a try that failed has released the row,
            # and another thread may have claimed it before this returns.
            with self._lock:
                if self._claims.get(signal.signal_id) is mine:
                    self._claims.pop(signal.signal_id, None)

    def _nudge(self, signal: Signal) -> dict[str, Any]:
        """The signal's nudge, with its claim in hand: written, stored and
        said, or the claim given back and the failure raised."""
        if signal.signal_type in set(self.suppressed_types):
            return {"status": "suppressed", "signal_id": signal.signal_id}

        # A nudge an earlier try wrote and the database could not store.
        with self._lock:
            nudge = self._written.pop(signal.signal_id, None)
        try:
            # One nudge a signal. It may have its nudge already: a commit
            # that landed and whose answer was lost reads as a failure, and
            # the claim was released for it. Asked with the claim in hand
            # and before the model, by whoever brings the signal next.
            stored = self._nudge_of(signal)
            if stored is not None:
                nudge_id, message, provider = stored
                if nudge is None:
                    # Somebody said so when it was written. The claim stays.
                    self._forget_failures(signal)
                    log.info("signal has its nudge already, skipping",
                             extra={"signal_id": signal.signal_id})
                    return {"status": "replayed", "signal_id": signal.signal_id, "nudge_id": nudge_id}
                # This handler wrote it and was told it had failed: it is
                # there, and nobody has been told yet.
            else:
                if nudge is None:
                    try:
                        nudge = self.coach.react(signal)
                    except Exception as e:
                        log.exception("coach failed", extra={"signal_id": signal.signal_id})
                        nudge = self._fallback_nudge(signal, error=str(e))
                        nudge["provider_used"] = "fallback"

                    # The signal payload is the nudge's grounding; lead the
                    # evidence with it so the panel is never blank even when the
                    # planner ran no tools (small local models skip them often).
                    nudge["tool_trace"] = ([{
                        "tool": "source_signal",
                        "signal_type": signal.signal_type.value,
                        "severity": signal.severity,
                        "payload": signal.payload,
                    }] + list(nudge.get("tool_trace") or []))

                nudge_id = self._persist_nudge(signal, nudge)
                message, provider = nudge["message"], nudge.get("provider_used")
        except Exception as e:
            refused = isinstance(e, (IntegrityError, DataError))
            if refused and self._gone(signal):
                # Deleted in the seconds the nudge took (a removed user, a
                # reset): there is no signal left to nudge about.
                log.info("signal row went while its nudge was written, skipping",
                         extra={"signal_id": signal.signal_id})
                return {"status": "stale", "signal_id": signal.signal_id}
            # Release the claim so the next try can take it; without this a
            # transient DB failure would strand the signal as consumed.
            self._release(signal)
            away = _away(e)
            if not away:
                # What the database refuses it refuses again: once is enough.
                self._count_failure(signal, final=refused)
            if nudge is not None and (away or isinstance(e, DBAPIError)) and not self.given_up(signal):
                # The model has answered and been paid for. What failed is
                # storing the answer, so the next try stores this one. Not
                # for a failure that never reached the database: that may
                # be the nudge's own doing, and the model is asked again.
                with self._lock:
                    self._written[signal.signal_id] = nudge
                    while len(self._written) > _REMEMBERED:
                        self._written.pop(next(iter(self._written)))
            raise
        self._forget_failures(signal)
        self.emitter.emit(
            "coach.nudge",
            payload={
                "nudge_id": nudge_id,
                "signal_id": signal.signal_id,
                "user_id": signal.user_id,
                "signal_type": signal.signal_type.value,
                "severity": signal.severity,
                "message": message,
                "provider_used": display_label(get_config(), provider),
            },
            room=f"{self.socketio_room_prefix}{signal.user_id}",
        )
        return {"status": "delivered", "signal_id": signal.signal_id,
                "nudge_id": nudge_id}

    def given_up(self, signal: Signal) -> bool:
        """Whether this signal has had its tries: `max_attempts` failures
        after the claim, or one the database refused. Kept by the row's id,
        not its key, so a row made again under the same key (the welcome
        signal of an account that was removed and came back) starts over.
        Forgotten after `forget_after` seconds, so a sender that posts the
        row again an hour later, or a claim released by hand, is not turned
        away for as long as the process lives."""
        with self._lock:
            failures, last = self._failures.get(signal.signal_id, (0, 0.0))
            if failures and self.clock() - last >= self.forget_after:
                del self._failures[signal.signal_id]
                return False
            return failures >= self.max_attempts

    def passes_over(self, signal: Signal) -> bool:
        """Whether `handle` would answer without a claim or a model call: a
        load customer's signal, or one given up on. For a caller that would
        otherwise start a task to find that out, every time the row is
        posted."""
        return self._is_load_customer(signal) or self.given_up(signal)

    def adopt(self, signal: Signal, mark: Any) -> None:
        """Take over the claim the row carries (`mark` is its consumed_at):
        the boot replay's, for a claim a process before this one left. The
        next `handle` works under it when the row still carries it, and the
        row is not released in between."""
        with self._lock:
            self._held[signal.signal_id] = mark

    def forget(self) -> None:
        """Forget every failure and every claim held: the database was set
        up again under the running process, and what was true of the old
        one says nothing about the new one."""
        with self._lock:
            self._failures.clear()
            self._held.clear()
            self._claims.clear()
            self._written.clear()

    def _count_failure(self, signal: Signal, *, final: bool = False) -> None:
        now = self.clock()
        with self._lock:
            failures, last = self._failures.pop(signal.signal_id, (0, now))
            if now - last >= self.forget_after:
                failures = 0
            self._failures[signal.signal_id] = (self.max_attempts if final else failures + 1, now)
            while len(self._failures) > _REMEMBERED:
                self._failures.pop(next(iter(self._failures)))

    def _forget_failures(self, signal: Signal) -> None:
        with self._lock:
            self._failures.pop(signal.signal_id, None)

    def _take_held(self, signal: Signal) -> bool:
        """Whether this handler still holds the signal's claim from a try
        whose release failed. Taken by one caller only, and asked of the
        row, not of what is remembered: a release that raised may have
        landed all the same (its commit's answer went with the connection),
        and then the row was free for anybody. So the row is taken again
        where it is free or still carries this handler's own claim, and
        otherwise the claim is somebody else's by now."""
        with self._lock:
            if signal.signal_id not in self._held:
                return False
            mine = self._held.pop(signal.signal_id)
        if mine is None:
            return True     # a claim that left no mark to know it by: taken on trust
        try:
            again = self._retake(signal, mine)
        except Exception:
            with self._lock:
                self._held[signal.signal_id] = mine
            raise
        if not again:
            with self._lock:
                self._written.pop(signal.signal_id, None)
        return again

    def _retake(self, signal: Signal, mine: Any) -> bool:
        """Claim the row again under the same mark, when it is free or
        still carries it. The same mark, so that doing this twice is doing
        it once."""
        with self._engine().begin() as conn:
            row = conn.execute(text(
                "UPDATE spending_signals SET consumed_at = :at "
                "WHERE signal_id = :s AND (consumed_at IS NULL OR consumed_at = :at) RETURNING consumed_at"
            ), {"s": signal.signal_id, "at": mine}).fetchone()
        if row is None:
            return False
        self._mark(signal, row[0])
        return True

    def _mark(self, signal: Signal, at: Any) -> None:
        with self._lock:
            self._claims[signal.signal_id] = at
            while len(self._claims) > _REMEMBERED:
                self._claims.pop(next(iter(self._claims)))

    def _release(self, signal: Signal) -> None:
        """Give the claim back after a failed try. It fails when the
        database is what went away, which is the usual reason the try
        failed: the row then stays claimed, and the claim is remembered as
        this handler's so the next try does not read it as somebody else's
        and answer "replayed" (the signal then had no nudge until a restart
        found it)."""
        with self._lock:
            mine = self._claims.pop(signal.signal_id, None)
        try:
            self._unclaim(signal)
        except Exception:
            with self._lock:
                self._held[signal.signal_id] = mine
                while len(self._held) > _REMEMBERED:
                    self._held.pop(next(iter(self._held)))
            log.warning("could not release the claim on signal %s; it is kept for the next try",
                        signal.signal_id, exc_info=True)

    def _gone(self, signal: Signal) -> bool:
        try:
            return not self._signal_row_exists(signal)
        except Exception:
            return False

    def _engine(self):
        from ..db.engine import get_engine
        return get_engine(self.database_url)

    def _try_claim(self, signal: Signal) -> bool:
        """Compare-and-set on consumed_at: exactly one caller wins the
        signal no matter how many transports or processes deliver it.

        By the row's id, as everything else here is. It went by the key,
        and a key outlives its row: the welcome signal of an account that
        was removed and came back is a new row under the old key, and a
        message of the old row, read late, claimed the new one."""
        eng = self._engine()
        with eng.begin() as conn:
            row = conn.execute(text(
                "UPDATE spending_signals SET consumed_at = now() "
                "WHERE signal_id = :s AND consumed_at IS NULL RETURNING consumed_at"
            ), {"s": signal.signal_id}).fetchone()
        if row is None:
            return False
        self._mark(signal, row[0])
        return True

    def _is_load_customer(self, signal: Signal) -> bool:
        """Whether the signal is about one of the load simulator's users. A
        lookup that fails, or finds no such user, reads as a person: a load
        customer cleared while their signals were still in flight gets a
        nudge like anyone else."""
        from ..services.load_users import LOAD_PREFIX
        try:
            with self._engine().connect() as conn:
                name = conn.execute(text("SELECT username FROM users WHERE user_id = CAST(:u AS UUID)"),
                                    {"u": signal.user_id}).scalar()
        except Exception:
            return False
        return str(name or "").startswith(LOAD_PREFIX)

    def _unclaim(self, signal: Signal) -> None:
        eng = self._engine()
        with eng.begin() as conn:
            conn.execute(text(
                "UPDATE spending_signals SET consumed_at = NULL "
                "WHERE signal_id = :s"
            ), {"s": signal.signal_id})

    def _signal_row_exists(self, signal: Signal) -> bool:
        eng = self._engine()
        with eng.connect() as conn:
            row = conn.execute(text(
                "SELECT 1 FROM spending_signals WHERE signal_id = :s"
            ), {"s": signal.signal_id}).fetchone()
        return row is not None

    def _nudge_of(self, signal: Signal) -> tuple[str, str, str | None] | None:
        """The nudge the signal already has (its id, message and provider),
        or None. Among the user's own nudges, which is where it is."""
        with self._engine().connect() as conn:
            row = conn.execute(text(
                "SELECT nudge_id, message, provider_used FROM coach_nudges "
                "WHERE user_id = :u AND signal_id = :s ORDER BY created_at LIMIT 1"
            ), {"u": signal.user_id, "s": signal.signal_id}).fetchone()
        return None if row is None else (str(row[0]), row[1], row[2])

    def _persist_nudge(self, signal: Signal, nudge: dict[str, Any]) -> str:
        """Store the nudge. The model has been paid for by now, so what can
        pass by itself (a serialization retry, a connection lost before the
        commit) is tried again here, by run_transaction, and not by going
        through the model once more."""
        from ..db.engine import run_transaction
        from ..db.regions import regional_tables_ready
        from ..web.auth import resolve_user_region

        cols = ["signal_id", "user_id", "message", "tool_trace",
                "provider_used", "trace_id"]
        placeholders = [":sig", ":u", ":msg", "CAST(:trace AS JSONB)",
                        ":prov", ":trace_id"]
        params = {
            "sig": signal.signal_id,
            "u": signal.user_id,
            "msg": nudge["message"],
            # The evidence as JSON can write it. It leads with the payload,
            # whose numbers may be none; anything else JSON has no word for
            # is stored as text, never a reason to lose the nudge.
            "trace": json.dumps(_writable(nudge.get("tool_trace") or []), default=str),
            "prov": nudge.get("provider_used"),
            "trace_id": nudge.get("trace_id"),
        }

        if regional_tables_ready(self.database_url):
            user_region = resolve_user_region(signal.user_id, self.database_url)
            if user_region:
                cols.append("crdb_region")
                placeholders.append(":region")
                params["region"] = user_region

        sql = text(f"""
            INSERT INTO coach_nudges ({", ".join(cols)})
            VALUES ({", ".join(placeholders)})
            RETURNING nudge_id
        """)
        # Not idempotent: a commit that may have landed is not sent again.
        row = run_transaction(lambda conn: conn.execute(sql, params).fetchone(),
                              url=self.database_url, idempotent=False)
        return str(row[0])

    def _fallback_nudge(self, signal: Signal, error: str) -> dict[str, Any]:
        """Templated fallback when the LLM provider is unavailable. Keeps
        the user-facing channel alive while ops investigates. It is written
        whatever the payload holds: a figure that is no number or a name
        that is missing is left out, never raised on (a payload typed by
        hand in a demo used to end here in a ValueError, and with the
        provider down there was then no nudge at all)."""
        payload = signal.payload if isinstance(signal.payload, dict) else {}
        if signal.signal_type == SignalType.BUDGET_THRESHOLD:
            used = _number(payload.get("pct_used"))
            percent = _number(used * 100) if used is not None else None
            budget = f"{_name(payload.get('category')) or 'this category'} budget"
            lead = (f"Heads up: you're at {round(percent)}% of your {budget}." if percent is not None
                    else f"Heads up: your {budget} needs a look.")
            msg = f"{lead} (Coach AI is temporarily offline; this is a templated nudge.)"
        elif signal.signal_type == SignalType.ANOMALY:
            merchant = _name(payload.get("merchant")) or "a merchant"
            amount = _number(payload.get("amount"))
            charge = f"${amount:.2f} at {merchant}" if amount is not None else f"at {merchant}"
            msg = (f"Unusual charge detected: {charge}. "
                   "Review and confirm. (Coach AI is offline.)")
        else:
            sub = _name(payload.get("subscription")) or "a subscription"
            msg = (f"A recurring charge changed: {sub}. Review the new amount. "
                   "(Coach AI is offline.)")
        return {"message": msg, "tool_trace": [{"fallback": True,
                                                 "error": error}]}


def _number(value: Any) -> float | None:
    """A payload value as a number, or None when it is none: the pipeline
    sends numbers, a hand-typed row may hold "0.82", "82%" or nothing."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):  # an integer can be too large to be a float
        return None
    return number if math.isfinite(number) else None


def _writable(value: Any) -> Any:
    """A value as JSON can write it. A float that is no number is said in
    words: a row can hold 1e999 (JSONB numbers have no upper end), read
    off the topic that is `inf`, and the database refuses the `Infinity`
    json.dumps makes of it. A value nested deeper than Python walks is
    left as it is: json reads and writes deeper than that, and raising
    here cost the signal three tries, each with its model calls."""
    try:
        return _in_words(value)
    except RecursionError:
        return value


def _in_words(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _in_words(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_in_words(item) for item in value]
    return value


def _name(value: Any) -> str | None:
    """A payload value as a name to print, or None when there is none."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _away(exc: BaseException) -> bool:
    """Whether the database could not be reached or asked for the statement
    again, which says nothing about the signal: a lost or refused
    connection, a node shutting down, a full pool, a serialization retry."""
    from sqlalchemy.exc import DBAPIError
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    from ..db.engine import is_retryable
    if isinstance(exc, DBAPIError):
        return is_retryable(exc, idempotent=True)
    return isinstance(exc, (PoolTimeout, OSError, TimeoutError))


# How many signals' failures are remembered at once. One that fell out of
# the memory gets its tries again, which costs model calls, not correctness.
_REMEMBERED = 1000

# The pauses between tries, in seconds: the last one repeats.
PAUSES: tuple[float, ...] = (1, 2, 5, 10, 30)


# How many failures in a row that the handler did not count are tried again.
_LAST_RESORT = len(PAUSES)


def handle_until_done(handler: Any, signal: Signal, *, pauses: Sequence[float] = PAUSES,
                      sleep_fn: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """`handler.handle(signal)`, tried again after a pause when it raises,
    until the handler has answered or has given up on the signal: then
    what it raised last is raised here.

    The handler counts every failure but one kind, the database being away,
    so that is the only thing waited on without end, a pause of up to 30 s
    between tries. A signal banko raises itself (the welcome nudge) has no
    sender to post it again, nothing sends a Kafka message again, and with
    the database away the next signal would fail the same way. Should a
    failure of another kind ever get past the handler's count, it is tried
    as often as there are pauses and then raised: one Kafka message must
    never hold its consumer for good.

    Trying again in place is what makes a retry a retry. The changefeed
    does turn a released claim into a new message, but so it does the claim
    before it, at once: three tries went by in the time of three model
    calls, with no pause for whatever was wrong to pass."""
    failures = uncounted = 0
    while True:
        try:
            return handler.handle(signal)
        except Exception as e:
            uncounted = 0 if _away(e) else uncounted + 1
            if handler.given_up(signal) or uncounted > _LAST_RESORT:
                raise
            wait = pauses[min(failures, len(pauses) - 1)]
            failures += 1
            log.warning("signal %s failed (%d in a row); trying again in %ss",
                        signal.signal_id, failures, wait, exc_info=failures == 1)
            sleep_fn(wait)


def replay_stranded_signals(handler: SignalHandler, database_url: str,
                            window_minutes: int = 60,
                            uptime_seconds: float | None = None,
                            sleep_fn: Callable[[float], None] = time.sleep) -> int:
    """Recover signals that were claimed but never produced a nudge.

    The claim is taken before the model call, so a process dying mid
    nudge (restart, crash, Ctrl+C on a demo box) leaves the signal
    consumed with nothing to show for it. On boot, take those claims over
    and run them through the handler again. Suppressed types re-suppress
    instantly, so replaying them is free.

    Taken over, not released: the handler works under the claim it found
    (`adopt`). Released first, the row sat unclaimed with no nudge for as
    long as the handler waited (the database away again), and a second
    stop in that wait left a row no later boot looks for.

    Claimed with no nudge is also what a signal looks like while its nudge
    is being written, and the transports are live while this runs. So with
    `uptime_seconds` (how long this process has been up) only claims older
    than the process are taken: one it made itself is in the middle of its
    model call, and releasing it gave the signal a second nudge.

    Each one goes through `handle_until_done`, as a signal from a transport
    does. Asked once, a failure left the row released with no nudge, which
    is nothing the next boot looks for: with the webhook alone, nothing
    brought the signal back.
    """
    from sqlalchemy import text

    from ..db.engine import get_engine
    eng = get_engine(handler.database_url)
    before_this_process = ("" if uptime_seconds is None else
                           "AND s.consumed_at < now() - (CAST(:up AS FLOAT) * INTERVAL '1 second')")
    params: dict[str, Any] = {"mins": window_minutes}
    if uptime_seconds is not None:
        params["up"] = max(0.0, float(uptime_seconds))
    with eng.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT s.signal_id, s.user_id, s.signal_type, s.severity,
                   s.payload, s.idempotency_key, s.consumed_at
            FROM spending_signals s
            LEFT JOIN coach_nudges n ON n.signal_id = s.signal_id
            WHERE s.consumed_at IS NOT NULL
              AND n.nudge_id IS NULL
              AND s.produced_at > now() - (:mins * INTERVAL '1 minute')
              {before_this_process}
        """), params).fetchall()

    replayed = 0
    for row in rows:
        try:
            signal = Signal.from_dict({
                "signal_id": str(row[0]),
                "user_id": str(row[1]),
                "signal_type": row[2],
                "severity": row[3],
                "payload": row[4] if isinstance(row[4], dict) else {},
                "idempotency_key": row[5],
            })
            if handler.passes_over(signal):
                # Nothing is written for it (a load customer's): the claim
                # is given back, or every boot within the hour finds it.
                handler._unclaim(signal)
            else:
                handler.adopt(signal, row[6])
            result = handle_until_done(handler, signal, sleep_fn=sleep_fn)
            log.info("replayed stranded signal %s -> %s",
                     signal.signal_id, result.get("status"))
            replayed += 1
        except Exception:
            log.exception("failed to replay stranded signal %s", row[0])
    return replayed
