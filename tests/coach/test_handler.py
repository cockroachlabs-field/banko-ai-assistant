"""Unit tests for SignalHandler. Uses an injected StubCoach so the handler
contract is tested without touching the LLM."""

import os

import pytest
from sqlalchemy import create_engine, text

from banko_ai.coach.handler import SignalHandler
from banko_ai.coach.signals import Signal, SignalType
from banko_ai.utils.migration import DatabaseMigration

TEST_USER = "00000000-0000-0000-0000-000000000eee"


@pytest.fixture(scope="module")
def db_url() -> str:
    # Scratch database on purpose: these tests INSERT and DELETE real
    # spending_signals rows, and on the shared database a changefeed
    # (cdc-demo) ships the inserts to Kafka. Consumers then meet events
    # whose parent row was deleted by test cleanup.
    url = os.getenv("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    from sqlalchemy.engine.url import make_url
    scratch = str(make_url(url).set(database="banko_coach_test"))
    assert make_url(scratch).database == "banko_coach_test"
    admin = create_engine(url)
    with admin.connect() as conn:
        # Recreate from clean so a crashed prior run cannot leak rows
        # (fixed idempotency keys collide otherwise).
        conn.execute(text("DROP DATABASE IF EXISTS banko_coach_test CASCADE"))
        conn.execute(text("CREATE DATABASE banko_coach_test"))
        conn.commit()
    DatabaseMigration(database_url=scratch).migrate_to_coach_v1()
    yield scratch
    with admin.connect() as conn:
        conn.execute(text("DROP DATABASE IF EXISTS banko_coach_test CASCADE"))
        conn.commit()
    admin.dispose()


@pytest.fixture(autouse=True)
def _cleanup(db_url):
    eng = create_engine(db_url)
    for table in ("coach_nudges", "spending_signals"):
        try:
            with eng.begin() as conn:
                conn.execute(text(f"DELETE FROM {table} WHERE user_id = :u"),
                             {"u": TEST_USER})
        except Exception:
            pass
    eng.dispose()
    yield


class StubCoach:
    """Records calls; returns a canned nudge result."""
    def __init__(self):
        self.calls = []

    def react(self, signal: Signal) -> dict:
        self.calls.append(signal)
        return {
            "message": f"stub nudge for {signal.signal_type.value}",
            "tool_trace": [{"tool": "get_user_budget"}],
            "provider_used": "stub",
        }


class StubEmitter:
    def __init__(self):
        self.events = []

    def emit(self, event: str, payload: dict, room: str | None = None) -> None:
        self.events.append((event, payload, room))


def _make_signal(db_url: str, idem: str,
                 sig_type: SignalType = SignalType.BUDGET_THRESHOLD,
                 user_id: str = TEST_USER) -> Signal:
    # Inserts into the scratch database, never the shared one: the shared
    # spending_signals table is watched by the cdc-demo changefeed, and
    # test rows here used to leak into Kafka as phantom events.
    eng = create_engine(db_url)
    with eng.begin() as conn:
        row = conn.execute(text("""
            INSERT INTO spending_signals
              (user_id, signal_type, severity, payload, idempotency_key)
            VALUES (:u, :t, 'warn',
                    CAST(:payload AS JSONB), :k)
            RETURNING signal_id
        """), {"u": user_id, "t": sig_type.value, "k": idem,
               "payload": '{"category":"dining","pct_used":0.82}'}).fetchone()
    eng.dispose()
    return Signal(
        signal_id=str(row[0]),
        user_id=user_id,
        signal_type=sig_type,
        severity="warn",
        payload={"category": "dining", "pct_used": 0.82},
        idempotency_key=idem,
    )


def test_handler_invokes_coach_and_persists_nudge(db_url):
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-1")
    result = handler.handle(sig)

    assert result["status"] == "delivered"
    assert len(coach.calls) == 1
    assert coach.calls[0].idempotency_key == "h-1"

    eng = create_engine(db_url)
    with eng.connect() as conn:
        nudges = conn.execute(text(
            "SELECT message, provider_used FROM coach_nudges WHERE user_id = :u"
        ), {"u": TEST_USER}).fetchall()
        consumed = conn.execute(text(
            "SELECT consumed_at FROM spending_signals WHERE signal_id = :s"
        ), {"s": sig.signal_id}).fetchone()
    eng.dispose()

    assert len(nudges) == 1
    assert nudges[0][1] == "stub"
    assert consumed[0] is not None
    assert len(emitter.events) == 1
    assert emitter.events[0][0] == "coach.nudge"


def test_handler_dedups_on_idempotency_key(db_url):
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-dup")
    first = handler.handle(sig)
    second = handler.handle(sig)

    assert first["status"] == "delivered"
    assert second["status"] == "replayed"
    assert len(coach.calls) == 1


def test_handler_skips_suppressed_signal_type(db_url):
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(
        coach=coach, emitter=emitter, database_url=db_url,
        suppressed_types={SignalType.RECURRING_DRIFT},
    )

    sig = _make_signal(db_url, "h-suppress", sig_type=SignalType.RECURRING_DRIFT)
    result = handler.handle(sig)

    assert result["status"] == "suppressed"
    assert coach.calls == []
    assert emitter.events == []


def test_a_load_customer_gets_no_model_written_nudge(db_url):
    """The load simulator's customers are named load-<n>-<hex> and nobody
    reads their nudges. With the pipeline attached to a load run every one of
    their signals would cost two model calls."""
    load_user = "00000000-0000-0000-0000-00000010ad01"
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("UPSERT INTO users (user_id, username, spending_style, demo_user) VALUES "
                          "(:u, 'load-00001-ab12', 'diner', true), (:p, 'h-person', 'diner', true)"),
                     {"u": load_user, "p": TEST_USER})
    try:
        coach, emitter = StubCoach(), StubEmitter()
        handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)
        signal = _make_signal(db_url, "h-load-user", user_id=load_user)
        assert handler.handle(signal)["status"] == "suppressed"
        assert coach.calls == [] and emitter.events == []
        # Left unclaimed. A claimed signal with no nudge is what the boot
        # replay looks for, and every restart would go through each of a load
        # run's signals again.
        from banko_ai.coach.handler import replay_stranded_signals
        assert replay_stranded_signals(handler, db_url) == 0 and coach.calls == []
        with eng.connect() as conn:
            assert conn.execute(text("SELECT consumed_at FROM spending_signals WHERE signal_id = :s"),
                                {"s": signal.signal_id}).scalar() is None
        # A person's signal still reaches the coach.
        assert handler.handle(_make_signal(db_url, "h-person"))["status"] == "delivered"
        assert len(coach.calls) == 1
    finally:
        with eng.begin() as conn:
            conn.execute(text("DELETE FROM coach_nudges WHERE user_id IN (:u, :p)"), {"u": load_user, "p": TEST_USER})
            conn.execute(text("DELETE FROM spending_signals WHERE user_id IN (:u, :p)"), {"u": load_user, "p": TEST_USER})
            conn.execute(text("DELETE FROM users WHERE user_id IN (:u, :p)"), {"u": load_user, "p": TEST_USER})
        eng.dispose()


def test_handler_skips_stale_event_without_llm_call(db_url):
    # A Kafka event whose source row was deleted (test cleanup, TTL,
    # clear-demo-users) must be skipped before the LLM runs; it used to
    # invoke the model and then fail the nudge insert's foreign key.
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-stale")
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"),
                     {"s": sig.signal_id})
    eng.dispose()

    result = handler.handle(sig)

    assert result["status"] == "stale"
    assert coach.calls == []
    assert emitter.events == []


def test_concurrent_delivery_processes_exactly_once(db_url):
    # The same signal arrives on both transports within a second (the
    # webhook claim INSERT flows through the changefeed to Kafka). The
    # claim is a compare-and-set on consumed_at, so the second delivery
    # must skip even though the first has not finished its LLM call:
    # simulate mid-flight by claiming, then delivering again.
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-race")
    assert handler._try_claim(sig) is True       # transport A mid-processing
    second = handler.handle(sig)                 # transport B arrives now

    assert second["status"] == "replayed"
    assert coach.calls == []


def test_failed_persist_releases_the_claim(db_url):
    # A transient failure after the claim must release it, or redelivery
    # would skip the signal forever and the nudge would be lost.
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-unclaim")
    original = handler._persist_nudge
    handler._persist_nudge = lambda s, n: (_ for _ in ()).throw(RuntimeError("db blip"))
    with pytest.raises(RuntimeError):
        handler.handle(sig)
    handler._persist_nudge = original

    retry = handler.handle(sig)
    assert retry["status"] == "delivered"


def test_evidence_always_includes_the_source_signal(db_url):
    # The panel showed a bare [] whenever the planner ran no tools; the
    # signal payload is the grounding and must lead the evidence.
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-evidence")
    handler.handle(sig)

    eng = create_engine(db_url)
    with eng.connect() as conn:
        trace = conn.execute(text(
            "SELECT tool_trace FROM coach_nudges WHERE signal_id = :s"
        ), {"s": sig.signal_id}).scalar()
    eng.dispose()

    assert trace[0]["tool"] == "source_signal"
    assert trace[0]["payload"]["pct_used"] == 0.82
    assert trace[1]["tool"] == "get_user_budget"  # stub's own trace kept


def test_replay_recovers_claimed_signal_with_no_nudge(db_url):
    # A process dying between claim and persist strands the signal:
    # consumed_at set, no nudge row. Boot-time replay must release the
    # claim and produce the nudge.
    from banko_ai.coach.handler import replay_stranded_signals
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)

    sig = _make_signal(db_url, "h-stranded")
    assert handler._try_claim(sig) is True  # claimed, then "process died"

    replayed = replay_stranded_signals(handler, db_url)

    assert replayed == 1
    assert len(coach.calls) == 1
    eng = create_engine(db_url)
    with eng.connect() as conn:
        count = conn.execute(text(
            "SELECT count(*) FROM coach_nudges WHERE signal_id = :s"
        ), {"s": sig.signal_id}).scalar()
    eng.dispose()
    assert count == 1


# --- the nudge written without a model -------------------------------------
# It stands in when the provider is out of reach, so it is the one piece that
# has to work when everything else does not. A payload typed by hand in a
# demo ("pct_used": "82%", "amount": "212.50") used to raise out of it: the
# claim was released, and with the Kafka transport on the signal came back
# through the changefeed and failed the same way, for as long as the
# provider was down.

class DownCoach:
    def react(self, signal: Signal) -> dict:
        raise RuntimeError("the provider is out of reach")


@pytest.mark.parametrize("sig_type, payload", [
    (SignalType.BUDGET_THRESHOLD, {"category": "dining", "pct_used": "82%"}),
    (SignalType.BUDGET_THRESHOLD, {"category": None, "pct_used": None}),
    (SignalType.BUDGET_THRESHOLD, {"pct_used": [0.8]}),
    (SignalType.BUDGET_THRESHOLD, {}),
    (SignalType.ANOMALY, {"merchant": "Blue Bottle", "amount": "212.50"}),
    (SignalType.ANOMALY, {"merchant": None, "amount": "a lot"}),
    (SignalType.ANOMALY, {"amount": None}),
    (SignalType.ANOMALY, {}),
    (SignalType.RECURRING_DRIFT, {"subscription": None}),
    (SignalType.RECURRING_DRIFT, {}),
])
def test_the_fallback_nudge_is_written_whatever_the_payload_holds(db_url, sig_type, payload):
    handler = SignalHandler(coach=DownCoach(), emitter=StubEmitter(), database_url=db_url)
    signal = Signal(signal_id="11111111-1111-1111-1111-111111111111", user_id=TEST_USER, signal_type=sig_type,
                    severity="warn", payload=payload, idempotency_key="h-fallback")
    nudge = handler._fallback_nudge(signal, error="down")
    assert isinstance(nudge["message"], str) and nudge["message"]
    assert "None" not in nudge["message"]


def test_a_number_given_as_text_still_reads_as_the_number():
    handler = SignalHandler(coach=DownCoach(), emitter=StubEmitter(), database_url="postgresql://unused/x")
    budget = Signal(signal_id="1", user_id=TEST_USER, signal_type=SignalType.BUDGET_THRESHOLD, severity="warn",
                    payload={"category": "dining", "pct_used": "0.82"}, idempotency_key="k")
    assert "82% of your dining budget" in handler._fallback_nudge(budget, error="down")["message"]
    charge = Signal(signal_id="1", user_id=TEST_USER, signal_type=SignalType.ANOMALY, severity="warn",
                    payload={"merchant": "Blue Bottle", "amount": "212.5"}, idempotency_key="k")
    assert "$212.50 at Blue Bottle" in handler._fallback_nudge(charge, error="down")["message"]


def test_a_signal_with_a_hand_typed_payload_gets_its_fallback_nudge(db_url):
    emitter = StubEmitter()
    handler = SignalHandler(coach=DownCoach(), emitter=emitter, database_url=db_url)
    eng = create_engine(db_url)
    with eng.begin() as conn:
        row = conn.execute(text("""
            INSERT INTO spending_signals (user_id, signal_type, severity, payload, idempotency_key)
            VALUES (:u, 'anomaly', 'warn', CAST(:p AS JSONB), 'h-typed') RETURNING signal_id
        """), {"u": TEST_USER, "p": '{"merchant": "Blue Bottle", "amount": "a lot"}'}).fetchone()
    eng.dispose()
    signal = Signal(signal_id=str(row[0]), user_id=TEST_USER, signal_type=SignalType.ANOMALY, severity="warn",
                    payload={"merchant": "Blue Bottle", "amount": "a lot"}, idempotency_key="h-typed")
    result = handler.handle(signal)
    assert result["status"] == "delivered"
    assert "Blue Bottle" in emitter.events[0][1]["message"]


# --- the replay at boot ----------------------------------------------------
# It looks for signals that are claimed and have no nudge, which is also what
# a signal looks like while its nudge is being written. The transports are
# live by the time the replay runs (the Kafka consumer is started before
# it, and reads whatever arrived while banko was down), so it released
# claims this very process had just taken and handled those signals again:
# two nudges for one signal, and the model called twice as often.

def test_the_replay_leaves_alone_what_this_process_claimed(db_url):
    from banko_ai.coach.handler import replay_stranded_signals
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-in-flight")
    assert handler._try_claim(sig) is True        # a transport of this process, in the middle of its model call

    # The process has been up for an hour: the claim is younger than it.
    assert replay_stranded_signals(handler, db_url, uptime_seconds=3600) == 0
    assert coach.calls == []
    assert handler._try_claim(sig) is False, "the claim is still held"


def test_the_replay_takes_what_was_claimed_before_this_process_started(db_url):
    from banko_ai.coach.handler import replay_stranded_signals
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    _make_signal(db_url, "h-before-boot")
    eng = create_engine(db_url)
    with eng.begin() as conn:                     # claimed two minutes ago by a process that then died
        conn.execute(text("UPDATE spending_signals SET consumed_at = now() - INTERVAL '2 minutes' "
                          "WHERE idempotency_key = 'h-before-boot'"))
    eng.dispose()

    assert replay_stranded_signals(handler, db_url, uptime_seconds=30) == 1
    assert len(coach.calls) == 1


@pytest.mark.parametrize("payload", [{"pct_used": 10 ** 400}, {"pct_used": "1e307"}, {"pct_used": -1e308},
                                     {"amount": 10 ** 400}, {"amount": "1e999"}])
def test_the_fallback_nudge_is_written_for_a_number_too_large_to_be_one(db_url, payload):
    handler = SignalHandler(coach=DownCoach(), emitter=StubEmitter(), database_url=db_url)
    for sig_type in (SignalType.BUDGET_THRESHOLD, SignalType.ANOMALY):
        signal = Signal(signal_id="11111111-1111-1111-1111-111111111111", user_id=TEST_USER, signal_type=sig_type,
                        severity="warn", payload=payload, idempotency_key="h-huge")
        message = handler._fallback_nudge(signal, error="down")["message"]
        assert isinstance(message, str) and "inf" not in message.lower()


# --- how often a signal is tried -------------------------------------------
# The handler is where both transports and the boot replay meet, so it is
# the one place that can say "this signal has had its tries". Left to the
# transports, a nudge that could not be stored went through the model again
# for every message the changefeed made of the released claim, and again for
# every time a sender posted the row.

def _refuse_to_store(handler: SignalHandler, error: Exception) -> None:
    def refuse(signal, nudge):
        raise error
    handler._persist_nudge = refuse


def _row(db_url: str, signal: Signal) -> tuple[bool, int] | None:
    """Whether the signal's row is claimed, and how many nudges it has; None when the row is gone."""
    eng = create_engine(db_url)
    with eng.connect() as conn:
        row = conn.execute(text(
            "SELECT s.consumed_at IS NOT NULL, (SELECT count(*) FROM coach_nudges AS n WHERE n.signal_id = s.signal_id) "
            "FROM spending_signals AS s WHERE s.signal_id = :s"), {"s": signal.signal_id}).fetchone()
    eng.dispose()
    return None if row is None else (bool(row[0]), int(row[1]))


def test_a_signal_whose_nudge_cannot_be_stored_is_tried_three_times_then_left_alone(db_url):
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-three")
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))
    for attempt in range(3):
        assert not handler.given_up(sig), f"before attempt {attempt + 1}"
        with pytest.raises(RuntimeError):
            handler.handle(sig)
    assert handler.given_up(sig)
    assert handler.handle(sig)["status"] == "given_up"
    assert _row(db_url, sig) == (False, 0), "and no claim: the row is left as it was"


class _Database(Exception):
    """What the driver raises, as SQLAlchemy wraps it."""
    sqlstate = "42703"


def _cannot_store(handler: SignalHandler) -> None:
    from sqlalchemy.exc import ProgrammingError
    _refuse_to_store(handler, ProgrammingError("INSERT INTO coach_nudges", {}, _Database("column does not exist")))


def test_the_model_is_asked_once_however_often_storing_its_nudge_is_tried(db_url):
    """The nudge was written; what failed is storing it. Trying again used
    to go through the model again each time: six calls for a signal whose
    nudge could never be stored, and the same nudge three times over."""
    from sqlalchemy.exc import ProgrammingError
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)
    sig = _make_signal(db_url, "h-once")
    store = handler._persist_nudge
    _cannot_store(handler)
    for _ in range(2):
        with pytest.raises(ProgrammingError):
            handler.handle(sig)
    handler._persist_nudge = store
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 1
    assert emitter.events[0][1]["message"] == "stub nudge for budget_threshold"
    assert _row(db_url, sig) == (True, 1)


def test_a_nudge_that_could_not_be_stored_is_not_kept_past_giving_up(db_url):
    now = [1000.0]
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url, clock=lambda: now[0])
    sig = _make_signal(db_url, "h-not-kept")
    store = handler._persist_nudge
    _cannot_store(handler)
    for _ in range(3):
        with pytest.raises(Exception, match="column does not exist"):
            handler.handle(sig)
    assert handler.given_up(sig) and len(coach.calls) == 1
    handler._persist_nudge = store
    now[0] += 3601                      # an hour on, it is a new try: the model is asked again
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 2


def test_a_failure_that_is_not_the_databases_asks_the_model_again(db_url):
    """A nudge that could not even be handed to the database may be the
    model's doing (no message in it), so the next try asks again."""
    class NoMessageAtFirst(StubCoach):
        def react(self, signal):
            nudge = super().react(signal)
            if len(self.calls) == 1:
                del nudge["message"]
            return nudge
    coach = NoMessageAtFirst()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-no-message")
    with pytest.raises(KeyError):
        handler.handle(sig)
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 2


def test_a_database_that_goes_away_while_the_nudge_is_stored_costs_no_try_and_no_second_model_call(db_url):
    """The claim is taken, the model has answered, and the database is gone
    when the nudge is to be stored: neither storing nor releasing the claim
    works. However long it stays away, the signal is not given up on, and
    when it is back the nudge that was written is the one that is stored."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-away-mid")
    store, release = handler._persist_nudge, handler._unclaim
    gone = OperationalError("INSERT INTO coach_nudges", {}, Exception("connection refused"))
    _refuse_to_store(handler, gone)

    def cannot_release(signal):
        raise gone
    handler._unclaim = cannot_release
    for _ in range(6):
        with pytest.raises(OperationalError):
            handler.handle(sig)
    assert not handler.given_up(sig)
    handler._persist_nudge, handler._unclaim = store, release
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 1
    assert _row(db_url, sig) == (True, 1)


def test_a_nudge_whose_commit_was_never_answered_is_not_stored_twice(db_url):
    """The connection went as the nudge was committed: the database has the
    nudge and the handler has an error. The next try stored the nudge it
    had kept once more, and the signal had two."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    emitter = StubEmitter()
    handler = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)
    sig = _make_signal(db_url, "h-lost-answer")
    store = handler._persist_nudge

    def stored_and_never_answered(signal, nudge):
        store(signal, nudge)
        raise OperationalError("COMMIT", {}, Exception("server closed the connection unexpectedly"))
    handler._persist_nudge = stored_and_never_answered
    with pytest.raises(OperationalError):
        handler.handle(sig)
    handler._persist_nudge = store
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 1
    assert _row(db_url, sig) == (True, 1)
    assert len(emitter.events) == 1, "said once, when it was known to be there"
    assert emitter.events[0][1]["message"] == "stub nudge for budget_threshold"


def test_a_signal_that_has_its_nudge_gets_no_second_one(db_url):
    """A row that is unclaimed and has a nudge: its claim was released after
    a commit that did land, by a process that is gone, or by hand. Whoever
    brings the signal next (the message read again after a restart, a
    sender posting the row) must not buy it another nudge."""
    coach = StubCoach()
    emitter = StubEmitter()
    sig = _make_signal(db_url, "h-has-one")
    assert SignalHandler(coach=coach, emitter=emitter, database_url=db_url).handle(sig)["status"] == "delivered"
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("UPDATE spending_signals SET consumed_at = NULL WHERE signal_id = :s"), {"s": sig.signal_id})
    eng.dispose()
    another = SignalHandler(coach=coach, emitter=emitter, database_url=db_url)   # nothing remembered
    assert another.handle(sig)["status"] == "replayed"
    assert len(coach.calls) == 1, "no model call"
    assert _row(db_url, sig) == (True, 1), "one nudge, and the row is claimed again so nobody asks a third time"
    assert len(emitter.events) == 1


def test_what_the_database_refuses_is_not_tried_again(db_url):
    from sqlalchemy.exc import DataError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-refused")
    _refuse_to_store(handler, DataError("stmt", {}, Exception("a value the database will not take")))
    with pytest.raises(DataError):
        handler.handle(sig)
    assert handler.given_up(sig), "the same row gets the same answer: once is enough"
    assert handler.handle(sig)["status"] == "given_up"
    assert len(coach.calls) == 1


def test_a_signal_deleted_while_its_nudge_was_written_is_stale_and_no_error(db_url):
    """A user removed in the seconds their nudge takes. The nudge cannot be
    stored for a signal that is gone, and that is the end of it."""
    class RemovedMeanwhile(StubCoach):
        def react(self, signal):
            eng = create_engine(db_url)
            with eng.begin() as conn:
                conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"), {"s": signal.signal_id})
            eng.dispose()
            return super().react(signal)

    emitter = StubEmitter()
    handler = SignalHandler(coach=RemovedMeanwhile(), emitter=emitter, database_url=db_url)
    sig = _make_signal(db_url, "h-removed")
    assert handler.handle(sig)["status"] == "stale"
    assert not handler.given_up(sig)
    assert emitter.events == []
    assert _row(db_url, sig) is None


def test_a_signal_given_up_on_gets_new_tries_an_hour_later(db_url):
    now = [1000.0]
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url, clock=lambda: now[0])
    sig = _make_signal(db_url, "h-later")
    store = handler._persist_nudge
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))
    for _ in range(3):
        with pytest.raises(RuntimeError):
            handler.handle(sig)
    handler._persist_nudge = store
    now[0] += 3599
    assert handler.handle(sig)["status"] == "given_up"
    now[0] += 2
    assert handler.handle(sig)["status"] == "delivered"
    assert _row(db_url, sig) == (True, 1)


def test_failures_an_hour_apart_do_not_add_up(db_url):
    now = [1000.0]
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url, clock=lambda: now[0])
    sig = _make_signal(db_url, "h-apart")
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))
    for _ in range(5):
        with pytest.raises(RuntimeError):
            handler.handle(sig)
        now[0] += 3601
    assert not handler.given_up(sig)


def test_a_row_made_again_under_the_same_key_gets_its_own_tries(db_url):
    """The welcome signal's key is the account, and an account removed for
    being idle is made again with the same id on the next visit."""
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    first = _make_signal(db_url, "h-again")
    store = handler._persist_nudge
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))
    for _ in range(3):
        with pytest.raises(RuntimeError):
            handler.handle(first)
    handler._persist_nudge = store
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"), {"s": first.signal_id})
    eng.dispose()
    again = _make_signal(db_url, "h-again")
    assert again.signal_id != first.signal_id
    assert handler.handle(again)["status"] == "delivered"


def test_a_claim_that_could_not_be_released_is_still_this_handlers(db_url):
    """The database goes away between the claim and the nudge: storing fails,
    and so does releasing the claim. The row stays claimed, and the next try
    used to read that as somebody else's claim and answer "replayed": the
    signal had no nudge until a restart found it."""
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-held")
    store, release = handler._persist_nudge, handler._unclaim
    _refuse_to_store(handler, RuntimeError("the database went away"))

    def cannot_release(signal):
        raise ConnectionError("and it is still away")
    handler._unclaim = cannot_release
    with pytest.raises(RuntimeError, match="went away"):    # what failed first is what is reported
        handler.handle(sig)
    assert _row(db_url, sig) == (True, 0)
    handler._persist_nudge, handler._unclaim = store, release
    assert handler.handle(sig)["status"] == "delivered"
    assert _row(db_url, sig) == (True, 1)
    assert handler.handle(sig)["status"] == "replayed", "and from then on it is handled like any other"


def _release_lands_and_is_never_answered(handler: SignalHandler):
    """The nudge cannot be stored, and releasing the claim raises although
    the release landed: its commit's answer was lost with the connection."""
    from sqlalchemy.exc import OperationalError
    store, release = handler._persist_nudge, handler._unclaim
    gone = OperationalError("INSERT INTO coach_nudges", {}, Exception("connection refused"))
    _refuse_to_store(handler, gone)

    def released(signal):
        release(signal)
        raise gone
    handler._unclaim = released
    return store, release


def test_a_claim_whose_release_landed_is_taken_again_before_the_nudge_is_stored(db_url):
    """The handler remembers the claim as its own, and the row is free. It
    stored the nudge on the strength of what it remembered and left the row
    unclaimed beside its nudge, for the next message of it to claim."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-released")
    store, release = _release_lands_and_is_never_answered(handler)
    with pytest.raises(OperationalError):
        handler.handle(sig)
    assert _row(db_url, sig) == (False, 0)
    handler._persist_nudge, handler._unclaim = store, release
    assert handler.handle(sig)["status"] == "delivered"
    assert _row(db_url, sig) == (True, 1)
    assert len(coach.calls) == 1


def test_a_claim_somebody_else_took_meanwhile_is_theirs(db_url):
    """Same, and before the next try another process takes the free row and
    is at its model call. The remembered claim wrote a nudge past it, and
    the other process wrote its own: two for one signal."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-taken")
    store, release = _release_lands_and_is_never_answered(handler)
    with pytest.raises(OperationalError):
        handler.handle(sig)
    other = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    assert other._try_claim(sig)
    handler._persist_nudge, handler._unclaim = store, release
    assert handler.handle(sig)["status"] == "replayed"
    assert _row(db_url, sig) == (True, 0), "their claim stands, and nothing was written past it"
    assert len(coach.calls) == 1
    assert sig.signal_id not in handler._written, "and the nudge it had kept is let go"


def test_a_held_claim_survives_a_database_that_is_still_away_at_the_next_try(db_url):
    """The ordinary outage: storing fails, releasing fails, and the next try
    comes while the database is still away. The claim must still be known
    as this handler's when it is back, or the signal is answered "replayed"
    and has no nudge."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-still-away")
    store, release, retake = handler._persist_nudge, handler._unclaim, handler._retake
    gone = OperationalError("UPDATE spending_signals", {}, Exception("connection refused"))
    _refuse_to_store(handler, gone)

    def away(*args):
        raise gone
    handler._unclaim = away
    with pytest.raises(OperationalError):
        handler.handle(sig)
    handler._retake = away
    for _ in range(3):
        with pytest.raises(OperationalError):
            handler.handle(sig)
    handler._persist_nudge, handler._unclaim, handler._retake = store, release, retake
    assert handler.handle(sig)["status"] == "delivered"
    assert _row(db_url, sig) == (True, 1) and len(coach.calls) == 1


def test_forgetting_lets_go_of_the_claims_held_and_the_nudges_kept(db_url):
    """The database was set up again under the running process. A claim
    this handler could not release and the nudge it kept were about the old
    one: on the new one the row decides, like for anybody."""
    from sqlalchemy.exc import OperationalError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-forget-held")
    store, release = handler._persist_nudge, handler._unclaim
    gone = OperationalError("INSERT INTO coach_nudges", {}, Exception("connection refused"))
    _refuse_to_store(handler, gone)

    def away(signal):
        raise gone
    handler._unclaim = away
    with pytest.raises(OperationalError):
        handler.handle(sig)
    handler._persist_nudge, handler._unclaim = store, release
    handler.forget()
    assert handler.handle(sig)["status"] == "replayed", "the row still says claimed, and that is all there is to go by"
    assert _row(db_url, sig) == (True, 0) and len(coach.calls) == 1


def test_a_try_that_ends_leaves_the_mark_of_whoever_claimed_next(db_url):
    """A try fails and gives its claim back, and before it has returned
    another thread of the process claims the row. The first try took the
    second one's mark with it on its way out, and a claim without its mark
    is one that can only be taken on trust later."""
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-next-claim")
    release = handler._unclaim
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))

    def released_and_claimed_at_once(signal):
        release(signal)
        assert handler._try_claim(signal)
    handler._unclaim = released_and_claimed_at_once
    with pytest.raises(RuntimeError):
        handler.handle(sig)
    assert sig.signal_id in handler._claims


def test_releasing_a_row_that_is_gone_leaves_the_row_made_under_its_key_claimed(db_url):
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    old = _make_signal(db_url, "h-same-key-release")
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"), {"s": old.signal_id})
    eng.dispose()
    new = _make_signal(db_url, "h-same-key-release")
    assert handler._try_claim(new)
    handler._unclaim(old)
    assert _row(db_url, new) == (True, 0)


def test_evidence_a_tool_hands_back_in_a_form_json_has_no_word_for_is_stored_as_text(db_url):
    import datetime
    import json
    from decimal import Decimal

    class Coach(StubCoach):
        def react(self, signal):
            nudge = super().react(signal)
            nudge["tool_trace"] = [{"tool": "get_user_budget", "amount": Decimal("12.50"), "day": datetime.date(2026, 12, 11)}]
            return nudge
    handler = SignalHandler(coach=Coach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-decimal")
    assert handler.handle(sig)["status"] == "delivered"
    eng = create_engine(db_url)
    with eng.connect() as conn:
        trace = conn.execute(text("SELECT tool_trace FROM coach_nudges WHERE signal_id = :s"), {"s": sig.signal_id}).scalar()
    eng.dispose()
    trace = json.loads(trace) if isinstance(trace, str) else trace
    assert trace[1] == {"tool": "get_user_budget", "amount": "12.50", "day": "2026-12-11"}


def test_a_payload_nested_deeper_than_python_likes_is_left_as_it_is():
    """Making the evidence writable walks it. A payload nested a few thousand
    deep parses and goes through the model, and the walk then raised: three
    tries, each with its model calls, for nothing."""
    import json

    from banko_ai.coach.handler import _writable
    deep: list = []
    inner = deep
    for _ in range(5000):
        inner.append([])
        inner = inner[0]
    assert _writable({"payload": deep, "amount": float("inf")}) is not None
    assert json.loads(json.dumps(_writable({"amount": float("inf"), "items": [1.5, float("nan")]}))) == {
        "amount": "inf", "items": [1.5, "nan"]}


def test_the_replay_finishes_a_stranded_signal_without_ever_releasing_it(db_url):
    """The replay released the claim first and then asked the handler. While
    the handler waited (the database away again, say) the row sat there
    unclaimed with no nudge, and a second stop in that wait left a row no
    later boot looks for. The claim it found is the one it works under."""
    from banko_ai.coach.handler import replay_stranded_signals
    before = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-stranded-kept")
    assert before._try_claim(sig)                       # claimed, and then the process stopped
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)

    def never(signal):
        raise AssertionError("the claim was released")
    handler._unclaim = never
    assert replay_stranded_signals(handler, db_url) == 1
    assert _row(db_url, sig) == (True, 1) and len(coach.calls) == 1


def test_a_late_message_for_a_row_that_is_gone_leaves_the_row_made_under_its_key_alone(db_url):
    """An account removed and made again has a new welcome signal under the
    old key. The claim went by the key and everything else by the row's id:
    a message of the old row, read late, claimed the new row, paid for a
    nudge that could not be stored (the old row is gone) and left the new
    row claimed with no nudge."""
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    old = _make_signal(db_url, "h-same-key")
    eng = create_engine(db_url)
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM spending_signals WHERE signal_id = :s"), {"s": old.signal_id})
    eng.dispose()
    new = _make_signal(db_url, "h-same-key")
    assert handler.handle(old)["status"] == "stale"
    assert len(coach.calls) == 0, "no model call for a row that is gone"
    assert _row(db_url, new) == (False, 0)
    assert handler.handle(new)["status"] == "delivered"
    assert _row(db_url, new) == (True, 1)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_a_number_no_json_can_write_does_not_cost_the_signal_its_nudge(db_url, value):
    """A row can hold 1e999: JSONB numbers have no upper end. Read off the
    topic it is a float that JSON has no way to write, the nudge's evidence
    leads with the payload, the database refused it, and the signal was
    given up on at the first try with no nudge at all."""
    import json
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    made = _make_signal(db_url, f"h-number-{value}")
    sig = Signal(signal_id=made.signal_id, user_id=made.user_id, signal_type=made.signal_type, severity="warn",
                 payload={"category": "dining", "pct_used": value}, idempotency_key=made.idempotency_key)
    assert handler.handle(sig)["status"] == "delivered"
    eng = create_engine(db_url)
    with eng.connect() as conn:
        trace = conn.execute(text("SELECT tool_trace FROM coach_nudges WHERE signal_id = :s"), {"s": sig.signal_id}).scalar()
    eng.dispose()
    trace = json.loads(trace) if isinstance(trace, str) else trace
    assert trace[0]["payload"] == {"category": "dining", "pct_used": str(value)}, "said as it was read, in words"


def test_the_replay_tries_again_as_the_transports_do(db_url):
    """The replay releases the claim and asked the handler once. A failure
    left the row unclaimed, and the next boot looks for claimed rows only:
    with the webhook alone, nothing ever brought that signal back."""
    from sqlalchemy.exc import ProgrammingError

    from banko_ai.coach.handler import replay_stranded_signals
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-replay-blip")
    assert handler._try_claim(sig)
    store, failed = handler._persist_nudge, []

    def fails_once(signal, nudge):
        if not failed:
            failed.append(signal.signal_id)
            raise ProgrammingError("INSERT INTO coach_nudges", {}, _Database("not right now"))
        return store(signal, nudge)
    handler._persist_nudge = fails_once
    pauses: list[float] = []
    assert replay_stranded_signals(handler, db_url, sleep_fn=pauses.append) == 1
    assert _row(db_url, sig) == (True, 1)
    assert pauses == [1] and len(coach.calls) == 1


def test_a_failure_before_the_claim_costs_no_try(db_url):
    """Nothing was claimed and no model was called, so there is nothing to
    ration: the database is away, and when it is back the signal is handled."""
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-away")
    claim = handler._try_claim

    def away(signal):
        raise ConnectionError("the database is away")
    handler._try_claim = away
    for _ in range(5):
        with pytest.raises(ConnectionError):
            handler.handle(sig)
    assert not handler.given_up(sig)
    handler._try_claim = claim
    assert handler.handle(sig)["status"] == "delivered"
    assert len(coach.calls) == 1


def test_a_claim_the_database_refuses_is_given_up_at_once(db_url):
    """Nothing about waiting makes the database take a value it refused. A
    consumer that waits on its message for as long as the claim fails must
    never wait on this one."""
    from sqlalchemy.exc import DataError
    coach = StubCoach()
    handler = SignalHandler(coach=coach, emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-claim-refused")

    def refused(signal):
        raise DataError("UPDATE spending_signals", {}, Exception("text fields cannot contain NUL"))
    handler._try_claim = refused
    with pytest.raises(DataError):
        handler.handle(sig)
    assert handler.given_up(sig)
    assert coach.calls == []


def test_a_claim_that_fails_with_the_database_there_is_a_try(db_url):
    """Only a database that is away is waited for without counting. Any other
    failure of the claim is rationed like a failed nudge, or one statement
    that can never work would hold the consumer on its message for good."""
    from sqlalchemy.exc import ProgrammingError
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-claim-broken")

    def broken(signal):
        raise ProgrammingError("UPDATE spending_signals", {}, Exception("column consumed_at does not exist"))
    handler._try_claim = broken
    for _ in range(3):
        assert not handler.given_up(sig)
        with pytest.raises(ProgrammingError):
            handler.handle(sig)
    assert handler.given_up(sig)


@pytest.mark.parametrize("error", ["dropped", "refused", "pool", "serialization"])
def test_a_database_that_is_away_is_waited_for_without_counting(db_url, error):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    class Retry(Exception):
        sqlstate = "40001"

    class Closed(Exception):
        sqlstate = "57P01"
    raised = {"dropped": OperationalError("UPDATE", {}, Closed("server is shutting down")),
              "refused": OperationalError("UPDATE", {}, Exception("connection refused")),
              "pool": PoolTimeout("QueuePool limit reached"),
              "serialization": OperationalError("UPDATE", {}, Retry("restart transaction"))}[error]
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, f"h-away-{error}")

    def away(signal):
        raise raised
    handler._try_claim = away
    for _ in range(5):
        with pytest.raises(type(raised)):
            handler.handle(sig)
    assert not handler.given_up(sig)


def test_forgetting_gives_every_signal_its_tries_back(db_url):
    """A database set up again under the running process starts over, and
    what was given up on in the old one says nothing about the new one."""
    handler = SignalHandler(coach=StubCoach(), emitter=StubEmitter(), database_url=db_url)
    sig = _make_signal(db_url, "h-forget")
    store = handler._persist_nudge
    _refuse_to_store(handler, RuntimeError("the nudge could not be stored"))
    for _ in range(3):
        with pytest.raises(RuntimeError):
            handler.handle(sig)
    handler._persist_nudge = store
    handler.forget()
    assert not handler.given_up(sig)
    assert handler.handle(sig)["status"] == "delivered"


# --- trying again ----------------------------------------------------------

class _Scripted:
    """A handler that does what the script says: an exception is raised, anything else returned."""

    def __init__(self, outcomes, gives_up_after: int | None = None):
        self.outcomes = list(outcomes)
        self.gives_up_after = gives_up_after
        self.calls = 0

    def handle(self, signal):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def given_up(self, signal) -> bool:
        return self.gives_up_after is not None and self.calls >= self.gives_up_after


_ANY = Signal(signal_id="11111111-1111-1111-1111-111111111111", user_id=TEST_USER,
              signal_type=SignalType.ANOMALY, severity="warn", payload={}, idempotency_key="h-any")


def test_a_failure_is_tried_again_after_a_pause():
    from banko_ai.coach.handler import handle_until_done
    pauses: list[float] = []
    handler = _Scripted([RuntimeError("blip"), RuntimeError("blip"), {"status": "delivered"}])
    assert handle_until_done(handler, _ANY, sleep_fn=pauses.append) == {"status": "delivered"}
    assert pauses == [1, 2]


def test_trying_again_stops_when_the_handler_has_given_up():
    from banko_ai.coach.handler import handle_until_done
    pauses: list[float] = []
    handler = _Scripted([RuntimeError("one"), RuntimeError("two"), RuntimeError("three"), {"status": "never"}],
                        gives_up_after=3)
    with pytest.raises(RuntimeError, match="three"):
        handle_until_done(handler, _ANY, sleep_fn=pauses.append)
    assert handler.calls == 3 and pauses == [1, 2]


def test_a_database_that_is_away_is_waited_for_however_long():
    from banko_ai.coach.handler import handle_until_done
    pauses: list[float] = []
    away = [ConnectionError(f"away {n}") for n in range(9)]
    handler = _Scripted([*away, {"status": "delivered"}])
    assert handle_until_done(handler, _ANY, sleep_fn=pauses.append) == {"status": "delivered"}
    assert pauses == [1, 2, 5, 10, 30, 30, 30, 30, 30]


def test_nothing_but_an_absent_database_is_waited_on_for_good():
    """The handler counts every failure that is not the database being away,
    so it gives up and the loop ends. Should a failure ever get past that
    count, the loop still ends: a Kafka consumer waits here, and one message
    must never hold it for good."""
    from banko_ai.coach.handler import handle_until_done
    pauses: list[float] = []
    handler = _Scripted([RuntimeError(f"uncounted {n}") for n in range(20)])     # never says it has given up
    with pytest.raises(RuntimeError, match="uncounted 5"):
        handle_until_done(handler, _ANY, sleep_fn=pauses.append)
    assert pauses == [1, 2, 5, 10, 30]
