"""Tests for /api/cdc/signals webhook receiver. Uses Flask's test client
with the HMAC secret injected via env."""

import hashlib
import hmac
import json
import os

import pytest

from banko_ai.web.app import create_app

SECRET = "test-secret-hmac-do-not-use-in-prod"


@pytest.fixture(autouse=True)
def _clean_test_signals():
    """Remove the hardcoded test signal_id before each test so reruns are
    deterministic. We use a fixed UUID in the envelope (spec verbatim), so
    leftover rows from prior runs would otherwise turn fresh inserts into
    replays."""
    url = os.getenv("DATABASE_URL")
    if not url:
        yield
        return
    try:
        from sqlalchemy import create_engine
        from sqlalchemy import text as _text
        from sqlalchemy.pool import NullPool
        eng = create_engine(url, poolclass=NullPool)
        with eng.begin() as conn:
            conn.execute(_text(
                "DELETE FROM coach_nudges WHERE signal_id = "
                "'00000000-0000-0000-0000-000000000001'"))
            conn.execute(_text(
                "DELETE FROM spending_signals WHERE signal_id = "
                "'00000000-0000-0000-0000-000000000001'"))
        eng.dispose()
    except Exception:
        pass
    yield


@pytest.fixture
def client(monkeypatch):
    from banko_ai.config.settings import reset_config

    monkeypatch.setenv("CDC_WEBHOOK_HMAC_SECRET", SECRET)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-flask-secret")
    reset_config()  # Settings are cached; reset after changing env
    app = create_app()
    app.config["TESTING"] = True
    yield app.test_client()
    app.extensions["banko_warmup_stop"].set()


def _sign(body: bytes) -> str:
    return hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


def _envelope(idempotency_key: str = "wh-1") -> dict:
    return {"payload": [{
        "after": {
            "signal_id": "00000000-0000-0000-0000-000000000001",
            "user_id":   "00000000-0000-0000-0000-000000000aaa",
            "signal_type": "budget_threshold",
            "severity": "warn",
            "payload": {"category": "dining", "pct_used": 0.82},
            "idempotency_key": idempotency_key,
        },
        "updated": "1716355200.0000000000"
    }]}


def test_webhook_rejects_missing_signature(client):
    body = json.dumps(_envelope()).encode()
    resp = client.post("/api/cdc/signals", data=body,
                       content_type="application/json")
    assert resp.status_code == 401


def test_webhook_rejects_bad_signature(client):
    body = json.dumps(_envelope()).encode()
    resp = client.post("/api/cdc/signals", data=body,
                       content_type="application/json",
                       headers={"X-Banko-Signature": "deadbeef"})
    assert resp.status_code == 401


def test_webhook_rejects_malformed_payload(client):
    body = b"{not json"
    resp = client.post("/api/cdc/signals", data=body,
                       content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})
    assert resp.status_code == 400


def test_webhook_accepts_valid_signed_envelope(client):
    body = json.dumps(_envelope("wh-valid")).encode()
    resp = client.post("/api/cdc/signals", data=body,
                       content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body),
                                "X-Idempotency-Key": "wh-valid"})
    assert resp.status_code in (200, 202)
    data = resp.get_json()
    assert data["status"] in ("queued", "delivered")


def test_webhook_returns_replayed_on_duplicate(client):
    body = json.dumps(_envelope("wh-dup")).encode()
    headers = {"X-Banko-Signature": _sign(body),
               "X-Idempotency-Key": "wh-dup"}
    first = client.post("/api/cdc/signals", data=body,
                        content_type="application/json", headers=headers)
    second = client.post("/api/cdc/signals", data=body,
                         content_type="application/json", headers=headers)
    assert first.status_code in (200, 202)
    assert second.status_code == 200
    assert second.get_json()["replayed"] is True


@pytest.mark.parametrize("body", [b"null", b"5", b"true", b"[]", b'"a string"', b'{"payload": "rows"}',
                                  b'{"payload": [5]}', b'{"payload": [{"after": 5}]}',
                                  b'{"payload": [{"after": {"signal_id": "x"}}]}'])
def test_webhook_answers_400_for_a_body_of_the_wrong_shape(client, body):
    # Each of these used to be a 500 with a traceback in the log.
    resp = client.post("/api/cdc/signals", data=body, content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})
    assert resp.status_code == 400, resp.get_data(as_text=True)


def test_webhook_refuses_ids_that_are_no_uuids_before_the_database_sees_them(client):
    envelope = _envelope("wh-bad-id")
    envelope["payload"][0]["after"]["user_id"] = "not-a-uuid"
    body = json.dumps(envelope).encode()
    resp = client.post("/api/cdc/signals", data=body, content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "invalid signal"


def test_webhook_takes_a_resolved_timestamp_as_a_no_op(client):
    body = b'{"resolved": "1797020591000000000.0000000000"}'
    resp = client.post("/api/cdc/signals", data=body, content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "no_op"


# --- a row that is already in the table ------------------------------------
# The contract's sender reads spending_signals for rows nobody has handled
# and posts them, and a signal whose nudge failed is posted again. Both are
# rows the webhook finds already there. It used to answer "replayed" for any
# such row and hand nothing to the coach, so neither ever got a nudge.

_SIGNAL = "00000000-0000-0000-0000-000000000001"
_USER = "00000000-0000-0000-0000-000000000aaa"


def _put_row(key: str, *, handled: bool) -> None:
    from sqlalchemy import text

    from banko_ai.db.engine import get_engine
    with get_engine(os.environ["DATABASE_URL"]).begin() as conn:
        conn.execute(text(
            "INSERT INTO spending_signals (signal_id, user_id, signal_type, severity, payload, idempotency_key, "
            "consumed_at) VALUES (:s, :u, 'budget_threshold', 'warn', '{\"category\": \"dining\", \"pct_used\": 0.82}', "
            ":k, CASE WHEN :h THEN now() END)"), {"s": _SIGNAL, "u": _USER, "k": key, "h": handled})


def _state(key: str) -> tuple[bool, int]:
    """Whether the row is claimed, and how many nudges it has."""
    from sqlalchemy import text

    from banko_ai.db.engine import get_engine
    with get_engine(os.environ["DATABASE_URL"]).connect() as conn:
        row = conn.execute(text(
            "SELECT s.consumed_at IS NOT NULL, (SELECT count(*) FROM coach_nudges AS n WHERE n.signal_id = s.signal_id) "
            "FROM spending_signals AS s WHERE s.idempotency_key = :k"), {"k": key}).fetchone()
    return bool(row[0]), int(row[1])


def _post(client, key: str):
    body = json.dumps(_envelope(key)).encode()
    return client.post("/api/cdc/signals", data=body, content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})


def _nudged(key: str, within: float = 20.0) -> tuple[bool, int]:
    import time
    deadline = time.monotonic() + within
    while time.monotonic() < deadline and _state(key) != (True, 1):
        time.sleep(0.2)
    return _state(key)


def test_a_row_nobody_has_handled_is_handed_to_the_coach(client):
    _put_row("wh-waiting", handled=False)
    resp = _post(client, "wh-waiting")
    assert resp.status_code == 202, resp.get_data(as_text=True)
    assert resp.get_json()["queued_signal_ids"] == [_SIGNAL]
    assert _nudged("wh-waiting") == (True, 1)


def test_a_row_that_was_handled_is_reported_replayed(client):
    _put_row("wh-handled", handled=True)
    resp = _post(client, "wh-handled")
    assert resp.status_code == 200
    assert resp.get_json()["replayed"] is True
    assert _state("wh-handled") == (True, 0), "nothing was handed to the coach"


def test_posting_a_signal_twice_still_gives_one_nudge(client):
    first, second = _post(client, "wh-twice"), _post(client, "wh-twice")
    assert first.status_code == 202
    assert second.status_code == 200 and second.get_json()["replayed"] is True
    assert _nudged("wh-twice") == (True, 1)
    third = _post(client, "wh-twice")
    assert third.status_code == 200 and third.get_json()["replayed"] is True
    assert _state("wh-twice") == (True, 1)


# --- when the signal cannot be stored, or the coach fails on it ------------

class _Coach:
    def __init__(self):
        self.calls = 0

    def react(self, signal):
        self.calls += 1
        return {"message": "a nudge", "tool_trace": [], "provider_used": "stub"}


class _Quiet:
    def emit(self, event, payload, room=None):
        pass


def _own_handler(client, **more):
    """The app's coach handler, replaced by one with a coach that calls no model."""
    from banko_ai.coach.handler import SignalHandler
    handler = SignalHandler(coach=_Coach(), emitter=_Quiet(), database_url=os.environ["DATABASE_URL"], **more)
    client.application._coach_handler = handler
    return handler


def _the_signal(key: str):
    from banko_ai.coach.signals import Signal
    return Signal.from_dict(_envelope(key)["payload"][0]["after"])


def _until(condition, within: float = 15.0) -> bool:
    import time
    deadline = time.monotonic() + within
    while time.monotonic() < deadline and not condition():
        time.sleep(0.1)
    return bool(condition())


def test_a_signal_that_could_not_be_stored_is_answered_503_and_not_dropped(client, monkeypatch):
    """The database is away for the moment the row is written. The webhook
    used to answer 202 all the same and hand the signal to the coach, which
    found no row to claim and dropped it: the sender was told "queued" and
    never sent it again."""
    import threading

    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    from banko_ai.db import regions
    from banko_ai.db.engine import get_engine
    handler = _own_handler(client)
    away = {"on": True}
    real = regions.regional_tables_ready

    def ready(url):
        # Only the request itself (this thread) meets the outage: the coach works on its own.
        if away["on"] and threading.current_thread() is threading.main_thread():
            raise OperationalError("INSERT INTO spending_signals", {}, Exception("connection refused"))
        return real(url)
    monkeypatch.setattr(regions, "regional_tables_ready", ready)

    resp = _post(client, "wh-away")
    assert resp.status_code == 503, resp.get_data(as_text=True)
    assert resp.get_json()["error"] == "unavailable"
    with get_engine(os.environ["DATABASE_URL"]).connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM spending_signals WHERE idempotency_key = 'wh-away'")).scalar() == 0
    assert handler.coach.calls == 0

    away["on"] = False                          # the sender tries again, as it does after any 503
    assert _post(client, "wh-away").status_code == 202
    assert _nudged("wh-away") == (True, 1)


def test_the_coach_tries_again_when_the_database_was_away_for_a_moment(client):
    """A signal banko raises itself (the welcome nudge, the Simulate buttons)
    has no sender to post it again. One failed try used to be the end of it."""
    handler = _own_handler(client)
    claim, failed = handler._try_claim, []

    def away_once(signal):
        if not failed:
            failed.append(signal.signal_id)
            raise ConnectionError("the database is away")
        return claim(signal)
    handler._try_claim = away_once
    assert _post(client, "wh-blip").status_code == 202
    assert _nudged("wh-blip") == (True, 1)
    assert handler.coach.calls == 1


def test_a_signal_the_coach_gave_up_on_is_not_handed_to_it_again(client):
    """A sender that reads the table for rows nobody has handled posts such
    a row on every round. Each post must not be two more model calls."""
    handler = _own_handler(client, max_attempts=1)

    def cannot_store(signal, nudge):
        raise RuntimeError("the nudge could not be stored")
    handler._persist_nudge = cannot_store
    assert _post(client, "wh-stuck").status_code == 202
    signal = _the_signal("wh-stuck")
    assert _until(lambda: handler.given_up(signal))
    assert _until(lambda: _state("wh-stuck") == (False, 0)), "its claim was released"
    again = _post(client, "wh-stuck")
    assert again.status_code == 200 and again.get_json()["replayed"] is True
    assert handler.coach.calls == 1


def test_a_signal_the_database_will_never_take_is_answered_400(client, monkeypatch):
    """503 says "send it again". For a signal the database refuses that would
    be for ever, so it is the sender's 400."""
    from sqlalchemy.exc import DataError

    from banko_ai.db import regions

    def refused(url):
        raise DataError("INSERT INTO spending_signals", {}, Exception("a value the database will not take"))
    monkeypatch.setattr(regions, "regional_tables_ready", refused)
    resp = _post(client, "wh-refused")
    assert resp.status_code == 400, resp.get_data(as_text=True)
    assert resp.get_json()["error"] == "invalid signal"


def test_the_app_has_one_coach_handler_however_many_threads_ask_for_it_first(client, monkeypatch):
    """The handler keeps what it knows about a signal (its tries, a claim it
    could not release), so both transports and the boot replay have to hold
    the same one. They ask for it within the same moment at boot, and each
    used to build its own: seen on the real pipeline as a signal that got
    four tries, one from the replay and three from the Kafka consumer."""
    import threading
    import time

    from banko_ai.coach import agent

    class SlowToBuild(agent.CoachAgent):
        def __init__(self, *args, **kwargs):
            time.sleep(0.05)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(agent, "CoachAgent", SlowToBuild)
    app = client.application
    assert app.extensions["banko_readiness"].wait_for("coach", 120)
    time.sleep(0.5)                 # the boot replay asks for it as it starts
    app._coach_handler = None       # and now nobody has: the next askers all come at once
    get = app.extensions["banko_coach"]["handler"]
    got, start = [], threading.Barrier(8)

    def ask():
        start.wait()
        got.append(get())
    threads = [threading.Thread(target=ask) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(h) for h in got}) == 1


# --- what the webhook must not say "replayed" or "queued" for ---------------

def test_a_row_the_webhook_could_not_read_is_answered_503_not_replayed(client, monkeypatch):
    """The row is there and nobody has handled it, and the read that would
    say so fails. The webhook answered 200 "replayed": a sender that posts
    once took the signal for handled."""
    from sqlalchemy.exc import OperationalError

    import banko_ai.web.app as app_module
    handler = _own_handler(client)
    _put_row("wh-unread", handled=False)
    real, away = app_module.text, {"on": True}

    def text(statement):
        if away["on"] and "consumed_at IS NULL" in statement and statement.lstrip().startswith("SELECT"):
            raise OperationalError(statement, {}, Exception("connection refused"))
        return real(statement)
    monkeypatch.setattr(app_module, "text", text)
    resp = _post(client, "wh-unread")
    assert resp.status_code == 503, resp.get_data(as_text=True)
    assert resp.get_json()["error"] == "unavailable" and resp.headers["Retry-After"] == "5"
    assert handler.coach.calls == 0
    away["on"] = False
    assert _post(client, "wh-unread").status_code == 202
    assert _nudged("wh-unread") == (True, 1)


def test_a_signal_that_could_not_be_handed_on_is_answered_503_and_taken_the_next_time(client, monkeypatch):
    """The task that carries a signal to the coach could not be started. The
    signal was marked as being with the coach before that, and stayed so:
    every later post of it was answered "replayed"."""
    handler = _own_handler(client)
    socketio = client.application.socketio
    start, failed = socketio.start_background_task, []

    def cannot_start(*args, **kwargs):
        if not failed:
            failed.append(args)
            raise RuntimeError("can't start new thread")
        return start(*args, **kwargs)
    monkeypatch.setattr(socketio, "start_background_task", cannot_start)
    resp = _post(client, "wh-not-started")
    assert resp.status_code == 503, resp.get_data(as_text=True)
    assert resp.get_json()["error"] == "unavailable"
    assert _post(client, "wh-not-started").status_code == 202
    assert _nudged("wh-not-started") == (True, 1)
    assert handler.coach.calls == 1


def test_a_load_customers_row_is_not_queued_on_every_round(client, monkeypatch):
    """The coach leaves the load simulator's customers alone before it
    claims anything, so their rows stay unclaimed for good. A sender that
    posts every unclaimed row got "queued" for each of them on every round,
    and a task was started for each to find out it had nothing to do."""
    from sqlalchemy import text

    from banko_ai.db.engine import get_engine
    from banko_ai.services.load_users import LOAD_PREFIX
    handler = _own_handler(client)
    socketio = client.application.socketio
    start, started = socketio.start_background_task, []
    monkeypatch.setattr(socketio, "start_background_task", lambda *a, **k: (started.append(a), start(*a, **k))[1])
    engine = get_engine(os.environ["DATABASE_URL"])
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO users (user_id, username, spending_style) VALUES (:u, :n, 'balanced') "
                          "ON CONFLICT (user_id) DO NOTHING"), {"u": _USER, "n": f"{LOAD_PREFIX}webhook-test"})
    try:
        _put_row("wh-load", handled=False)
        resp = _post(client, "wh-load")
        assert resp.status_code == 200 and resp.get_json()["replayed"] is True, resp.get_data(as_text=True)
        assert started == [] and handler.coach.calls == 0
        assert _state("wh-load") == (False, 0), "left as it was"
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE user_id = :u"), {"u": _USER})


@pytest.mark.parametrize("body", [b'{"payload": ' + b"[" * 100_000 + b"]" * 100_000 + b"}",
                                  json.dumps({"payload": [{"after": {
                                      "signal_id": "00000000-0000-0000-0000-000000000001",
                                      "user_id": "00000000-0000-0000-0000-000000000aaa",
                                      "signal_type": "budget_threshold", "severity": "warn",
                                      "payload": "[" * 100_000 + "]" * 100_000,
                                      "idempotency_key": "wh-deep"}}]}).encode()],
                         ids=["the envelope", "a payload given as text"])
def test_webhook_answers_400_for_json_nested_too_deep_to_read(client, body):
    resp = client.post("/api/cdc/signals", data=body, content_type="application/json",
                       headers={"X-Banko-Signature": _sign(body)})
    assert resp.status_code == 400, resp.status_code


def test_a_row_in_the_table_that_is_no_signal_does_not_make_every_post_a_503(client):
    """A row somebody edited by hand: nobody has handled it, and it is no
    signal the coach can read. A read that fails is a 503, "send it again",
    and so was this, for ever, with every signal behind it in the envelope
    never reached. There is nothing to hand to the coach, which is what
    "replayed" says."""
    from sqlalchemy import text

    from banko_ai.db.engine import get_engine
    _own_handler(client)
    with get_engine(os.environ["DATABASE_URL"]).begin() as conn:
        conn.execute(text(
            "INSERT INTO spending_signals (signal_id, user_id, signal_type, severity, payload, idempotency_key) "
            "VALUES (:s, :u, 'a_kind_nobody_knows', 'warn', '{}', 'wh-no-signal')"), {"s": _SIGNAL, "u": _USER})
    resp = _post(client, "wh-no-signal")
    assert resp.status_code == 200 and resp.get_json()["replayed"] is True, resp.get_data(as_text=True)
    assert _state("wh-no-signal") == (False, 0)
