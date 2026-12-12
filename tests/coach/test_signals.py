"""Unit tests for Signal dataclass and CRDB changefeed parser. Pure logic,
no DB, no network."""

import json

import pytest

from banko_ai.coach.signals import (
    Signal,
    SignalParseError,
    SignalType,
    parse_changefeed_envelope,
)


def test_signal_from_dict_minimal():
    sig = Signal.from_dict({
        "signal_id": "11111111-1111-1111-1111-111111111111",
        "user_id": "22222222-2222-2222-2222-222222222222",
        "signal_type": "budget_threshold",
        "severity": "warn",
        "payload": {"category": "dining", "pct_used": 0.82},
        "idempotency_key": "k-1",
    })
    assert sig.signal_type == SignalType.BUDGET_THRESHOLD
    assert sig.severity == "warn"
    assert sig.payload["category"] == "dining"
    assert sig.idempotency_key == "k-1"


def test_signal_from_dict_rejects_unknown_signal_type():
    with pytest.raises(SignalParseError, match="unknown signal_type"):
        Signal.from_dict({
            "signal_id": "11111111-1111-1111-1111-111111111111",
            "user_id": "22222222-2222-2222-2222-222222222222",
            "signal_type": "made_up_type",
            "severity": "warn",
            "payload": {},
            "idempotency_key": "k-2",
        })


def test_signal_from_dict_requires_idempotency_key():
    with pytest.raises(SignalParseError, match="idempotency_key"):
        Signal.from_dict({
            "signal_id": "11111111-1111-1111-1111-111111111111",
            "user_id": "22222222-2222-2222-2222-222222222222",
            "signal_type": "budget_threshold",
            "severity": "warn",
            "payload": {},
        })


def test_parse_changefeed_envelope_insert():
    envelope = {
        "payload": [{
            "after": {
                "signal_id": "33333333-3333-3333-3333-333333333333",
                "user_id": "22222222-2222-2222-2222-222222222222",
                "signal_type": "anomaly",
                "severity": "critical",
                "payload": {"merchant": "Uber", "amount": 850.0,
                            "z_score": 4.2},
                "idempotency_key": "anom-1",
            },
            "updated": "1716355200.0000000000"
        }]
    }
    signals = parse_changefeed_envelope(envelope)
    assert len(signals) == 1
    assert signals[0].signal_type == SignalType.ANOMALY
    assert signals[0].payload["z_score"] == 4.2


def test_parse_changefeed_envelope_delete_is_skipped():
    envelope = {
        "payload": [{
            "after": None,
            "before": {"signal_id": "44444444-4444-4444-4444-444444444444"},
            "updated": "1716355200.0000000000"
        }]
    }
    assert parse_changefeed_envelope(envelope) == []


def test_parse_changefeed_envelope_handles_envelope_as_json_string():
    """CRDB webhook sometimes sends the body as a JSON string in `value`
    rather than parsed JSON. Parser should accept both."""
    inner = {
        "payload": [{
            "after": {
                "signal_id": "55555555-5555-5555-5555-555555555555",
                "user_id": "22222222-2222-2222-2222-222222222222",
                "signal_type": "recurring_drift",
                "severity": "info",
                "payload": {"subscription": "Netflix",
                            "old_amount": 15.99, "new_amount": 22.99},
                "idempotency_key": "drift-1",
            },
            "updated": "1716355200.0000000000"
        }]
    }
    signals = parse_changefeed_envelope(json.dumps(inner))
    assert len(signals) == 1
    assert signals[0].payload["new_amount"] == 22.99


# --- what is no signal ------------------------------------------------------
# Both transports read through these two functions, and both used to fail
# with a TypeError or an AttributeError on a value they did not expect: a
# crash in the Kafka loop, a 500 from the webhook.

_ROW = {
    "signal_id": "11111111-1111-1111-1111-111111111111",
    "user_id": "22222222-2222-2222-2222-222222222222",
    "signal_type": "budget_threshold",
    "severity": "warn",
    "payload": {"category": "dining", "pct_used": 0.82},
    "idempotency_key": "k-1",
}


@pytest.mark.parametrize("value", [None, 5, True, "a string", [], [_ROW], 1.5])
def test_only_an_object_is_a_signal(value):
    with pytest.raises(SignalParseError):
        Signal.from_dict(value)


@pytest.mark.parametrize("field, bad", [("signal_id", "x"), ("signal_id", 1), ("signal_id", None),
                                        ("user_id", "not-a-uuid"), ("user_id", None), ("user_id", ["a"]),
                                        ("severity", None), ("severity", 5), ("severity", ""),
                                        ("idempotency_key", None), ("idempotency_key", ""),
                                        ("idempotency_key", 7), ("signal_type", None), ("signal_type", ["x"]),
                                        ("payload", 5), ("payload", "[1]"), ("payload", "not json"),
                                        # No text column takes a NUL character, and the claim is by the key.
                                        ("idempotency_key", "a\x00b"), ("severity", "wa\x00rn")])
def test_a_field_the_database_would_refuse_is_a_parse_error(field, bad):
    with pytest.raises(SignalParseError):
        Signal.from_dict(_ROW | {field: bad})


def test_the_row_as_debezium_sends_it_is_a_signal():
    # Read off the topic of a real run: payload as a JSON string, the columns
    # banko does not read still there, consumed_at null on the insert.
    sig = Signal.from_dict({
        "signal_id": "11111111-1111-1111-1111-111111111111",
        "user_id": "de9f0825-5e6c-4fd2-8500-005fada82232",
        "signal_type": "budget_threshold", "severity": "warn",
        "payload": "{\"category\":\"dining\",\"pct_used\":0.82}",
        "produced_at": "2026-12-11T20:23:26.58574Z", "consumed_at": None,
        "idempotency_key": "probe:1", "crdb_internal_expiration": "2027-01-10T20:23:26.58574Z",
    })
    assert sig.payload == {"category": "dining", "pct_used": 0.82}
    assert sig.user_id == "de9f0825-5e6c-4fd2-8500-005fada82232"


@pytest.mark.parametrize("envelope", [None, 5, True, [], [{"after": _ROW}], "not json", '"a string"', "[1]",
                                      {"payload": "rows"}, {"payload": {"after": _ROW}}, {"payload": [5]},
                                      {"payload": ["after"]}, {"payload": [{"after": 5}]},
                                      {"payload": [{"after": "x"}]}])
def test_an_envelope_of_the_wrong_shape_is_a_parse_error(envelope):
    with pytest.raises(SignalParseError):
        parse_changefeed_envelope(envelope)


def test_a_resolved_timestamp_holds_no_signals():
    assert parse_changefeed_envelope({"resolved": "1797020591000000000.0000000000"}) == []
    assert parse_changefeed_envelope({"payload": [], "length": 0}) == []
    assert parse_changefeed_envelope({}) == []
