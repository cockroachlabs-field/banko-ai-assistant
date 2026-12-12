"""Signal dataclass, signal-type enum, and CRDB changefeed envelope parser.

Pure logic only — no DB, no network. Both the webhook receiver and the
Kafka consumer normalize incoming events into `Signal` before handing them
to `SignalHandler`, so the handler never has to know which transport
produced the event.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class SignalType(str, Enum):
    """The three v1 signal types the pipeline produces and Coach reacts to."""
    BUDGET_THRESHOLD = "budget_threshold"
    ANOMALY = "anomaly"
    RECURRING_DRIFT = "recurring_drift"


class SignalParseError(ValueError):
    """Raised when a payload cannot be normalized into a Signal."""


@dataclass(frozen=True)
class Signal:
    """A normalized spending signal handed to SignalHandler.

    `signal_id` is the canonical correlation ID used in logs, DB rows, and
    OTel span attributes (added in Plan 2-C). `idempotency_key` is what the
    pipeline guarantees is unique per logical event — it's what we dedup on
    at the receiver boundary.
    """
    signal_id: str
    user_id: str
    signal_type: SignalType
    severity: str  # 'info' | 'warn' | 'critical'
    payload: dict[str, Any]
    idempotency_key: str
    produced_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Signal:
        """A signal from one row of spending_signals, as either transport
        delivers it. Anything that is no such row raises SignalParseError and
        nothing else: a value of the wrong kind used to raise TypeError,
        which stopped the Kafka loop and made the webhook answer 500. The
        fields the database would refuse are refused here, before a claim or
        a model call is spent on the row."""
        if not isinstance(d, dict):
            raise SignalParseError(f"a signal is a JSON object, not {type(d).__name__}")
        required = ("signal_id", "user_id", "signal_type", "severity",
                    "payload", "idempotency_key")
        missing = [k for k in required if k not in d]
        if missing:
            raise SignalParseError(f"missing required fields: {missing}")
        ids = {}
        for name in ("signal_id", "user_id"):
            try:
                ids[name] = str(uuid.UUID(d[name]))
            except (ValueError, TypeError, AttributeError) as e:
                raise SignalParseError(f"{name} is not a UUID") from e
        for name in ("severity", "idempotency_key"):
            if not isinstance(d[name], str) or not d[name]:
                raise SignalParseError(f"{name} must be a non-empty string")
            if "\x00" in d[name]:  # no text column takes one, and the claim is a statement on the key
                raise SignalParseError(f"{name} holds a NUL character")
        try:
            signal_type = SignalType(d["signal_type"])
        except (ValueError, TypeError) as e:
            raise SignalParseError(f"unknown signal_type: {d['signal_type']}") from e
        payload = d["payload"] or {}
        # Debezium and some changefeed sinks serialize JSONB columns as JSON
        # strings rather than nested objects.
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (ValueError, RecursionError) as e:  # nested too deep to read is not read either
                raise SignalParseError(f"payload is not valid JSON: {e}") from e
        if not isinstance(payload, dict):
            raise SignalParseError("payload must be a JSON object")
        return cls(
            signal_id=ids["signal_id"],
            user_id=ids["user_id"],
            signal_type=signal_type,
            severity=d["severity"],
            payload=payload,
            idempotency_key=d["idempotency_key"],
        )


def parse_changefeed_envelope(envelope: Any) -> list[Signal]:
    """Parse a CRDB CHANGEFEED webhook envelope into Signals.

    The envelope shape (CRDB 25.4 ENVELOPE 'wrapped' format):
        {"payload": [{"after": {...row...}, "before": {...}, "updated": "ts"}, ...]}

    Deletes (after=None) are skipped — we never react to a signal removal.
    A resolved timestamp ({"resolved": "..."}) holds no rows. Accepts both
    parsed dict and a JSON string (some sinks send the body as a quoted
    string in the value field). Any other shape raises SignalParseError.
    """
    if isinstance(envelope, (str, bytes, bytearray)):
        try:
            envelope = json.loads(envelope)
        except (ValueError, RecursionError) as e:
            raise SignalParseError(f"the envelope is not valid JSON: {e}") from e
    if not isinstance(envelope, dict):
        raise SignalParseError(f"the envelope is a JSON object, not {type(envelope).__name__}")

    rows = envelope.get("payload") or []
    if not isinstance(rows, list):
        raise SignalParseError("the envelope's payload is a list of rows")
    signals: list[Signal] = []
    for row in rows:
        if not isinstance(row, dict):
            raise SignalParseError(f"a row of the envelope is a JSON object, not {type(row).__name__}")
        after = row.get("after")
        if after is None:
            continue
        signals.append(Signal.from_dict(after))
    return signals
