# PIPELINE_CONTRACT.md

The contract between this repo (consumer) and
`viragtripathi/cockroachdb-watsonx-data-pipeline` (producer) for the
Proactive Spending Coach's streaming signals. This file is canonical: it is
derived from the implemented consumer code, with file references so drift is
checkable. If either side needs a change, update this file and coordinate
both repos in the same change window.

Consumer implementation: `banko_ai/coach/signals.py` (parsing),
`banko_ai/web/app.py` `/api/cdc/signals` (webhook receiver),
`banko_ai/coach/kafka_consumer.py` (Kafka transport),
`banko_ai/db/schema.py` (DDL).

## The spending_signals table

The producer writes rows here. Banko also creates this table at app startup
(CREATE IF NOT EXISTS), so either side can boot first.

```sql
CREATE TABLE IF NOT EXISTS spending_signals (
  signal_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id         UUID NOT NULL,
  signal_type     STRING NOT NULL,    -- budget_threshold | anomaly | recurring_drift
  severity        STRING NOT NULL,    -- info | warn | critical
  payload         JSONB NOT NULL,
  produced_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  consumed_at     TIMESTAMPTZ,
  idempotency_key STRING NOT NULL UNIQUE,
  INDEX (user_id, produced_at DESC)
) WITH (ttl_expire_after = '30 days')
```

## The signal row

Both transports normalize to the same object. Required fields, enforced by
`Signal.from_dict`:

| field | type | notes |
|---|---|---|
| signal_id | UUID string | correlation ID across logs, DB rows, traces |
| user_id | UUID string | |
| signal_type | string | one of `budget_threshold`, `anomaly`, `recurring_drift`; anything else is rejected |
| severity | string | `info`, `warn`, or `critical` |
| payload | JSON object | type-specific, see below |
| idempotency_key | string | MUST be deterministic from the signal's content; banko dedups on it. Recommended: `{signal_type}:{user_id}:{period_or_merchant}` |

`produced_at` is optional; the consumer stamps arrival time if absent.

## Payload shapes (v1)

These match the fixtures in `scripts/coach/mock_signals.py`, which are the
forcing function: if the real producer's shapes drift from these, banko's
tests catch it. Amounts are plain decimal numbers, not cents.

budget_threshold:
```json
{"category": "dining", "pct_used": 0.82, "monthly_budget": 400.0,
 "spent_so_far": 328.0, "days_remaining": 9}
```

anomaly:
```json
{"merchant": "Uber", "amount": 850.0, "expected_max": 75.0,
 "z_score": 4.2, "transaction_id": "<uuid>"}
```

recurring_drift:
```json
{"subscription": "Netflix", "old_amount": 15.99, "new_amount": 22.99,
 "pct_change": 0.44, "merchant_id": "<uuid>"}
```

Severity guidance: `info` for a gentle mid-month nudge, `warn` for
needs-attention-this-week (90% of budget, 2-3 sigma anomaly), `critical`
for needs-attention-today (overspend, 4+ sigma, subscription jump over 50%).

## Transport 1: webhook (demo and dev)

```
POST {BANKO_URL}/api/cdc/signals
Content-Type: application/json
X-Banko-Signature: <hex hmac-sha256 of the raw request body>
```

The HMAC secret is shared via the `CDC_WEBHOOK_HMAC_SECRET` env var on both
sides. An unset secret on the banko side rejects everything (fail closed).

The body is a CockroachDB CHANGEFEED wrapped envelope. One or more rows:

```json
{"payload": [
  {"after": { ...signal row as above... }, "updated": "<ts>"}
]}
```

Rows with `"after": null` (deletes) are skipped, and a resolved timestamp
(`{"resolved": "..."}`) is a no-op. Because a raw CRDB webhook sink cannot
sign requests, the producer side owns delivery: either a small sender that
polls `spending_signals` for `consumed_at IS NULL` rows and POSTs signed
envelopes, or any process that can compute the HMAC.

A posted signal whose row is not in the table yet is written there by banko.
One whose row is already there and still has `consumed_at IS NULL` is handed
to the coach as the table holds it, which is what makes the polling sender
and a second post after a failed nudge work. One that is already claimed is
a replay, and so is one the coach passes over: a signal it has given up on
(see below) or one of a load simulator customer. Posting such a row on every
round costs no model call.

Responses:

| status | meaning |
|---|---|
| 202 | accepted; body has `queued_signal_ids` and `replayed_signal_ids` |
| 200 | idempotent no-op (all rows replayed, or envelope had no inserts) |
| 400 | malformed JSON, a body that is not an envelope, or an invalid signal row (ids that are not UUIDs, or a value the database refuses) |
| 401 | missing or wrong signature |
| 503 | `{"error": "warming_up"}`: the app is still creating its schema at boot. `{"error": "unavailable"}`: a signal of the envelope could not be stored, read or handed to the coach (the database was out of reach), and nothing was queued for it. Send the envelope again either way |

Processing is asynchronous; a 202 means queued, not nudged. Redelivery is
safe: claimed signal_ids and idempotency keys are deduped.

A nudge costs two model calls, so the coach rations its tries. The model
is asked once; when its nudge cannot be stored, storing it is tried again
after a pause, three times in all, and then the signal is left alone for an
hour: its row stays unclaimed, with no nudge. A signal the database refuses
is given up on at the first try. While the database is out of reach nothing
is counted and the coach waits for it. The count is by row (`signal_id`),
for both transports together.

A signal gets one nudge. One that has its nudge already is a replay even
when its row says `consumed_at IS NULL` (a claim released by hand, or after
a commit whose answer was lost), and banko claims the row again.

## Transport 2: Kafka (prod)

| | |
|---|---|
| topic | `banko.spending_signals` |
| key | not read by banko. Debezium sends the row's primary key (`{"signal_id": ...}`), which keeps the changes of one signal in order |
| value | the bare signal row JSON, exactly the webhook envelope's `after` object |
| deleted rows | arrive as a message whose value is JSON `null` (Debezium's unwrap) or has no value (a tombstone); both are committed and passed over |
| consumer group | `banko-coach-v1` |
| where a new group starts | at the start of the topic (`auto_offset_reset=earliest`). A group with no committed position reads everything the topic still holds: a row that was handled costs one claim that fails, a row nobody handled gets its nudge (two model calls, however old the row is). A group is without a position on its first start and after the broker dropped its offsets (a week with no consumer, by default). Started at the end, the group missed whatever was on the topic before it had its partition |
| poison messages | anything else that is not a signal row: published to `banko.spending_signals.dlq` with an `error` header, then committed |
| handler failure | the consumer stays on the message and tries again after 1, 2, 5, 10 and then every 30 seconds. After the third failed try the signal goes to the DLQ, once, and the message is committed. While the database is out of reach it waits, and no signal of an outage is lost to the DLQ |
| polling | one record a poll, committed one by one. A commit the broker refuses is logged and the message is read again |
| broker out of reach | banko reads again after 1, 2, 5, 10 and then every 30 seconds and logs one warning line a try. Signals written meanwhile get their nudge when the broker is back |

Enable on the banko side with `COACH_KAFKA_ENABLED=true` and
`KAFKA_BOOTSTRAP_SERVERS=<brokers>`.

The topic carries every change to a row, not only new signals: banko's own
claim (`consumed_at` set) comes back as a message and is answered as a
replay, and rows banko deletes (a removed user, the 30 day TTL) come back
as deletes. A producer never has to filter these out.

Producing via Debezium: the CockroachDB source connector emits Debezium
envelopes, so configure the unwrap and routing transforms to match this
contract:

```
transforms=unwrap,route
transforms.unwrap.type=io.debezium.transforms.ExtractNewRecordState
transforms.route.type=org.apache.kafka.connect.transforms.RegexRouter
transforms.route.regex=.*spending_signals
transforms.route.replacement=banko.spending_signals
```

Reference pipelines: https://github.com/viragtripathi/debezium-cockroachdb-examples

## Rules that keep this working

- The `expenses` table schema is shared between both repos; change it in
  lockstep or not at all.
- Never write to any banko table other than `spending_signals`.
- New signal shapes get a new `signal_type`; never re-version an existing
  one mid-stream.
- Test end to end locally before pushing, on both sides.
