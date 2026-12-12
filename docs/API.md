# Banko AI Assistant API Documentation

## Core Endpoints

### Health & Status

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check (DB + AI provider status). `components` holds each warm-up step and its state; `display` and `actual` show the provider on screen and the one really serving. `?refresh=1` re-tests the provider now |
| `/api/health/live` | GET | Liveness: `{"status": "alive"}` as soon as the server listens, even during warm-up |
| `/api/health/ready` | GET | Readiness: 200 once the schema and the demo personas are ready, 503 with their current state before that |
| `/api/ai-providers` | GET | List available AI providers |
| `/api/models` | GET | List available models for current provider |
| `/api/models` | POST | Switch to a different model |
| `/cache-stats` | GET | Cache performance metrics |

### Search & RAG

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search` | POST | Vector search expenses (SQL-based) |
| `/api/rag` | POST | RAG-based Q&A with AI insights |

### Receipt & Agent Workflows

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/upload-receipt` | POST | Upload receipt image/PDF for agent processing |

### Spending Coach (streaming signals)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/cdc/signals` | POST | CDC webhook receiver. Body is a CockroachDB changefeed wrapped envelope; requires an `X-Banko-Signature` header (hex HMAC-SHA256 of the raw body with `CDC_WEBHOOK_HMAC_SECRET`). Returns 202 with queued and replayed signal ids, 200 when every signal was a replay or the envelope held none, 400 for a body that is not an envelope or a row that is not a signal, and 503 (`unavailable`) when a signal could not be stored or handed to the coach: send the envelope again |
| `/api/coach/nudges` | GET | Recent nudges for the current persona (`?limit=N`) |
| `/api/coach/nudges/<nudge_id>` | GET | One nudge with its tool trace (the evidence panel) |
| `/api/coach/chat` | POST | Conversational coach; JSON body `{"message": ..., "nudge_id": ...}`, where `nudge_id` (optional) is the nudge the question follows up on. It answers for the signed-in user, or the default persona without a session |
| `/health/coach` | GET | Coach subsystem health: DB reachability, webhook secret, Kafka flag, last nudge time |

The same signals can arrive over Kafka instead of the webhook: set
`COACH_KAFKA_ENABLED=true` and `KAFKA_BOOTSTRAP_SERVERS`, topic
`banko.spending_signals`. See PIPELINE_CONTRACT.md for the full contract.

### Spending Summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/user-summary` | GET | Spending summary for the current persona |

### Data Management

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/cache-cleanup` | POST | Clear expired cache entries |
| `/data-generator` | GET | Redirects to the demo data section of Settings |

### Web Interface

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main web interface |

## API v1

`/api/v1` is the JSON API over the banking data: accounts, the ledger,
budgets, goals and transfers. Every route answers for the signed-in persona.
With no session (curl, the pipeline) it answers for the persona that
`COACH_DEFAULT_USER_ID` points at, which is maya out of the box. Like every
`/api/` path, it returns 503 `{"error": "warming_up"}` until the schema and
the personas are ready.

### Conventions

- Money is a JSON number rounded to cents and signed from your side: cash
  balances are positive, credit card balances are negative, and net worth is
  the sum of the balances.
- Dates and timestamps are ISO 8601 strings.
- Money moves (`/transfers`, `/goals/<id>/contribute`) need an
  `idempotency_key` of at most 128 characters. Send the same request twice
  and the second answer is `replay` with the same `transfer_id`; nothing
  moves twice.
- Errors:
  - 409 `{"error": "insufficient_funds"}` when the source account can't
    cover it;
  - 409 `{"error": "key_conflict"}` when an `idempotency_key` you already
    used comes back with a different amount, account pair or kind;
  - 404 `{"error": "not_found"}` for anything outside your data, including
    ids that aren't UUIDs and other users' accounts;
  - 400 with a readable `error` for bad input, such as an amount like
    `12.345`, a month like `2026-13` or a body that isn't a JSON object.
- Admin jobs return 202 right away and run in the background. There is no
  admin check on them; this is a demo.

### Routes

| Method | Path | Purpose | Success | Errors |
|--------|------|---------|---------|--------|
| GET | `/api/v1/me` | The current persona: name, avatar color, spending style, home region and seeding progress, and `regions`: where the account can live (empty on a database with one region) | 200 | 404 |
| POST | `/api/v1/me/home-region` | Move the signed-in account to another region of the database, `{"region": "us-west-2"}`: its rows go along. Answers `{"home_region": ..., "rows": <rows moved>}`. Not for a persona | 200 | 400, 403, 409 |
| GET | `/api/v1/me/settings` | The assistant settings a person may set for themselves (how the answer cache matches questions, purchases per search page, memory), each with its label, help, range or choices, the `value` in effect, the deployment's `default` and whether it was `changed`. They belong to the signed-in person, whichever account is on screen | 200 | |
| POST | `/api/v1/me/settings` | Make `{"values": {"cache_match": "similar", "search_page_size": 5}}` the person's settings, all of them: a setting left out follows the deployment again, so `{"values": {}}` resets everything. Answers like the GET. A value that does not fit is refused with `{"error": "<a sentence>", "key": "<setting>"}` and nothing is saved | 200 | 400, 404 |
| GET | `/api/v1/ai` | Provider, name, model, icon and model list as shown on screen (follows `AI_DISPLAY_PROVIDER`) | 200 | |
| POST | `/api/v1/ai/model` | Switch model, `{"model": "..."}`; the same switch as `POST /api/models` | 200 | 400, 500 |
| GET | `/api/v1/dashboard` | Net worth and its history, spending pace, budgets, bills due in the next 14 days, six recent transactions, latest coach insight | 200 | |
| GET | `/api/v1/accounts` | Accounts grouped into cash and credit, with totals, net worth and card utilization | 200 | |
| GET | `/api/v1/accounts/<id>` | One account | 200 | 404 |
| GET | `/api/v1/accounts/<id>/statements` | No `month`: the months that have a statement. `?month=YYYY-MM`: opening, credits, charges, closing and entries. Add `&format=csv` for a download | 200 | 400, 404 |
| GET | `/api/v1/accounts/history` | Your net worth at the end of each month, `items` of `{"month": "2026-10", "net_worth": ...}`; `?months=` 1 to 24 (default 12) | 200 | 400 |
| GET | `/api/v1/categories` | Full category tree with labels, icons, and colors | 200 | |
| GET | `/api/v1/transactions` | Newest first, keyset paged: `limit` (1 to 200, default 50), `cursor` (from `next_cursor`), `category`, `account`, `kind`, `from`, `to` (years 1900 to 2999), `min`, `max`. With `q`, a semantic search instead, ranked by vector distance (`limit` default 20, `cursor` from `next_cursor`, plus `category`, `from`, `to`). Every page of one search comes from the same 100 nearest purchases, so `next_cursor` is null after the last of them | 200 | 400 |
| GET | `/api/v1/transactions/<id>` | One transaction, by ledger entry id or expense id; includes `receipt` (the document that sourced it, if any) and `checks` (fraud and budget agent decisions) | 200 | 404 |
| PATCH | `/api/v1/transactions/<id>` | Recategorize one of your purchases, `{"category": "Groceries"}` (a catalog category label, in any case), and get the updated transaction back. Income and transfers have no category, so they answer 404 | 200 | 400, 404 |
| GET | `/api/v1/cashflow` | Income, spending, net and savings rate per month, plus totals by category and merchant; `?months=` 1 to 24 (default 6) | 200 | 400 |
| GET | `/api/v1/budgets` | This month's budgets with spending against each | 200 | |
| PUT | `/api/v1/budgets` | Set one budget, `{"category": "groceries", "amount": "425"}`; `0` removes it | 200 | 400 |
| GET | `/api/v1/recurring` | Recurring bills and subscriptions found in the history | 200 | |
| GET | `/api/v1/goals` | Savings goals with progress and projected finish | 200 | |
| POST | `/api/v1/goals/<id>/contribute` | Move money into a goal, `{"from_account", "amount", "idempotency_key"}` | 201, 200 replay | 400, 404, 409 |
| POST | `/api/v1/transfers` | Move money between two of your accounts, `{"from_account", "to_account", "amount", "idempotency_key"}`; `"kind": "card_payment"` pays a card | 201, 200 replay | 400, 404, 409 |
| GET | `/api/v1/agents/activity` | Your receipts, coach nudges and assistant proposals, plus agent decisions about you (fraud checks on your purchases, budget checks that name you), newest first, each with a stable `id`. `confidence` is set only when an agent recorded one; on fraud checks it is the fraud score | 200 | |
| GET | `/api/v1/agents/stats` | `agents`: one row per agent type and region with its latest heartbeat, `active` when it beat in the last 10 minutes. `today`: how many of your activity items each agent has today (UTC) | 200 | |
| GET | `/api/v1/coach/nudges` | Your 50 latest nudges, newest first, each with its signal type and severity | 200 | |
| GET | `/api/v1/coach/nudges/<id>` | One nudge with the signal's payload and the coach agent's tool trace | 200 | 404 |
| POST | `/api/v1/coach/simulate` | Send a simulated pipeline signal built from your own data, `{"signal_type": "budget_threshold"}` (or `anomaly`, `recurring_drift`). It goes through the same queue as the CDC webhook, so the real coach agent answers it. 409 with a plain reason when your data can't support that signal, such as no budget at 80% of its limit or more, or no bill whose price went up | 202 | 400, 409 |
| POST | `/api/v1/admin/reset` | Delete and reseed one persona, `{"persona": "maya"}`, or all of them, `{"all": true, "confirm": "all users"}` | 202 | 400, 404 |
| POST | `/api/v1/admin/seed` | Create and seed generated demo users, `{"users": 1-200, "months": 1-24}` | 202 | 400 |

A reset holds the same per-user lease as seeding. If a seed of that persona
is still running, the reset waits up to 30 seconds for it and tries again.
If the lease is still taken, it skips that persona without deleting anything,
and the server log says so. One persona failing doesn't stop the others.

#### Platform (load simulator, cluster, chaos)

Every `/api/v1/platform` route needs a signed-in session (401 without one).
The writes also need a JSON body (400 otherwise) and `PLATFORM_CONTROLS` on
(403 otherwise). Errors carry a plain sentence in `error` and a `code`
beside it (`bad_request`, `busy`, `read_only`, `sign_in`, `not_configured`,
`unavailable`, `refused`, `needs_confirm`).

| Method | Path | Purpose | Success | Errors |
|--------|------|---------|---------|--------|
| GET | `/api/v1/platform/live?since=<event id>` | From memory only, never the database: the simulator's `load` status (`state` idle, preparing, running or stopping; `config`; `elapsed_s`; `users_ready`; `error`; `serving`, the regions that served each home region's sampled read), `summary` of the last 10 complete seconds (`ops_s`, `errors_s`, `ok`, `errors`, `declined`, `dropped`, client `retries`, `p50`, `p95`, `p99` in ms, `error_classes`: a SQLSTATE, `connection`, `timeout`, or `ambiguous` for a commit lost in flight that may have landed), the same per operation (`ops`) and per home region (`regions`), `series` per second for 5 minutes (`t`, `ops`, `errors`, `dropped`, `p50`, `p95`, `p99`), `http` request timings, `db` retry and failure rates, `events` newer than `since` (with `epoch`, the `events_epoch` it came from: a cursor from before an app restart starts over), `events_epoch`, and `controls` (`load`, `chaos`, the load `defaults` and `limits`) | 200 | 401 |
| GET | `/api/v1/platform/cluster` | `topology` (`source` chaos, status_api or sql; `regions`; `nodes` with region, zone, `live`, status, replicas, leases), the chaos plane's state when one is configured (`chaos`), `leases` per region, `as_of` and `stale` | 200 | 401 |
| GET | `/api/v1/platform/data` | `users` per home region (personas, load and other users), `residency` (each table's locality and RLS, whether `users` is GLOBAL, RLS status), `vectors` (count, customers with vectors, index), `cdc` (changefeed jobs, signals and nudges per minute), the latest `integrity` report, `as_of` and `stale` | 200 | 401 |
| POST | `/api/v1/platform/load` | `{"action": "start"}` with any of `profile` (balanced, payments, browsing, search or custom with `weights`), `users`, `rate`, `workers`, `duration_s` (0 or none runs until stopped), `ramp_s`; `{"action": "apply", ...}` changes a running load; `{"action": "stop"}` | 202 start, 200 | 400, 409 busy |
| POST | `/api/v1/platform/load/users` | `{"action": "prepare", "count": N}` creates load customers up to N; `{"action": "clear"}` removes them and every row they own (409 while load runs) | 200 | 400, 409 |
| POST | `/api/v1/platform/chaos` | `{"action", "kind", "value", "confirm"}` for the chaos control plane (actions crash, outage, stop, start, partition, heal, brownout, isolate, recover; kinds node, zone, region, all). 409 `needs_confirm` carries the plane's warning that data would become unavailable; send again with `"confirm": true` | 200 | 400, 404 not configured, 409, 502, 503 |
| POST | `/api/v1/platform/chaos/latency` | `{"setting": "off"}` or `"realistic"` | 200 | 400, 404, 502, 503 |
| POST | `/api/v1/platform/integrity/check` | Check money integrity now; returns the report (`ok`, `drift`, `accounts`, `checked_at`, `follower_reads`, `skipped`) | 200 | 401 |

`/cluster` and `/data` answer from snapshots that a background refresh keeps
fresh while someone asks (every 2 s and every 30 s), so a slow source makes
a section `stale` instead of a request slow. Node facts come from the chaos
control plane when `CHAOS_CONTROL_URL` is set, else from CockroachDB's HTTP
API (`CRDB_ADMIN_URL`, or `http://<database host>:8080` on an insecure
cluster when that console's nodes have this cluster's regions), else from
SQL, which knows regions and replica holders but not liveness: CockroachDB
v26 restricts `crdb_internal`.

#### Session and real-time updates

Every `/api/v1` response includes an `X-Banko-User` header with the persona
id that answered it (the signed-in user, or the default persona when there's
no session). The UI checks this on every response and redirects to `/login`
when it differs from the signed-in persona, which is how expired sessions are
detected.

With `IAP_AUDIENCE` set (a deployment behind Google's Identity-Aware Proxy), identity comes only from the signed
`x-goog-iap-jwt-assertion` header: its signature is checked against Google's keys, along with its issuer, audience and
expiry. The Google account it names decides the Banko account, made on the first visit, and
`x-goog-authenticated-user-email` is never read. `/login` and `/signup` ignore a posted username. `POST /view-as` with
`who=<persona username>` puts one of the personas on screen, and `who=me` goes back to your own account; `/login` is
the page that offers both.

In this mode no request is answered for the default persona. Without a valid assertion `/api/` answers `401`
`{"error": "not_signed_in"}` and a page goes to `/login`, which says that sign-in comes from the Google account. When
the account cannot be read (the database is away) the answer is `503` `{"error": "unavailable"}` and nobody is signed
out. Neither carries `X-Banko-User`. A request that changes something has to come from Banko's own pages: one whose
`Sec-Fetch-Site` (or, without it, `Origin`) names another site gets `403`. Clients that send neither header, such as
curl, are not affected. Every response carries `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors
'none'`: Banko cannot be put in a frame on another site in this mode. Health checks, static files and the signed CDC webhook need no assertion, and the 1.x
`/api/agents/*` feed is not served.

Socket.IO events about one user go only to that user's browsers: on connect
the page sends `coach.join`, which joins the room of the signed-in user (from
the session, never from the client).
- `seeding`: `{"user_id": "00000000-0000-0000-0000-0000000000a1", "state": "running", "done": 2000, "total": 5000}`. Sent while a user's history is being written. `state` is `running`, `done` or `failed`. Every page shows the progress while it runs; when it is done the dashboard reloads its figures and the other pages offer a Refresh. Seeds and resets started from Settings report to the person who started them.
- `agent_activity`: one step of an agent's work for you, such as a receipt step, a fraud or budget check, or an assistant turn: `{"agent_type": "fraud", "status": "completed", "message": "...", "region": "us-east-1", "user_id": "...", "timestamp": "2026-10-13T20:15:00+00:00"}`. Timestamps are UTC.
- `coach.nudge`: a new nudge from the coach agent.

`agent_decision` goes to every browser, so it carries nothing about a user:
only the agent type, region, decision type and time, which the Agents page
refreshes on.

#### Assistant (threads, memories, actions, receipts)

Threads hold conversations; each turn streams Server-Sent Events (SSE). Receipts also stream. Memories persist facts the assistant learns, and actions are proposed changes that wait for confirmation.

| Method | Path | Purpose | Success | Errors |
|--------|------|---------|---------|--------|
| GET | `/api/v1/assistant/threads` | List your threads, newest first | 200 | |
| POST | `/api/v1/assistant/threads` | Create a thread, `{"title": "...", "context": {"kind": "nudge|transaction", "id": "<uuid>"}}` (both fields optional) | 201 | 400 |
| GET | `/api/v1/assistant/threads/<thread_id>` | One thread with its messages and active receipt. Assistant messages this server answered carry the `meta` of their `answer` event (trace, plan, tokens); the server keeps the last 300 in memory, so after a restart older answers come back without it | 200 | 404 |
| PATCH | `/api/v1/assistant/threads/<thread_id>` | Rename a thread, `{"title": "..."}` | 200 | 404 |
| DELETE | `/api/v1/assistant/threads/<thread_id>` | Delete a thread and its checkpoints | 204 | 404 |
| POST | `/api/v1/assistant/threads/<thread_id>/messages` | Ask a question, `{"message": "...", "language": "es-ES"}` (language optional); streams SSE | SSE | 404, 400 |
| POST | `/api/v1/actions/<action_id>/confirm` | Confirm a proposed action | 200 | 404, 400 |
| POST | `/api/v1/actions/<action_id>/cancel` | Cancel a proposed action | 200 | 404 |
| GET | `/api/v1/memories` | List your memories | 200 | |
| DELETE | `/api/v1/memories/<memory_id>` | Delete a memory | 204 | 404 |
| POST | `/api/v1/receipts` | Upload a receipt, multipart `receipt` file plus optional `thread_id` form field; streams SSE | SSE | 404, 400 |
| GET | `/api/v1/receipts/<id>/thumbnail` | The receipt image as a JPEG, at most 512 px on its longer side. 404 when there is none, as for a PDF | 200 | 404 |

**SSE events from POST `/api/v1/assistant/threads/<thread_id>/messages`:**

- `step`: `{"label": "Aggregation SQL", "detail": "$922.23 across 16 transactions (Restaurant), computed by CockroachDB", "ms": 23.6, "status": "success", "key": "sql"}`. One per piece of work that ran (memory recall, intent routing, region pruning, SQL, caches, planner calls, tools, EXPLAIN ANALYZE, the model's answer). `status` is `info`, `success`, `hit`, `miss` or `warning`; `ms` is a number, or null when the step was not timed. A long phase also sends a step with `status` `running` and a `key` when it starts, for example `{"key": "planner:1", "label": "Planning the steps", "status": "running", "detail": "", "ms": null}`; the step that ends it carries the same `key`. Running steps are never part of `meta.trace`.
- `token`: `{"text": "partial answer text"}`. Tokens arrive while the answer is written. The `answer` event carries the final text, so replace what you streamed with it.
- `citation`: `{"expense_id": "...", "merchant": "Blue Bottle", "amount": 13.58, "date": "2026-10-11"}`, one per purchase the answer cites. Amounts are positive.
- `proposal`: `{"action_id": "<uuid>", "kind": "budget", "summary": "Set your Groceries budget to $450.00 a month", "status": "pending"}`. `kind` is `budget` or `recategorize`. Nothing changes until `POST /api/v1/actions/<action_id>/confirm`, and the answer of a proposal turn ends with "Waiting for your confirmation: <summary>."
- `answer`: `{"answer": "full answer", "citations": [...], "proposals": [...], "cached": false, "route": "aggregate", "meta": {"region": "us-east-1", "db_ms": 23, "trace": [...], "explain": "...", "tokens": {"input": 2600, "output": 350, "estimated": false, "saved": 0}, "model_calls": 3, "answer_ms": 18234, "cached": false}}`. It goes out as soon as the answer is written; the thread's bookkeeping finishes after it, and `done` closes the stream. `route` is `aggregate`, `visits`, `receipt`, `remember`, `forget`, `offtopic`, `plan` or `more`. The only markers left in `answer` are `[txn:<expense_id>]` for the purchases in `citations`. `meta.trace` is the full step-by-step breakdown of how the answer was built (caches, SQL, model, tools), ending with the model step (persona, model, calls and tokens) and "Time to answer". `meta.tokens` counts what the model spent this turn, as the provider reported it, or estimated from the text when it reported nothing (`estimated` is then true), and `saved` is what a cache hit stood in for, estimated. A cached answer that was written for other words than the ones just asked says so in `meta.cache`: `{"question": "...", "match": "similar", "similarity": 0.9}` for a similar question, which only someone who chose similar matching gets; the same question again has no `meta.cache`. A spending category or one of the user's merchants asked for alone or as its purchases ("coffee", "my coffee expenses", "starbucks purchases") is read from SQL: `route` is `aggregate` (a category) or `visits` (a merchant), and `meta.model_calls` is 0 in English. Its card is kept under what was asked for and the state of the user's money, so asked again, in the same words or others, in the same conversation or another, `cached` is true, nothing is read from the purchases, and `meta.cache` is `{"question": "...", "match": "words"}` when the words differ. A cached card has no `meta.explain`, because no statement ran, and keeps its `meta.search`. `meta.model_calls` and `meta.answer_ms` are the model calls and the time to answer. What a model wrote is read before it is sent: `meta.figures` is `{"read": 12, "left_out": []}` when it held figures, and each sentence that was not sent because a figure in it is in nothing the model was given is listed as `{"text": "...", "figures": ["$950"]}`; the answer then ends with a line that says a sentence was left out, and it is not cached. On aggregation, visits and planner answers, `meta` also holds the region that served the query (null on a single-region cluster) and the database time in ms, and `meta.explain` is the EXPLAIN ANALYZE output of the query that ran, up to 60,000 characters, or null when the database could not return the plan (the answer still goes out, and the trace marks the step `warning`); `meta.explain_cut` is true when a longer plan was shortened. When the answer ran a semantic search with more matches after the page it was written from, `meta.search` names that search, `{"q": "coffee", "category": null, "from": null, "to": null, "next": "b3wxMA==", "size": 10}`, and Show more under the answer pages it through `/api/v1/transactions`, `size` purchases at a time (the asker's own page size). A category's card names its list the same way, with no words to search by: `{"q": "", "category": "Coffee", "from": null, "to": null, "next": "...", "size": 10}`, which the same endpoint lists as the Transactions page does. A `more` answer, for a typed "show more" or "next 10", pages the previous answer's search or list without a model call and carries the page as `meta.search.items`, each `{"expense_id", "merchant", "amount", "date"}`.
- `error`: `{"message": "...", "trace": [...]}`, a neutral message (still warming up, reconnecting, or a general failure), never the exception text. `trace` holds the steps that ran before the error, in the same format as `meta.trace` on the answer event.
- `done`: `{}`, always the last event.

**SSE events from POST `/api/v1/receipts`:**

- `step`: `{"step": "ocr", "status": "done", "detail": "221 characters", "ms": 746.6}`. The steps run in order: `ocr`, `extract`, `category`, `duplicate`, `post`, `fraud`, `budget`. Each sends `start`, then `done` or `failed`; for a duplicate, `post` is `skipped` and the fraud and budget checks don't run. `ms` is null on `start` and `skipped`.
- `receipt`: `{"document_id": "...", "status": "posted", "filename": "receipt.png", "merchant": "TRADER JOE'S", "amount": 25.94, "date": "2026-10-13", "category": "Groceries", "items": [...], "payment_method": "VISA", "expense_id": "...", "created_at": "...", "error": null, "thread_id": "..."}`. `status` is `posted` or `duplicate` (then `expense_id` is the purchase it matches and nothing posted). `amount` is a number, `category` is the catalog label, and `payment_method` is null when the receipt shows none. `thread_id` is the thread the receipt became the active receipt of (a new one unless the upload named one), or null if that failed after the purchase posted.
- `error`: `{"message": "..."}`, a neutral message.
- `done`: `{}`, always the last event.

**Kept for compatibility:** `/api/rag` (POST, RAG-based Q&A) and `/api/upload-receipt` (POST, receipt upload without SSE) still work. New code should use the `/api/v1/assistant` routes.

### Examples

Accounts (trimmed to one account):

```bash
curl http://localhost:5000/api/v1/accounts
```

```json
{
  "accounts": [
    {"account_id": "d1e33baf-77b6-4190-b531-e2f8922a615d", "kind": "credit",
     "name": "Everyday Card", "institution": "Roachathon Bank", "mask": "1659",
     "balance": -825.71, "credit_limit": 5000.0, "apr": 21.99, "opened_at": "2026-09-12"}
  ],
  "groups": {"cash": ["..."], "credit": ["..."]},
  "cash_total": 11918.58,
  "credit_total": -825.71,
  "net_worth": 11092.87,
  "utilization": 0.1651
}
```

Semantic search over your own purchases:

```bash
curl "http://localhost:5000/api/v1/transactions?q=coffee&limit=1"
```

```json
{
  "items": [
    {"id": "a4276f49-6652-5ddd-b36b-6fcd95fccfc2", "expense_id": "a4276f49-6652-5ddd-b36b-6fcd95fccfc2",
     "kind": "purchase", "posted_at": "2026-09-18", "amount": -42.81, "merchant": "Subway",
     "category": "Restaurant", "category_label": "Restaurant", "category_color": "#F97316",
     "category_icon": "🍽️", "description": "Spent $42.81 on restaurant at Subway using Credit Card.",
     "account_id": null, "distance": 0.6937}
  ],
  "next_cursor": "b3wx"
}
```

A transfer, sent twice with the same key:

```bash
curl -X POST http://localhost:5000/api/v1/transfers \
  -H "Content-Type: application/json" \
  -d '{"from_account": "afbc553b-ddf2-488c-86fb-b62e98aa9e23",
       "to_account": "8b85e1e5-a58b-45e1-84c4-0bc5003c100d",
       "amount": "25.00", "idempotency_key": "rent-split-2026-10"}'
```

```json
{"status": "ok", "transfer_id": "64229f3f-b447-43f9-ac91-f693eb25ff84"}
```

The first call answers 201 with that body. The second answers 200 with
`"status": "replay"` and the same `transfer_id`. The same key with
`"amount": "30.00"` answers 409 `{"error": "key_conflict"}`.

A statement as CSV:

```bash
curl -OJ "http://localhost:5000/api/v1/accounts/afbc553b-ddf2-488c-86fb-b62e98aa9e23/statements?month=2026-10&format=csv"
```

That saves `statement-6981-2026-10.csv` (the account's last four digits and
the month). It starts with the opening balance, lists every entry, and ends
with a `Closing balance` row:

```csv
Date,Description,Kind,Amount
Opening balance,,,6020.24
2026-10-01,Spent $1500.00 on housing at Oak Park Rentals using Debit Card.,purchase,-1500.00
2026-10-02,Goal contribution: Vacation,transfer_out,-200.00
2026-10-03,Spent $101.66 on utilities at Electric Company using Debit Card.,purchase,-101.66
2026-10-10,Payroll deposit,income,2500.00
2026-10-12,Transfer,transfer_out,-25.00
Closing balance,,,6693.58
```

## Response Formats

### Health Response
```json
{
    "success": true,
    "ai_provider": "connected",
    "ai_provider_available": true,
    "ai_service": "watsonx",
    "current_model": "openai/gpt-oss-120b",
    "database": "connected"
}
```

### Models Response
```json
{
    "success": true,
    "provider": "aws",
    "current": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    "models": [
        "anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-3-5-haiku-20241022-v1:0"
    ]
}
```

### Search Response
```json
{
    "success": true,
    "query": "coffee expenses",
    "results": [
        {
            "expense_id": "uuid",
            "merchant": "Starbucks",
            "amount": 20.47,
            "date": "2025-08-07",
            "description": "Spent $20.47 on coffee at Starbucks using Debit Card.",
            "similarity_score": 0.41,
            "metadata": {
                "shopping_type": "Coffee",
                "payment_method": "Debit Card"
            }
        }
    ]
}
```

### RAG Response
```json
{
    "success": true,
    "response": "Based on your expense data...",
    "sources": [],
    "metadata": {
        "provider": "aws",
        "model": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
        "cached": false,
        "language": "en"
    }
}
```

### Cache Stats Response
```json
{
    "cache_enabled": true,
    "time_period": "24 hours",
    "overall_metrics": {
        "total_requests": 45,
        "total_hits": 23,
        "overall_hit_rate": 51.11,
        "total_tokens_saved": 1250,
        "estimated_cost_savings_usd": 0.025
    }
}
```

## Usage Examples

### cURL

```bash
# Health check
curl http://localhost:5000/api/health
curl http://localhost:5000/api/health/ready

# Vector search
curl -X POST http://localhost:5000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "coffee shop expenses", "limit": 5}'

# RAG query
curl -X POST http://localhost:5000/api/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "What are my biggest expenses this month?"}'

# List models
curl http://localhost:5000/api/models

# Switch model
curl -X POST http://localhost:5000/api/models \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o"}'

# Upload receipt
curl -X POST http://localhost:5000/api/upload-receipt \
  -F "receipt=@receipt.png"

# The agents seen, and today's activity (the default persona's when nobody is signed in)
curl http://localhost:5000/api/v1/agents/stats
```

### Python

```python
import requests

BASE = "http://localhost:5000"

# Health check
r = requests.get(f"{BASE}/api/health")
print(r.json())

# RAG query
r = requests.post(f"{BASE}/api/rag", json={
    "query": "Show me my grocery spending"
})
print(r.json()["response"])

# Switch model
r = requests.post(f"{BASE}/api/models", json={
    "model": "gpt-4o-mini"
})
print(r.json())
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | CockroachDB connection string | `cockroachdb://root@localhost:26257/defaultdb?sslmode=disable` |
| `AI_SERVICE` | AI provider (`watsonx`, `openai`, `aws`, `gemini`, `ollama`) | `watsonx` |
| `SECRET_KEY` | Flask session key (auto-generated if not set) | Random |

See [README.md](../README.md) for full configuration including provider-specific settings, cache tuning, and database pool configuration.

## Error Responses

| Code | Description |
|------|-------------|
| 400 | Bad request (missing parameters) |
| 500 | Internal server error / AI provider unavailable |

```json
{
    "success": false,
    "error": "Error description"
}
```
