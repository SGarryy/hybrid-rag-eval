# Payment Webhooks & Ledger Reconciliation Guide

## 1. Webhook Delivery Architecture
The Payment Webhook Dispatcher signs every outbound event using HMAC-SHA256 over `<timestamp>.<raw_body>` and sends it in the `X-Pay-Signature-256` header alongside `X-Pay-Timestamp`. Receiving endpoints must validate that `abs(now - X-Pay-Timestamp) <= 300` seconds to prevent replay attacks and must respond with `HTTP 200` within `5000ms` (`--webhook-timeout=5s`).

### Retry Schedule & Dead-Letter Queue (DLQ)
Failed deliveries (timeouts, network resets, or non-2xx responses except `410 Gone`) follow a 5-attempt exponential retry schedule:
- Attempt 1: `5s` delay
- Attempt 2: `30s` delay
- Attempt 3: `120s` (2 minutes) delay
- Attempt 4: `900s` (15 minutes) delay
- Attempt 5: `3600s` (1 hour) delay
After Attempt 5 fails, the event is parked in the `webhooks.dlq` topic for manual inspection and replay.

## 2. Payment Error Codes

### `ERR_PAY_412_SIG_MISMATCH` — Webhook HMAC Verification Failed
- **Root Cause:** Merchant endpoint computed the HMAC digest using parsed/re-serialized JSON instead of the raw HTTP request bytes, or rotated signing secret `whsec_live_*` is out of sync.
- **Resolution:**
  1. Compute HMAC-SHA256 strictly against the raw UTF-8 payload bytes before JSON decoding.
  2. During secret rotation, validate against both `primary_secret` and `previous_secret` during the 24-hour dual-key overlap window.

### `ERR_PAY_904_SHARD_LOCK` — Ledger Shard Advisory Lock Timeout
- **Root Cause:** Concurrent settlement batches attempted to acquire an exclusive row-level advisory lock on the same `merchant_ledger_shard` for more than `8000ms` (`ledger_lock_timeout_ms=8000`).
- **Resolution:**
  1. Pause the duplicate settlement cron worker with `payctl settlement pause --shard=<shard_id>`.
  2. Inspect blocking PostgreSQL transactions holding `pg_advisory_lock` via `payctl db locks --min-age-ms=5000`.
  3. Replay only uncommitted ledger entries after lock release using `--idempotent-only`.
  4. Never disable `ledger_strict_ordering` in production, as doing so risks double-crediting refunds.

### `ERR_PAY_503_LEDGER_LAG` — Read Replica Reconciliation Lag
- **Root Cause:** Analytics reconciliation query hit a read replica lagging behind the primary ledger by more than `1500ms` (`max_replica_lag_ms=1500`).
- **Resolution:** Route reconciliation lookups directly to the primary writer pool by passing `--consistency=strong` or setting `X-Ledger-Read-Your-Writes: true`.

## 3. Replaying Dead-Letter Webhooks
To safely replay events from `webhooks.dlq` after an outage:
1. Run a dry-run preview first to count affected merchants: `payctl webhook replay --dlq-id=dlq-2026-q4 --max-workers=8 --dry-run`.
2. Execute the controlled replay with rate capping so merchant servers are not overwhelmed: `payctl webhook replay --dlq-id=dlq-2026-q4 --max-workers=8 --rate-limit=50`.
3. Confirm `dlq_pending_count` drops to `0` and verify zero `ERR_PAY_904_SHARD_LOCK` spikes in the ledger dashboard.
