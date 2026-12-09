# Edge API Gateway Error & Traffic Control Manual

## 1. Overview & Request Lifecycle
The Edge API Gateway (`gw-edge` v4.2) terminates external TLS 1.3 connections, enforces per-tenant token-bucket rate limits, validates `X-Idempotency-Key` headers on mutating endpoints, and routes requests to upstream microservices over mutual TLS (mTLS). Default upstream connection pool timeout is `5000ms` (`--upstream-connect-timeout=5s`), and graceful drain timeout during rolling restarts is `--drain-timeout=45s`.

## 2. Error Code Reference

### `ERR_409_CONFLICT` — Idempotency Key Payload Mismatch
- **HTTP Status:** `409 Conflict`
- **Root Cause:** Client reused an existing `X-Idempotency-Key` UUID within the 24-hour deduplication window, but the SHA-256 hash of the request body or path differs from the original recorded payload.
- **Resolution:**
  1. Generate a fresh UUIDv4 for `X-Idempotency-Key` whenever request parameters change.
  2. Never reuse keys across `POST /v2/orders` and `POST /v2/refunds`.
  3. Inspect `X-Original-Request-Id` in the response header to audit the earlier transaction.

### `ERR_429_BURST_QUOTA` — Token Bucket Exhaustion
- **HTTP Status:** `429 Too Many Requests`
- **Root Cause:** Tenant exceeded the burst ceiling (`120 req/sec` sustained, `300` burst tokens) configured on the `tier-standard` rate policy.
- **Resolution:**
  1. Honor the `Retry-After` response header (expressed in integer seconds, jittered between `2s` and `15s`).
  2. Enable client-side exponential backoff with full jitter rather than fixed-interval retries.
  3. For batch migrations, pass `--rate-limit-profile=bulk-async` to route through the asynchronous ingestion queue.

### `ERR_502_UPSTREAM_TLS` — Upstream mTLS Handshake Failure
- **HTTP Status:** `502 Bad Gateway`
- **Root Cause:** The upstream pod's SPIFFE workload certificate expired or failed SAN verification against the gateway trust bundle (`--tls-verify-depth=3`).
- **Resolution:**
  1. Check upstream certificate expiry using `gwctl tls inspect --service=billing-api`.
  2. Trigger an immediate trust-bundle reload without dropping active connections: `gwctl reload --certs-only --grace-period=30s`.
  3. Verify system clock drift across nodes is below `500ms`.

### `ERR_504_GATEWAY_TIMEOUT` — Upstream Read Deadline Exceeded
- **HTTP Status:** `504 Gateway Timeout`
- **Root Cause:** Upstream service did not send response headers within `30s` (`--upstream-read-timeout=30s`).
- **Circuit Breaker Behavior:** When 5xx/timeout errors exceed `--circuit-threshold=0.35` (35% error ratio over a `60s` sliding window with at least `50` samples), the gateway trips the circuit breaker into `OPEN` state for `20s`, immediately failing requests with `Retry-After: 20` before entering `HALF_OPEN` with 5 probe requests.

## 3. Incident Procedure: Rolling Restart & Drain
When deploying gateway configuration updates in production:
1. Drain the target gateway node from the load balancer target group by running `gwctl drain --node=<id> --drain-timeout=45s`.
2. Confirm active in-flight HTTP/2 streams reach `0` in `/metrics` (`gw_active_streams == 0`).
3. Apply the updated route manifest with `gwctl apply -f routes.yaml --validate-strict`.
4. Re-enable health probe `GET /internal/ready` and verify `ERR_502_UPSTREAM_TLS` rate remains at `0.0%`.
