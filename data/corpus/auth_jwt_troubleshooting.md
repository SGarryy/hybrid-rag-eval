# Authentication & JWT Verification Troubleshooting Guide

## 1. Token Architecture & JWKS Caching
The Identity Service issues asymmetric JWT access tokens signed with `EdDSA` (Ed25519) by default, with legacy `RS256` supported for partner integrations. Every API service verifies tokens locally using public keys fetched from `/.well-known/jwks.json`, cached in memory with a TTL of `300s` (`jwks_cache_ttl=300`). Access tokens expire after `900s` (15 minutes), and refresh tokens use strict single-use rotation with family revocation.

## 2. JWT & Auth Error Codes

### `ERR_AUTH_101_KID_MISSING` — Unknown Key ID (`kid`) in Token Header
- **Root Cause:** Identity Service rotated signing keys, and a downstream microservice is validating against a stale cached JWKS set, or the JWT header omitted the `kid` field entirely.
- **Resolution:**
  1. Verify the JWT header contains a valid `kid` string matching `/.well-known/jwks.json`.
  2. Force an out-of-band JWKS cache refresh across edge proxies: `authctl jwks refresh --force --env=prod`.
  3. Confirm key rotation runbooks always keep the previous public key published in JWKS for at least `1800s` (30 minutes) after retiring it from signing.

### `ERR_AUTH_204_CLOCK_SKEW` — `iat` / `nbf` / `exp` Timestamp Drift
- **Root Cause:** Issuing and verifying nodes differ in NTP wall-clock time beyond the configured `--leeway-seconds=30` tolerance.
- **Resolution:**
  1. Check NTP synchronization (`chronyc tracking`) on the rejecting host; drift must remain `< 500ms`.
  2. Verify services do not exceed `--leeway-seconds=30` as a workaround, since large leeway windows weaken token revocation guarantees.

### `ERR_AUTH_309_REVOKED_JTI` — Token Blacklisted or Refresh Family Compromised
- **Root Cause:** Either a user logged out (adding the token's `jti` to the Redis revocation set), or an already-used refresh token was replayed, triggering automatic revocation of the entire token family.
- **Resolution:**
  1. Require the client to perform a fresh interactive OAuth2 / OIDC login flow.
  2. Audit `auth_security_events` for the `family_id` IP address change to determine whether token theft occurred.

### `ERR_AUTH_419_AUDIENCE_MISMATCH` — Invalid `aud` Claim
- **Root Cause:** Token minted for `aud: "https://analytics.internal"` was presented to `https://billing.internal`.
- **Resolution:** Request a scoped token with the exact target resource `audience` parameter; cross-service token forwarding must use RFC 8693 Token Exchange.

## 3. Incident Runbook: Sudden Spike in `401 Unauthorized`
1. Check `auth_jwt_verify_errors_total` grouped by `error_code` in Grafana.
2. If `ERR_AUTH_101_KID_MISSING` dominates, verify `/.well-known/jwks.json` returns both old and new `kid` entries and run `authctl jwks refresh --force`.
3. If `ERR_AUTH_204_CLOCK_SKEW` dominates, inspect NTP sync on affected VM nodes.
4. Never disable signature verification (`verify_signature=False`) even temporarily in staging or production.
