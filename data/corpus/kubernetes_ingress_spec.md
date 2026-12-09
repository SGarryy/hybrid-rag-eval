# Kubernetes Ingress Controller & Envoy Mesh Specification

## 1. Ingress & Envoy Proxy Defaults
External HTTP/gRPC traffic enters the cluster through the Envoy-based Ingress Controller (`ingress-envoy` v1.30). Standard DaemonSet pods run with:
- `--concurrency=4`: Matches 4 allocated CPU cores per ingress pod.
- `max_header_size=16KiB`: Maximum combined HTTP request header size before rejection.
- `proxy-read-timeout=60s`: Idle stream timeout for unary HTTP calls (gRPC streaming routes override to `3600s`).
- `proxy-body-size=10m`: Default request payload cap (`10 MB`) for file upload endpoints.

## 2. Ingress Error Codes

### `ERR_ING_301_TLS_SNI_MISMATCH` — SNI Hostname Does Not Match Certificate SAN
- **Root Cause:** Client connected with an SNI hostname not covered by the TLS Secret's Subject Alternative Names, or Envoy's `Strict-SNI` filter rejected HTTP/2 connection coalescing across distinct subdomains.
- **Resolution:**
  1. Inspect the bound Kubernetes TLS secret: `kubectl get secret edge-tls -n ingress -o jsonpath='{.data.tls\.crt}' | base64 -d | openssl x509 -text -noout`.
  2. Update the `cert-manager` `Certificate` manifest to include the missing wildcard or explicit SAN DNS name.

### `ERR_ING_503_ENDPOINTS_EMPTY` — Service Has Zero Ready Endpoints
- **Root Cause:** All backend pods failed their `/healthz` readiness probe or were terminated during a rollout without a `PodDisruptionBudget`.
- **Resolution:**
  1. Inspect endpoint slices immediately: `kubectl get endpointslices -l kubernetes.io/service-name=<svc> -n prod`.
  2. Verify the deployment enforces `PodDisruptionBudget` with `minAvailable: 2` and `maxUnavailable: 0` during node drains.

### `ERR_ING_520_HEADER_OVERFLOW` — HTTP Headers Exceed `16KiB`
- **Root Cause:** Accumulated `Cookie` headers or oversized JWT claims pushed total header bytes past `max_header_size=16KiB`.
- **Resolution:**
  1. Trim oversized session cookies and store large permission sets server-side in Redis instead of JWT claims.
  2. Avoid raising `max_header_size` above `32KiB` globally to mitigate header-flood memory exhaustion.

## 3. Zero-Downtime Rollout & Canary Traffic Splitting
- **Graceful Pod Termination:** Every backend Deployment must configure a `preStop` lifecycle hook (`sleep 10`) paired with `terminationGracePeriodSeconds: 45`. This `10s` delay allows Kubernetes `kube-proxy` and Envoy EDS (`EndpointDiscoveryService`) to remove the terminating pod IP before the application stops listening.
- **Canary Weight Routing:** To shift `20%` of traffic for header `X-Canary-Cohort: beta` to `v2`:
  1. Annotate the canary Ingress with `nginx.ingress.kubernetes.io/canary: "true"` and `canary-weight: "20"`.
  2. Monitor `envoy_http_downstream_rq_5xx` for 10 minutes before promoting `canary-weight` to `100`.
