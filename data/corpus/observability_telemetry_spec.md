# Distributed Tracing & OpenTelemetry Collector Pipeline Spec

## 1. Collector Pipeline & Batching Defaults
All microservices emit OTLP/gRPC spans (`port 4317`) to a daemonset `otel-collector` agent, which forwards batches to a centralized gateway tier.
- `--batch-send-size=4096`: Maximum spans per outbound OTLP export batch.
- `--flush-interval=5s`: Maximum wait time before flushing a partial batch.
- `memory_limiter`: Configured with `limit_mib=1536` and `spike_limit_mib=384` (triggering soft drop at ~75% allocation).

## 2. Telemetry Error Codes

### `ERR_OTEL_422_SPAN_DROPPED` — Invalid Span Attribute or Oversized Payload
- **Root Cause:** An exported span exceeded `max_attribute_value_length=2048` characters (commonly caused by dumping raw SQL query strings or base64 blobs into span tags) or failed OTLP protobuf validation.
- **Resolution:**
  1. Truncate large SQL/stacktrace attributes at the SDK span processor (`attribute_value_length_limit: 2048`).
  2. Ensure PII fields (`email`, `ssn`, `authorization` header) are stripped by the `attributes/pii_scrub` processor before export.

### `ERR_OTEL_507_MEM_LIMITER` — Collector Memory Limiter Engaged
- **Root Cause:** Span ingestion burst exceeded `1536 MiB` (`limit_mib=1536`), causing the `memory_limiter` processor to refuse incoming OTLP batches with backpressure errors.
- **Resolution:**
  1. Scale the gateway `otel-collector` StatefulSet replicas and verify `batch` processor `--flush-interval=5s` is active before `exporter/otlp`.
  2. Confirm `memory_limiter` is placed as the **first** processor in the pipeline ahead of `tail_sampling` and `batch`.

## 3. Sampling Strategy & Cardinality Guardrails
- **Head vs. Tail Sampling:** Gateway collectors execute `tail_sampling` with a `decision_wait=10s` window:
  - Keep `100%` of traces where any span has `status.code == ERROR` or root duration `> 750ms`.
  - Keep `5%` probabilistic sample of healthy fast traces (`<= 750ms`).
- **Prometheus Metric Cardinality:** Never put unbounded identifiers (`user_id`, `request_uuid`, `trace_id`) into Prometheus metric labels. The collector's `filter/cardinality` processor enforces `max_label_values=5000` per metric family to protect TSDB memory.
