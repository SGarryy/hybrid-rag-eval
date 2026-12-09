# Distributed Worker Queues Operations Manual

## 1. Worker Pool Configuration & Flags
Our background task engine (`taskd` v3.1) consumes jobs from Redis Streams consumer groups. Standard production worker pods launch with:
```bash
taskd run --queue=default,priority --max-workers=8 --prefetch-multiplier=2 --ack-deadline=120s --heartbeat-interval=15s
```
- `--max-workers=8`: Caps concurrent subprocess/thread workers per pod to avoid CPU throttling inside 4-vCPU containers.
- `--prefetch-multiplier=2`: Limits unacknowledged pre-fetched messages to `2 * max-workers = 16` per pod so slow tasks do not starve fast workers.
- `--ack-deadline=120s`: Maximum time a worker holds a task before the broker considers it stalled.
- `--heartbeat-interval=15s`: Worker lease extension interval; long-running jobs renew their lease automatically every 15 seconds.

## 2. Queue Error Codes

### `ERR_QUEUE_701_VISIBILITY_EXPIRED` — Task Lease Expired Before ACK
- **Root Cause:** A worker blocked on synchronous I/O or hit a Python GIL stall for longer than `--ack-deadline=120s` without sending a heartbeat, causing `XAUTOCLAIM` to reassign the message to a second worker.
- **Resolution:**
  1. Move blocking HTTP calls to async clients with explicit `--http-timeout=10s`.
  2. For legitimate long jobs (e.g., report exports), increase `--ack-deadline=300s` on the `exports` queue only.
  3. Ensure job handlers remain idempotent because `XAUTOCLAIM` enforces at-least-once delivery.

### `ERR_QUEUE_808_POISON_PILL` — Max Delivery Attempts Exceeded
- **Root Cause:** A malformed payload crashed workers `5` consecutive times (`max_deliveries=5`), triggering quarantine into `stream:poison_dlq`.
- **Resolution:**
  1. Inspect the quarantined payload schema with `taskctl dlq inspect --stream=poison_dlq --limit=10`.
  2. Patch the deserialization validator, then re-enqueue fixed messages using `taskctl dlq requeue --id=<msg_id> --reset-attempts`.

## 3. Memory Backpressure & Zombie Reclamation
- **Soft Pause (`85%` RSS):** When Redis memory hits `85%` of `maxmemory`, producers receive `429` backpressure warnings on non-critical low-priority topics while `priority` traffic continues.
- **Hard Reject (`92%` RSS):** At `92%` memory utilization, `taskd` rejects new `low` and `default` enqueues with `ERR_QUEUE_902_BACKPRESSURE` until consumers drain pending entries.
- **Zombie Reclamation:** A dedicated reaper runs every `30s` executing `XAUTOCLAIM` for entries idle longer than `120000ms` (`120s`) whose owning consumer failed to report a heartbeat.

## 4. Graceful SIGTERM Shutdown Procedure
During Kubernetes rolling updates (`terminationGracePeriodSeconds: 90`):
1. `taskd` catches `SIGTERM` and immediately stops fetching new messages from Redis Streams.
2. Active workers continue executing up to `75s` (`--shutdown-grace=75s`) to finish in-flight tasks and emit `XACK`.
3. Any task still unfinished at `75s` has its lease explicitly released back to the pending entries list (`PEL`) so another pod reclaims it immediately without waiting `120s`.
