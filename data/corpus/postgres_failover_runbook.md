# PostgreSQL HA Cluster & Patroni Failover Runbook

## 1. Cluster Topology & Consensus Parameters
Production stateful workloads run PostgreSQL 16 managed by Patroni 3.3 backed by an `etcd` v3 consensus cluster across three availability zones (`pg-node-01`, `pg-node-02`, `pg-node-03`).
- `ttl=30s`: Leader lease duration in `etcd`.
- `loop_wait=10s`: Interval between Patroni health check and lease renewal iterations.
- `retry_timeout=10s`: Deadline for `etcd` calls before Patroni demotes a partitioned primary to read-only.
- `synchronous_mode=true` with `synchronous_commit=remote_apply` for financial ledger transactions, guaranteeing zero committed transaction loss on single-node failure.

## 2. Failover & Replication Error Codes

### `ERR_PG_602_SPLIT_BRAIN` — Dual Primary / Demotion Lock Failure
- **Root Cause:** Network partition isolated `pg-node-01`, and `watchdog` (`/dev/watchdog`) failed to fence the node before `etcd` elected `pg-node-02` as the new leader.
- **Resolution:**
  1. Immediately isolate the stale primary network interface or stop PostgreSQL on the fenced host: `systemctl stop patroni`.
  2. Confirm the current cluster leader and timeline via `patronictl -c /etc/patroni.yml list`.
  3. Never re-attach the old primary without running `pg_rewind` if timelines diverged.

### `ERR_PG_615_WAL_DIVERGENCE` — Timeline Divergence After Unclean Failover
- **Root Cause:** Old primary wrote WAL records locally after losing quorum, causing its timeline (`TLI 4`) to diverge from the newly elected leader (`TLI 5`).
- **Resolution:**
  1. Verify `wal_log_hints = on` or data checksums are enabled (mandatory on all prod clusters).
  2. Stop PostgreSQL on the diverged node (`pg-node-01`).
  3. Rewind diverged blocks against the new leader:
     ```bash
     pg_rewind --target-pgdata=/var/lib/postgresql/16/main --source-server="host=pg-node-02 port=5432 user=replicator dbname=postgres"
     ```
  4. Start Patroni (`systemctl start patroni`) and verify `Lag in MB` drops to `0`.

### `ERR_PG_630_REPL_SLOT_FULL` — Inactive Replication Slot Retaining WAL
- **Root Cause:** A down replica left its physical replication slot `slot_pg_node_03` active in `pg_replication_slots`, causing `pg_wal` disk usage to cross `85%`.
- **Resolution:**
  1. Check `max_slot_wal_keep_size = 50GB` is configured to cap runaway WAL retention.
  2. If `pg-node-03` is permanently decommissioned, drop the stale slot: `SELECT pg_drop_replication_slot('slot_pg_node_03');`.

## 3. Planned Zero-Downtime Switchover Procedure
To perform kernel patching on the active primary (`pg-node-01`):
1. Verify all replicas show `State: streaming` and `Lag in MB == 0` via `patronictl list`.
2. Pause PgBouncer application pools for `5s` (`PAUSE prod_core;`) to avoid mid-transaction disconnects, or rely on client reconnect backoff.
3. Execute planned switchover:
   `patronictl switchover --cluster=prod-core --candidate=pg-node-02 --scheduled=now`
4. Resume PgBouncer (`RESUME prod_core;`), verify `pg-node-02` is `Leader` on the new timeline, and proceed with OS patching on `pg-node-01`.
