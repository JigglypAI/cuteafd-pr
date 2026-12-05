# Engram production set — `v7.0.0-engram-prod-3`

A branch on the `v7.0.0` release tag carrying the Engram-in-Spark-RAM feature set that has been
running in production, with the measurements that justify it. It is a tested, production-proven
feature offered as a branch on the version tag it was built and proven on, not a rebase onto `dev`.

Base: `v7.0.0` (`8dddd732f5`). Branch: `v7.0.0-engram-prod-3`.

## What the branch carries

The Engram path lets the coordinator fetch Engram rows from a shard held in each Spark worker's RAM
over a dedicated kind-5 RDMA session, instead of reading them from the locally mapped Engram table. The branch is the
engine side of that path plus the fixes that made it production-safe:

| area | what it does |
|---|---|
| **Remote Engram rows** | loader shard + column map + remote seam + fetch queue; kind-5 wire, shard server, wave-boundary drain, stats; demand gather via `RemoteEngramRows`; non-blocking `post`/`poll_engram_batch` |
| **`ENGRAM_SHARD_MLOCK`** | after `MADV_POPULATE_READ`, `mlock()` the shard mapping so it is unevictable regardless of which cgroup the pages are charged to (default on; `0`/`off`/`false`/`no` off; a refused mlock logs a warning and the shard still serves) |
| **`SPARK_EXPERT_CPUSET` / `SPARK_EXPERT_MEMORY_LOW`** | pin the expert to the 10 Cortex-X925 cores (`5-9,15-19`, off-switch) and persist `memory.low` on the expert container's cgroup at launch (`40G`, off-switch) |
| **`ENGRAM_POST_INFLIGHT`** | post Engram fetches alongside in-flight MoE waves on the dedicated Engram session set (off by default; needs `ENGRAM_RDMA=on`) |
| **post-inflight gate fix** | `post_engram_batch`/`fetch_engram` gate on `engram_gate_open()` (no wave, or key on + dedicated set) instead of the raw `open_waves` queue; the stale guard was rejecting every in-flight post as a protocol error |
| **breaker fix** | a deadline/queue-wait miss is not owner-dead evidence, so a slow fetch no longer opens the breaker |
| **fetch-queue / reply-bound fixes** | the fetch queue holds one whole batch or the start refuses; a kind-5 reply is bounded in bytes, not by the endpoint's expert rows (a 256-row fetch on a 128-row endpoint used to drop the connection) |

## Production measurements

All numbers are from the production engine's own counters and the engine's `usage.sqlite` TTFT
column, read on live traffic. Counter names are the `/v1/stats` keys.

### Engram health (every measured benchmark run)

- `failed_protocol` **0** with posts in flight (the pre-fix defect was 9,855 / 542,879 = **1.82 %**).
- Engram `failed` **≤ 0.006 %** (deadline only); breaker opens **0**; coordinator `ERROR` **0**;
  arena / stale WARNs **0**.
- `engram_posts_inflight` engaged: **1,739 / 2,351 / 193** across the three benchmark runs in the table below.
- Quality output **identical** on every launch.

### Shard protection (`ENGRAM_SHARD_MLOCK`)

- Each Spark worker maps 16 segments of the shard file, **31.5 GiB resident** (31.43 GiB on the
  busiest worker).
- `VmLck` **31.5 GiB on 6/6** workers with `majflt` **+0** over 60 s after every launch — the shard
  is locked and not being re-faulted.
- Experts run on `Cpus_allowed_list` **5-9,15-19**.
- Where the pages are charged: on one worker the container scope holds `memory.current` 35.0 GB /
  `file` 34.4 GB, so the shard is charged to the expert container and `memory.low=40G` protects it;
  on the other five the container scope holds only ~1.25 GB and the shard is charged to the parent
  `system.slice` (orphaned from a previous container scope), where `memory.low` on the container
  protects nothing. The engine `mlock` is the fix that works on all six: it is unevictable
  regardless of cgroup.

### Throughput and latency

Two replay benchmarks on the production configuration: a long-context replay (64 contexts of ~120k tokens, real prefill alongside
decode) at concurrency 32 and 64, and a short-continuation replay on warm contexts at concurrency 64.

| benchmark | agg tok/s | TTFT p90 (s) | gap p90 (s) |
|---|---|---|---|
| long-context replay, c32 | 181.5 | 4.46 | 0.318 |
| long-context replay, c64 | 198.2 | 7.28 | 0.589 |
| short-continuation replay (warm), c64 | 609.8 | — | 0.152 |

These are whole-engine numbers with this feature set enabled (and concurrent prefill/decode off); they are
not an A/B of the Engram path itself, so they show the set is production-stable at these loads, not how much
of the latency it accounts for.

## How to run it

The engine reads the feature from environment variables; the launcher keys are the same names
without the `CUTEAFD_` prefix.

```
# coordinator
CUTEAFD_ENGRAM_RDMA=1
CUTEAFD_ENGRAM_COLUMN_MAP=<host:rank,...>      # the column map (required with ENGRAM_RDMA=on)
CUTEAFD_ENGRAM_FETCH_DEADLINE_US=<us>          # required, no default
CUTEAFD_ENGRAM_QUEUE_WAIT_US=<us>              # required, no default
CUTEAFD_ENGRAM_FETCH_QUEUE_DEPTH=<n>           # required, no default
CUTEAFD_ENGRAM_FRAME_ROWS=<n>                  # required, no default
CUTEAFD_ENGRAM_BREAKER_FAILURES=<n>            # required, no default
CUTEAFD_ENGRAM_BREAKER_COOLDOWN_MS=<ms>        # required, no default
CUTEAFD_ENGRAM_IDLE_POLL_US=<us>               # required, no default
CUTEAFD_ENGRAM_POST_INFLIGHT=1                 # optional; off unless 1; needs ENGRAM_RDMA=on

# each Spark worker
CUTEAFD_ENGRAM_SHARD=1
CUTEAFD_ENGRAM_COLUMN_MAP=<host:rank,...>
CUTEAFD_ENGRAM_SHARD_MLOCK=1                   # default on; 0/off disables
```

The launcher keys `ENGRAM_RDMA`, `ENGRAM_SHARD`, `ENGRAM_COLUMN_MAP`, `ENGRAM_FETCH_DEADLINE_US`,
`ENGRAM_QUEUE_WAIT_US`, `ENGRAM_FETCH_QUEUE_DEPTH`, `ENGRAM_FRAME_ROWS`, `ENGRAM_BREAKER_FAILURES`,
`ENGRAM_BREAKER_COOLDOWN_MS`, `ENGRAM_IDLE_POLL_US`, `ENGRAM_POST_INFLIGHT`,
`SPARK_EXPERT_CPUSET`, `SPARK_EXPERT_MEMORY_LOW` are registered in the launcher's key registry.

## Tests

The branch builds clean (`cargo check --release --all-targets` rc 0) and the Engram suites pass:

- `engram_prefetch::tests::` — 11/11 on this branch (includes the mlock failing-first and its off-switch).
- `engram_lookahead::tests::` — the post-inflight key, the breaker, and the fetch-queue bound.
- `verbs::local::engram_serve_tests::` — the kind-5 reply bound (failing-first on the pre-fix tree).
- `expert::roce::tests::` — the post-inflight gate (failing-first on the pre-fix tree).
- `spark_waves_tests` — the in-flight post records zero protocol failures (with its negative control).

Each fix carries a failing-first test that fails on the pre-fix tree with an assertion (not a
compile error) and passes after.
