# README — MPS multi-replica (two coordinators on one RTX)

This branch adds a launcher mode that runs **two cuteafd coordinators on one
RTX PRO 6000 through CUDA MPS**. Each coordinator is an MPS client with its own
pinned device-memory ceiling and its own SM share, so two TP4 replicas can
serve side by side on a single card instead of one TP6/TP8 replica on the whole
card.

It is launcher-only: no kernel, numerics or model change. The engine already
runs correctly as an MPS client; this branch teaches the launcher to start the
daemon, pass the client environment, and budget the per-replica cap.

## What it does

- `scripts/launch/mps.sh start|stop|status|env` controls the CUDA MPS daemon
  (`nvidia-cuda-mps-control`). `start` is idempotent and waits for the control
  pipe to answer; `status` exits 0 only when the daemon answers; `env` prints
  the client environment for a hand-run launch.
- Four V4.1 launch keys (all default off / inert):

  | key | default | meaning |
  |---|---|---|
  | `MPS` | `off` | this launch is one MPS client sharing its RTX with another replica |
  | `MPS_ACTIVE_THREAD_PERCENTAGE` | `50` | the client's SM share (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) |
  | `MPS_PIPE_DIRECTORY` | `/tmp/nvidia-mps` | the MPS control pipe directory, mounted into the coordinator at the same path |
  | `MPS_DEVICE_MEM_LIMIT` | `GPU_MEMORY_CAP` | the client's pinned ceiling (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`); unset uses `GPU_MEMORY_CAP` |

  `MPS=on` requires `GPU_MEMORY_CAP` and `RTX_GPUS=1`; it refuses `RTX_GPUS=2`
  (that is not the two-replica shape) and, on a real launch, requires the
  control pipe to exist. The launcher passes `CUDA_MPS_PIPE_DIRECTORY`,
  `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` and
  `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=<bytes>` into the coordinator and mounts
  the pipe.
- `coordinator-gpus.py select --mps` and `admit --budget <size>` size the GPU
  from the **per-replica cap**, not from live free memory. Under MPS the other
  replica's allocation is a peer, not an unavailable device, so a client that
  read live free memory would refuse a launch that actually fits its own
  ceiling. `--mps` budgets `min(total, GPU_MEMORY_CAP)`; `--budget` does the
  same for the admission check.

## Counters and observability

- `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`
  lists each MPS client and its resident bytes; the sum stays at or below the
  card total while each client stays at or below its pinned limit.
- The three client variables are visible in the coordinator container:
  `docker inspect <container> --format '{{json .Config.Env}}'` shows
  `CUDA_MPS_PIPE_DIRECTORY`, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` and
  `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`.
- `/v1/stats` memory reconciliation for each replica stays at or below its
  `GPU_MEMORY_CAP`; the two replicas' budgets sum to the card.

## Measured numbers

Measured on a **2×TP4 MPS layout**: two replicas, each four Sparks (TP4), both
coordinators on one RTX PRO 6000 through MPS, each with a 46.5 GiB pinned
ceiling (47.0 GiB driver backstop) and a 50 % SM share.

- Per-replica `closed-orwb-c32`: **145.27** and **120.62** tok/s. Aggregate
  **265.89** tok/s = **94.4 %** of a single 6-Spark TP6 replica's c64
  **281.61** tok/s. This is not like-for-like (2×c32 vs one c64, and the slower
  replica overlapped the faster one's warm-up), so it understates the layout.
- The 17 % gap between the two replicas was **overlap, not the fabric**: the
  slower replica's timed leg ran entirely inside the faster one's warm-up
  prefill (its `decode_call` +19.3 %, `prefill_round` +20.4 %). The clean
  fabric signal is the warm-up prefill rate: the lossy path cost ~**26.4 %** of
  prefill throughput = ~**6.5 %** absolute on the slower replica.
- Per-replica `closed-orwb-c64` warm-set read **49/64**: 15 contexts at
  `cached 0`. The **host snapshot cache**, not the KV pool, evicted them — a
  capacity finding, fixed by a larger host cache (`HOST_CACHE_BYTES`), not by
  the MPS layout.

## Scope and risk

- Launcher-only: no numerics change, no kernel change. The engine's MPS
  self-accounting (a client's GPU budget charges only its own memory, not the
  card-wide `cudaMemGetInfo`) is already upstream (#3081); this branch does not
  re-add it.
- The two example configs (`examples/configs/deepseek-v41-mps44-{a,b}.config`)
  are examples: Spark hosts are `REPLACE-ME-spark-N`, RoCE addresses are
  the RFC 5737 documentation range `192.0.2.x`, and the images are the public
  `ghcr.io/tpurtell/*` release pair. Replace them with your own.
- `MPS=off` (the default) is byte-identical to the previous launcher: the new
  keys are inert and the client env / pipe mount are only added when `MPS=on`.
