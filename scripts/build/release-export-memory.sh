#!/usr/bin/env bash
# Coordinator release-export memory cap.
#
# The coordinator (x86) AOT export compiles on the build host with no memory
# cap: its rustc reached 9.9 GiB (container 10.3 GiB) and two concurrent
# exports OOM-killed a serving process on another host. CUTEAFD_EXPORT_MEMORY,
# a docker size, caps the coordinator export container and derives its cargo
# job budget from the cap. Unset = no cap and no job override, so the docker
# run argv is byte-identical to the previous build.sh.
#
# Job budget basis: the largest single crate, cuteafd-daemon, needs ~9.9 GiB by
# itself, so the first job is not free. A single rustc at 4.8 GiB anon-rss was
# OOM-killed at the 9.52 GiB cap with 2 jobs (kernel log, verbatim):
#   Memory cgroup out of memory: Killed process 2447756 (rustc) total-vm:6940904kB, anon-rss:4807160kB, file-rss:2092kB, shmem-rss:0kB, UID:1000 pgtables:11592kB oom_score_adj:0
#   oom-kill:constraint=CONSTRAINT_MEMCG,...task=rustc,pid=2447756
# So the budget reserves the largest crate's own peak (9.9 GiB) plus a 0.4 GiB
# non-rustc base, then 2 GiB for each additional rustc job:
#   jobs = 1 + floor((X - 0.4 GiB - 9.9 GiB) / 2 GiB), min 1
# A cap below 10.5 GiB cannot hold the largest crate plus the base and is
# refused. Worked values: 10.5g->1, 11g->1, 12g->1, 14g->2, 16g->3, 24g->7;
# 8g/10g/10240m refused.

# Non-rustc base footprint: the incident container peaked at 10.3 GiB with
# rustc at 9.9 GiB, so base = 10.3 - 9.9 = 0.4 GiB = 410 MiB (rounded up).
release_export_memory_base_mib=410
# The largest single crate's own peak (cuteafd-daemon, ~9.9 GiB = 10137.6 MiB,
# rounded up to 10138 MiB). This is the first job's reservation.
release_export_memory_largest_crate_mib=10138
# Each additional rustc job is budgeted at 2 GiB.
release_export_memory_job_mib=2048
# The smallest cap that can hold the largest crate plus the base: 10.5 GiB.
release_export_memory_min_mib=10752

# Validate CUTEAFD_EXPORT_MEMORY like CUTEAFD_DEV_MEMORY. Upstream's
# scripts/bench/golden-run.py sm121_memory() uses re.fullmatch(r'[1-9][0-9]*[kmg]?')
# and raises "CUTEAFD_DEV_MEMORY must be a docker size such as 16g: {memory}";
# mirror that regex (it rejects 0g) and message shape, extended with an optional
# decimal fraction because the 10.5 GiB floor is not a whole number of GiB
# (docker accepts 10.5g). A well-formed size below the 10.5 GiB floor is refused
# too: the largest crate alone needs ~9.9 GiB.
release_export_memory_validate() {
  local value="${1:-}" mib
  [[ -z "$value" ]] && return 0
  [[ "$value" =~ ^[1-9][0-9]*(\.[0-9]+)?[kmg]?$ ]] || {
    echo "CUTEAFD_EXPORT_MEMORY must be a docker size such as 16g: $value" >&2
    return 2
  }
  mib="$(release_export_memory_mib "$value")"
  if (( mib < release_export_memory_min_mib )); then
    echo "CUTEAFD_EXPORT_MEMORY must be at least 10.5g: the largest crate needs ~9.9 GiB plus 0.4 GiB base (got $value)" >&2
    return 2
  fi
  return 0
}

# Convert a docker size to MiB (integer floor). awk handles a decimal fraction
# (10.5g); the unit suffix is the last character when it is k/m/g.
release_export_memory_mib() {
  local value="$1" num unit
  num="${value%[kmg]}"
  unit="${value:${#num}}"
  case "$unit" in
    k) awk -v n="$num" 'BEGIN { printf "%d\n", n / 1024 }' ;;
    m) awk -v n="$num" 'BEGIN { printf "%d\n", n }' ;;
    g) awk -v n="$num" 'BEGIN { printf "%d\n", n * 1024 }' ;;
    "") awk -v n="$num" 'BEGIN { printf "%d\n", n / 1048576 }' ;;
  esac
}

# Print the docker memory flags for the coordinator export container.
release_export_memory_flags() {
  local value="${1:-}"
  [[ -z "$value" ]] && return 0
  printf '%s\n' --memory "$value" --memory-swap "$value"
}

# Print the cargo/cmake job budget derived from the cap:
#   jobs = 1 + floor((X - base - largest_crate) / 2 GiB), min 1
release_export_jobs() {
  local value="${1:-}" mib jobs
  [[ -z "$value" ]] && return 0
  mib="$(release_export_memory_mib "$value")"
  jobs=$(( 1 + (mib - release_export_memory_base_mib - release_export_memory_largest_crate_mib) / release_export_memory_job_mib ))
  (( jobs >= 1 )) || jobs=1
  printf '%s\n' "$jobs"
}

# Print the -e flags that carry the job budget into the container.
release_export_jobs_flags() {
  local value="${1:-}" jobs
  [[ -z "$value" ]] && return 0
  jobs="$(release_export_jobs "$value")"
  printf '%s\n' -e "CARGO_BUILD_JOBS=$jobs" -e "CMAKE_BUILD_PARALLEL_LEVEL=$jobs"
}
