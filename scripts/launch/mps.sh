#!/usr/bin/env bash
# MPS daemon control for two cuteafd coordinators on one RTX.
#
#   mps.sh start   start the CUDA MPS control daemon (idempotent)
#   mps.sh stop    stop it (idempotent)
#   mps.sh status  rc 0 when the daemon answers on the control pipe
#   mps.sh env     print the client environment one replica needs
#
# The daemon owns the control pipe. Each client (a coordinator container)
# connects through CUDA_MPS_PIPE_DIRECTORY, is bounded by
# CUDA_MPS_PINNED_DEVICE_MEM_LIMIT and is paced by
# CUDA_MPS_ACTIVE_THREAD_PERCENTAGE. Those three are CLIENT variables: the
# launcher passes them into the container when MPS=on; this script only starts
# and stops the daemon and prints them for a hand-run launch.
#
# Environment (all optional):
#   MPS_PIPE_DIRECTORY            control pipe directory   (default /tmp/nvidia-mps)
#   MPS_LOG_DIRECTORY             daemon log directory     (default /tmp/nvidia-mps-log)
#   MPS_ACTIVE_THREAD_PERCENTAGE  client SM share, 1..100  (default 50)
#   MPS_DEVICE_MEM_LIMIT          client memory ceiling    (unset: no client limit)
#   MPS_DEVICE_INDEX              client CUDA ordinal      (default 0)
set -euo pipefail

pipe="${MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}"
log="${MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}"
threads="${MPS_ACTIVE_THREAD_PERCENTAGE:-50}"
limit="${MPS_DEVICE_MEM_LIMIT:-}"
device="${MPS_DEVICE_INDEX:-0}"

control() { CUDA_MPS_PIPE_DIRECTORY="$pipe" nvidia-cuda-mps-control "$@"; }

# The driver's limit takes bytes or a K/M/G suffix, not the launcher's GiB
# spelling: print the exact byte count for a hand-run launch.
size_bytes() {
  python3 - "$1" <<'PY'
import re, sys
from decimal import Decimal
match = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?", sys.argv[1])
if match is None:
    sys.exit(f"invalid size {sys.argv[1]!r}: use B, MB, GB, MiB or GiB")
print(int(Decimal(match.group(1)) * {None: 1, "B": 1, "MB": 10**6, "GB": 10**9, "MiB": 2**20, "GiB": 2**30}[match.group(2)]))
PY
}

# The daemon answers only while its control pipe exists and accepts a command.
running() {
  [[ -e "$pipe/control" ]] || return 1
  control <<<"get_default_active_thread_percentage" >/dev/null 2>&1
}

case "${1:-}" in
  start)
    command -v nvidia-cuda-mps-control >/dev/null 2>&1 ||
      { echo "mps.sh: nvidia-cuda-mps-control is not installed" >&2; exit 2; }
    mkdir -p "$pipe" "$log"
    chmod 700 "$pipe" "$log"
    if running; then echo "MPS OK $pipe (already running)"; exit 0; fi
    CUDA_MPS_PIPE_DIRECTORY="$pipe" CUDA_MPS_LOG_DIRECTORY="$log" nvidia-cuda-mps-control -d
    for _ in $(seq 1 50); do
      running && { echo "MPS OK $pipe"; exit 0; }
      sleep 0.1
    done
    echo "mps.sh: the MPS daemon did not answer on $pipe/control" >&2
    exit 1
    ;;
  stop)
    if ! running; then echo "MPS STOPPED $pipe (not running)"; exit 0; fi
    control <<<"quit" >/dev/null 2>&1 || true
    for _ in $(seq 1 50); do
      running || { echo "MPS STOPPED $pipe"; exit 0; }
      sleep 0.1
    done
    echo "mps.sh: the MPS daemon still answers on $pipe/control" >&2
    exit 1
    ;;
  status)
    if running; then echo "MPS RUNNING $pipe"; exit 0; fi
    echo "MPS STOPPED $pipe"
    exit 1
    ;;
  env)
    printf 'CUDA_MPS_PIPE_DIRECTORY=%s\n' "$pipe"
    printf 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=%s\n' "$threads"
    [[ -z "$limit" ]] || printf 'CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=%s=%s\n' "$device" "$(size_bytes "$limit")"
    ;;
  *)
    echo "usage: $0 start|stop|status|env" >&2
    exit 2
    ;;
esac
