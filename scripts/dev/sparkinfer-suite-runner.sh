#!/usr/bin/env bash
# Runs inside the dev container: one pytest process per test file, N at a time,
# each with its own junit XML, log, wall time and compile cache.
# usage: sparkinfer-suite-runner.sh <file-list> <workers> <per-file-timeout-s>
# exit: 0 every file ran and passed; 1 every file ran, some failed or timed out;
#       2 the run is incomplete or the harness itself failed.
set -uo pipefail
die() { echo "sparkinfer-suite-runner: $*" >&2; exit 2; }
LIST=$1; N=$2; TMO=$3; OUT=/out
[[ "$N" =~ ^[1-9][0-9]*$ ]] || die "workers must be a positive integer, got '$N'"
[[ "$TMO" =~ ^[1-9][0-9]*$ ]] || die "timeout must be a positive integer, got '$TMO'"
[[ -s "$LIST" ]] || die "file list $LIST is empty"
mkdir -p "$OUT/junit" "$OUT/logs" "$OUT/state" || die "cannot create output directories"
cd /work || die "sparkinfer tree is not mounted at /work"
device=$(python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))") \
  || die "torch cannot see a CUDA device"
# Results are only comparable on the device they were measured on.
if [[ -s "$OUT/state/device.txt" && "$(cat "$OUT/state/device.txt")" != "$device" ]]; then
  die "--out holds results from '$(cat "$OUT/state/device.txt")', this device is '$device'"
fi
echo "$device" | tee "$OUT/state/device.txt"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
run_one() {
  local f=$1 wid=$2 key t0 t1 rc
  key=$(echo "$f" | sed 's#/#__#g; s#\.py$##')
  export HOME=/tmp/h$wid TORCHINDUCTOR_CACHE_DIR=/tmp/h$wid/inductor TRITON_CACHE_DIR=/tmp/h$wid/triton \
         B12X_COMPILE_CACHE_DIR=/tmp/h$wid/b12x-cc
  mkdir -p "$HOME" || return 2
  t0=$(date +%s%N)
  timeout -k 30 "$TMO" python3 -m pytest -rA --durations=0 -p no:cacheprovider -o junit_family=xunit1 \
    --junitxml="$OUT/junit/$key.xml" "$f" > "$OUT/logs/$key.log" 2>&1
  rc=$?
  t1=$(date +%s%N)
  flock "$OUT/state/results.lock" awk -v f="$f" -v rc="$rc" -v a="$t0" -v b="$t1" \
    'BEGIN{printf "%s\t%s\t%.1f\n", f, rc, (b-a)/1e9}' >> "$OUT/state/results.tsv" || return 2
}
# Resume: files already in results.tsv are not run again (the launcher has
# checked that they belong to this source, image and file list).
touch "$OUT/state/results.tsv" || die "cannot write results"
grep -v -x -F -f <(cut -f1 "$OUT/state/results.tsv") "$LIST" > "$OUT/state/queue.txt"
[[ $? -le 1 ]] || die "cannot build the queue"
echo "queue: $(wc -l < "$OUT/state/queue.txt") files, $N workers, ${TMO}s per file"
worker() {
  local wid=$1 f
  while :; do
    f=$(flock "$OUT/state/queue.lock" bash -c "head -n1 '$OUT/state/queue.txt'; sed -i 1d '$OUT/state/queue.txt'") || return 2
    [ -z "$f" ] && return 0
    run_one "$f" "$wid" || return 2
  done
}
pids=()
for i in $(seq 1 "$N"); do worker "$i" & pids+=($!); done
broken=0
for pid in "${pids[@]}"; do wait "$pid" || broken=1; done
[[ $broken -eq 0 ]] || die "a worker failed outside pytest; the run is incomplete"
# Every requested file must have exactly one record.
missing=$(grep -v -x -F -f <(cut -f1 "$OUT/state/results.tsv") "$LIST" | wc -l)
dupes=$(cut -f1 "$OUT/state/results.tsv" | sort | uniq -d | wc -l)
[[ "$missing" -eq 0 && "$dupes" -eq 0 ]] || die "$missing requested files have no result, $dupes have more than one"
# pytest: 0 passed, 5 no tests collected; anything else (1 failures, 2-4 errors, 124/137 timeout) is a failure.
awk -F'\t' '{n++; if ($2 != 0 && $2 != 5) bad++} END {printf "%d files run, %d with failures, errors or timeouts\n", n, bad+0}' \
  "$OUT/state/results.tsv" | tee "$OUT/state/summary.txt"
awk -F'\t' '$2 != 0 && $2 != 5 {bad=1} END {exit bad}' "$OUT/state/results.tsv"
