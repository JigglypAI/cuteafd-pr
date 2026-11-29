#!/usr/bin/env bash
# Runs inside the dev container: one pytest process per test file, N at a time,
# each with its own junit XML, log, wall time and compile cache.
# usage: sparkinfer-suite-runner.sh <file-list> <workers> <per-file-timeout-s>
set -uo pipefail
LIST=$1; N=$2; TMO=$3; OUT=/out
mkdir -p "$OUT/junit" "$OUT/logs" "$OUT/state"
cd /work
python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))" \
  | tee "$OUT/state/device.txt"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
run_one() {
  local f=$1 wid=$2 key t0 t1 rc
  key=$(echo "$f" | sed 's#/#__#g; s#\.py$##')
  export HOME=/tmp/h$wid TORCHINDUCTOR_CACHE_DIR=/tmp/h$wid/inductor TRITON_CACHE_DIR=/tmp/h$wid/triton \
         B12X_COMPILE_CACHE_DIR=/tmp/h$wid/b12x-cc
  mkdir -p "$HOME"
  t0=$(date +%s%N)
  timeout -k 30 "$TMO" python3 -m pytest -rA --durations=0 -p no:cacheprovider -o junit_family=xunit1 \
    --junitxml="$OUT/junit/$key.xml" "$f" > "$OUT/logs/$key.log" 2>&1
  rc=$?
  t1=$(date +%s%N)
  awk -v f="$f" -v rc="$rc" -v a="$t0" -v b="$t1" 'BEGIN{printf "%s\t%s\t%.1f\n", f, rc, (b-a)/1e9}' >> "$OUT/state/results.tsv"
}
# Resume: files already in results.tsv are not run again.
touch "$OUT/state/results.tsv"
grep -v -x -F -f <(cut -f1 "$OUT/state/results.tsv") "$LIST" > "$OUT/state/queue.txt" || true
echo "queue: $(wc -l < "$OUT/state/queue.txt") files, $N workers, ${TMO}s per file"
worker() {
  local wid=$1 f
  while :; do
    f=$(flock "$OUT/state/queue.lock" bash -c "head -n1 '$OUT/state/queue.txt'; sed -i 1d '$OUT/state/queue.txt'")
    [ -z "$f" ] && break
    run_one "$f" "$wid"
  done
}
for i in $(seq 1 "$N"); do worker "$i" & done
wait
awk -F'\t' '{n++; if ($2 != 0 && $2 != 5) bad++} END {printf "%d files run, %d with failures, errors or timeouts\n", n, bad}' \
  "$OUT/state/results.tsv" | tee "$OUT/state/summary.txt"
awk -F'\t' '$2 != 0 && $2 != 5 {exit 1}' "$OUT/state/results.tsv"
