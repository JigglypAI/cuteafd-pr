#!/usr/bin/env bash
# test_spark_expert_cpuset.sh — the expert CPU pin and memory.low launcher keys.
#
# SPARK_EXPERT_CPUSET pins the expert to the 10 Cortex-X925 (3.9 GHz) cores 5-9,15-19 so the
# build/test containers (0-4,10-14, the A725s) can never schedule on the engine's cores.
# SPARK_EXPERT_MEMORY_LOW persists memory.low on the expert's cgroup at launch. Both are
# off-switchable (off|0|empty). This test proves the default, the off-switch and the write.
set -uo pipefail

HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/../lib/release-common.sh"

pass=0; total=0
ck() { # NAME WANT GOT
  total=$((total + 1))
  if [ "$2" = "$3" ]; then
    pass=$((pass + 1)); printf 'PASS %s\n' "$1"
  else
    printf 'FAIL %s (want %q, got %q)\n' "$1" "$2" "$3"
  fi
}

ck 'default pins the X925 cores' '--cpuset-cpus=5-9,15-19' "$(release_spark_expert_cpuset 5-9,15-19)"
ck 'off removes the pin' '' "$(release_spark_expert_cpuset off)"
ck '0 removes the pin' '' "$(release_spark_expert_cpuset 0)"
ck 'empty removes the pin' '' "$(release_spark_expert_cpuset '')"
ck 'a custom set is passed through' '--cpuset-cpus=0-4,10-14' "$(release_spark_expert_cpuset 0-4,10-14)"

# memory.low: a fake docker + a temp cgroup root (RELEASE_CGROUP_ROOT is the test hook).
tmp=$(mktemp -d "${TMPDIR:-/tmp}/test-expert-cpuset.XXXXXX") || { echo "setup: no temp dir" >&2; exit 2; }
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/cg/system.slice/docker-abc123.scope"
printf '#!/usr/bin/env bash\nprintf abc123\n' >"$tmp/bin/docker"
chmod +x "$tmp/bin/docker"
: >"$tmp/cg/system.slice/docker-abc123.scope/memory.low"

PATH="$tmp/bin:$PATH" RELEASE_CGROUP_ROOT="$tmp/cg" release_spark_expert_memory_low cuteafd-spark-expert-x 40G
ck 'memory.low is written' '40G' "$(cat "$tmp/cg/system.slice/docker-abc123.scope/memory.low")"

: >"$tmp/cg/system.slice/docker-abc123.scope/memory.low"
PATH="$tmp/bin:$PATH" RELEASE_CGROUP_ROOT="$tmp/cg" release_spark_expert_memory_low cuteafd-spark-expert-x off
ck 'memory.low off writes nothing' '' "$(cat "$tmp/cg/system.slice/docker-abc123.scope/memory.low")"

printf 'TEST: %s/%s pass\n' "$pass" "$total"
[ "$pass" -eq "$total" ]
