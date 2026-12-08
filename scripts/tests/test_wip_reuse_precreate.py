"""wip.sh reuse of a stopped coordinator container pre-creates its bind sources."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Stub docker: a stopped, up-to-date container; `start` fails like Docker when a
# bind source is missing. The label/image/user/mount probes all answer "matches".
DOCKER = r'''#!/usr/bin/env bash
state="$STUB_DIR/state"
case "$1" in
  image) echo sha-img ;;
  container) exit 0 ;;
  start)
    echo start >>"$STUB_DIR/calls"
    [ -d "$STUB_HOME" ] || { echo "bind source path does not exist: $STUB_HOME" >&2; exit 125; }
    echo running >"$state" ;;
  exec) exit 0 ;;
  inspect)
    case "$*" in
      *Config.User*) echo "$(id -u):$(id -g)" ;;
      *build-caches*) echo "on:abc123" ;;
      *.Image*) echo sha-img ;;
      *Mounts*) echo "$STUB_MOUNT" ;;
      *State.Running*) cat "$state" 2>/dev/null || echo false ;;
    esac ;;
esac
'''


def test_reused_stopped_container_gets_missing_home_before_start(tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    docker = stub / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    wip_root = tmp_path / "wip"
    wip_root.mkdir()
    caches = tmp_path / "caches"
    home = wip_root / "container-home"  # deleted since the container was created
    func = subprocess.run(
        ["awk", "/^ensure_local_container\\(\\) \\{/,/^}/", str(ROOT / "wip.sh")],
        check=True, capture_output=True, text=True,
    ).stdout
    script = (
        f'set -euo pipefail\nsource "{ROOT}/scripts/build/build-caches.sh"\n'
        f'source "{ROOT}/scripts/lib/cdi-gpus.sh"\n'
        "release_die() { echo \"$*\" >&2; exit 1; }\n"
        "wip_container_gpu_ok() { return 0; }\n"
        f"{func}\nensure_local_container\n"
    )
    env = {
        **os.environ,
        "PATH": f"{stub}:{os.environ['PATH']}",
        "STUB_DIR": str(stub), "STUB_HOME": str(home), "STUB_MOUNT": str(wip_root),
        "CUTEAFD_CACHE_ROOT": str(caches),
        "COORDINATOR_DOCKER_DEV": "img", "coordinator_container": "wip-test",
        "wip_mount_root": str(wip_root), "wip_toolchain_hash": "abc123",
    }
    (stub / "state").write_text("false\n")
    assert not home.exists()
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert home.is_dir() and (home / "cargo").is_dir()
    assert (stub / "calls").read_text() == "start\n"
