"""wip.sh reuse of a stopped coordinator container pre-creates its bind sources."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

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
    [ -d "$STUB_HOME" ] && [ -d "$STUB_FALLBACK" ] || { echo "bind source path does not exist: $STUB_HOME" >&2; exit 125; }
    echo running >"$state" ;;
  exec) exit 0 ;;
  inspect)
    case "$*" in
      *Config.User*) echo "$(id -u):$(id -g)" ;;
      *build-caches*) echo "on:abc123" ;;
      *.Image*) echo sha-img ;;
      *'"bind"'*) printf '%s\n' $STUB_BINDS ;;
      *Mounts*) echo "$STUB_MOUNT" ;;
      *State.Running*) cat "$state" 2>/dev/null || echo false ;;
    esac ;;
esac
'''


def run(tmp_path, binds, home, fallback, caches, wip_root):
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    docker = stub / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    func = subprocess.run(
        ["awk", "/^ensure_local_container\\(\\) \\{/,/^}/", str(ROOT / "wip.sh")],
        check=True, capture_output=True, text=True,
    ).stdout
    script = (
        f'set -euo pipefail\nrepo_root="{ROOT}"\nsource "{ROOT}/scripts/build/build-caches.sh"\n'
        f'source "{ROOT}/scripts/lib/cdi-gpus.sh"\nsource "{ROOT}/scripts/lib/peerswarm.sh"\n'
        "release_die() { echo \"$*\" >&2; exit 1; }\n"
        "wip_container_gpu_ok() { return 0; }\n"
        f"{func}\nensure_local_container\n"
    )
    env = {
        **minimal_env(),
        "PATH": f"{stub}:{os.environ['PATH']}",
        "STUB_DIR": str(stub), "STUB_HOME": str(home), "STUB_FALLBACK": str(fallback),
        "STUB_MOUNT": str(wip_root), "STUB_BINDS": " ".join(str(b) for b in binds),
        "CUTEAFD_CACHE_ROOT": str(caches),
        "COORDINATOR_DOCKER_DEV": "img", "coordinator_container": "wip-test",
        "wip_mount_root": str(wip_root), "wip_toolchain_hash": "abc123",
    }
    (stub / "state").write_text("false\n")
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True), stub


def test_reuse_recreates_recorded_binds_not_a_fresh_plan(tmp_path):
    # The container was made with caches off: its sources are per-build fallback
    # directories. The caller's env now plans persistent caches elsewhere.
    wip_root = tmp_path / "wip"
    wip_root.mkdir()
    caches = tmp_path / "caches"
    home = wip_root / "container-home"  # deleted since the container was created
    fallback = wip_root / "cache" / "cold-1" / "cargo-registry"
    result, stub = run(tmp_path, [home, fallback, wip_root], home, fallback, caches, wip_root)
    assert result.returncode == 0, result.stderr
    assert home.is_dir() and fallback.is_dir()
    assert not caches.exists(), "a fresh plan's directories must not be created"
    assert (stub / "calls").read_text() == "start\n"


def test_reuse_refuses_missing_bind_outside_roots(tmp_path):
    wip_root = tmp_path / "wip"
    wip_root.mkdir()
    outside = tmp_path / "elsewhere" / "x"
    result, stub = run(tmp_path, [outside], wip_root, wip_root, tmp_path / "caches", wip_root)
    assert result.returncode != 0
    assert "outside the cache and WIP roots" in result.stderr
    assert not outside.exists() and not (stub / "calls").exists()


def test_reuse_refuses_unwritable_bind(tmp_path):
    wip_root = tmp_path / "wip"
    wip_root.mkdir()
    ro = wip_root / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        result, stub = run(tmp_path, [ro], wip_root, wip_root, tmp_path / "caches", wip_root)
    finally:
        ro.chmod(0o700)
    assert result.returncode != 0 and "not owned/writable" in result.stderr
    assert not (stub / "calls").exists()


def test_reuse_skips_existing_file_bind(tmp_path):
    wip_root = tmp_path / "wip"
    wip_root.mkdir()
    wrapper = wip_root / "kache"
    wrapper.write_text("#!/bin/sh\n")
    result, stub = run(tmp_path, [wrapper], wip_root, wip_root, tmp_path / "caches", wip_root)
    assert result.returncode == 0, result.stderr
    assert (stub / "calls").read_text() == "start\n"
