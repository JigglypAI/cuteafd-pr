"""MPS launcher: two coordinators on one RTX through CUDA MPS.

CPU-only. The MPS daemon is a stub `nvidia-cuda-mps-control` on PATH; the GPU
selector runs against the shared fake `nvidia-smi`; `release_load_config` runs
the real library. No container, host or GPU is contacted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from launcher_sandbox import fake_gpus, fake_nvidia_smi

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts" / "lib" / "release-common.sh"
MPS = ROOT / "scripts" / "launch" / "mps.sh"
SELECTOR = ROOT / "scripts" / "lib" / "coordinator-gpus.py"
EXAMPLES = ROOT / "examples" / "configs"

BASE = """MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017
MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170
SPECULATOR=dspark
POOL_TOKENS=auto
VISION=spark
RTX_GPUS=1
COORDINATOR_GPUS=0
GPU_MEMORY_CAP=47.5GiB
MPS=on
SPARK_COUNT=4
SPARK_0_HOST=h0
SPARK_1_HOST=h1
SPARK_2_HOST=h2
SPARK_3_HOST=h3
SPARK_0_LANE_A=10.0.0.1
SPARK_1_LANE_A=10.0.0.2
SPARK_2_LANE_A=10.0.0.3
SPARK_3_LANE_A=10.0.0.4
"""


def _load(tmp_path: Path, extra: str = "", drop: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    lines = [line for line in (BASE + extra).splitlines()
             if not any(line.startswith(f"{key}=") for key in drop)]
    config = tmp_path / "mps.config"
    config.write_text("\n".join(lines) + "\n")
    return subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_load_config "$1"', "test", str(config)],
        cwd=ROOT, capture_output=True, text=True, timeout=30)


# --- the daemon control script ----------------------------------------------

CONTROL_STUB = """#!/usr/bin/env bash
set -euo pipefail
state="${MOCK_MPS_STATE:?}"
case "${1:-}" in
  -d) mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"; : > "$CUDA_MPS_PIPE_DIRECTORY/control"
      printf 'running\\n' > "$state"; exit 0 ;;
esac
command="$(cat)"
case "$command" in
  quit) printf 'stopped\\n' > "$state"; exit 0 ;;
  get_default_active_thread_percentage) [[ "$(cat "$state")" == running ]] || exit 1; echo 50 ;;
  *) exit 1 ;;
esac
"""


def _mps(tmp_path: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    control = bin_dir / "nvidia-cuda-mps-control"
    control.write_text(CONTROL_STUB)
    control.chmod(0o755)
    state = tmp_path / "state"
    if not state.exists():
        state.write_text("stopped\n")
    pipe = tmp_path / "pipe"
    return subprocess.run(
        ["bash", str(MPS), *args], capture_output=True, text=True, timeout=30,
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
             "MOCK_MPS_STATE": str(state), "MPS_PIPE_DIRECTORY": str(pipe),
             "MPS_LOG_DIRECTORY": str(tmp_path / "log"), **(env or {})})


def test_mps_start_status_stop_are_idempotent(tmp_path: Path) -> None:
    started = _mps(tmp_path, "start")
    assert started.returncode == 0, started.stderr
    assert started.stdout.startswith("MPS OK ")
    again = _mps(tmp_path, "start")
    assert again.returncode == 0 and "already running" in again.stdout
    assert _mps(tmp_path, "status").returncode == 0
    stopped = _mps(tmp_path, "stop")
    assert stopped.returncode == 0 and stopped.stdout.startswith("MPS STOPPED ")
    assert _mps(tmp_path, "stop").returncode == 0
    assert _mps(tmp_path, "status").returncode == 1


def test_mps_env_prints_the_client_variables(tmp_path: Path) -> None:
    result = _mps(tmp_path, "env", env={"MPS_ACTIVE_THREAD_PERCENTAGE": "40",
                                        "MPS_DEVICE_MEM_LIMIT": "47.5GiB"})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert f"CUDA_MPS_PIPE_DIRECTORY={tmp_path / 'pipe'}" in lines
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=40" in lines
    assert "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=51002736640" in lines


def test_mps_refuses_an_unknown_verb(tmp_path: Path) -> None:
    result = _mps(tmp_path, "bogus")
    assert result.returncode == 2 and "usage:" in result.stderr


# --- config validation ------------------------------------------------------

def _mps_block() -> str:
    """The V4.1 launch path's MPS validation block, run against a loaded config."""
    text = (ROOT / "scripts/launch/run-family.sh").read_text()
    start = text.index('v41_mps="$(get MPS off)"')
    end = text.index('\nfi\n', text.index('[[ -z "$v41_mps_limit" ]]', start)) + len('\nfi\n')
    return text[start:end]


def _validate(tmp_path: Path, extra: str = "", drop: tuple[str, ...] = (),
              dry_run: int = 1) -> subprocess.CompletedProcess[str]:
    lines = [line for line in (BASE + extra).splitlines()
             if not any(line.startswith(f"{key}=") for key in drop)]
    config = tmp_path / "mps.config"
    config.write_text("\n".join(lines) + "\n")
    script = (f'set -euo pipefail\ndry_run={dry_run}\nsource scripts/lib/release-common.sh\nrelease_load_config "$1"\n'
              'declare -A cfg cfg_file=()\n'
              'while IFS="=" read -r key value; do cfg[$key]="$value"; done < <(grep -E "^[A-Z_0-9]+=" "$1")\n'
              'get() { printf \'%s\' "${cfg[$1]:-${2:-}}"; }\n'
              + _mps_block() + '\nprintf "MPS=%s THREADS=%s PIPE=%s\\n" "$v41_mps" "$v41_mps_threads" "$v41_mps_pipe"\n')
    return subprocess.run(["bash", "-c", script, "test", str(config)],
                          cwd=ROOT, capture_output=True, text=True, timeout=30)


def test_mps_keys_load(tmp_path: Path) -> None:
    result = _load(tmp_path, "MPS_ACTIVE_THREAD_PERCENTAGE=50\nMPS_PIPE_DIRECTORY=/tmp/nvidia-mps\n")
    assert result.returncode == 0, result.stderr


def test_mps_on_requires_a_per_replica_cap(tmp_path: Path) -> None:
    result = _validate(tmp_path, drop=("GPU_MEMORY_CAP",))
    assert result.returncode == 2
    assert "MPS=on requires GPU_MEMORY_CAP" in result.stderr


def test_mps_on_refuses_two_rtx(tmp_path: Path) -> None:
    result = _validate(tmp_path, "RTX_GPUS=2\n")
    assert result.returncode == 2
    assert "MPS=on shares one RTX" in result.stderr


@pytest.mark.parametrize("value", ["0", "101", "half"])
def test_mps_thread_percentage_is_bounded(tmp_path: Path, value: str) -> None:
    result = _validate(tmp_path, f"MPS_ACTIVE_THREAD_PERCENTAGE={value}\n")
    assert result.returncode == 2
    assert "MPS_ACTIVE_THREAD_PERCENTAGE must be in 1..100" in result.stderr


def test_mps_pipe_directory_must_be_absolute(tmp_path: Path) -> None:
    result = _validate(tmp_path, "MPS_PIPE_DIRECTORY=relative/pipe\n")
    assert result.returncode == 2
    assert "MPS_PIPE_DIRECTORY must be an absolute path" in result.stderr


def test_mps_off_needs_no_cap(tmp_path: Path) -> None:
    result = _validate(tmp_path, "MPS=off\n", drop=("GPU_MEMORY_CAP",))
    assert result.returncode == 0, result.stderr
    assert "MPS=off" in result.stdout


def test_mps_launch_requires_the_control_pipe(tmp_path: Path) -> None:
    result = _validate(tmp_path, "MPS_PIPE_DIRECTORY=/nonexistent/mps-pipe\n", dry_run=0)
    assert result.returncode == 2
    assert "requires the control pipe directory" in result.stderr


# --- the GPU selector's MPS budget -----------------------------------------

def _selector(tmp_path: Path, *args: str, gpus=None) -> subprocess.CompletedProcess[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake_nvidia_smi(tmp_path)
    env = {**os.environ, "FAKE_GPUS": json.dumps(gpus if gpus is not None else fake_gpus(2))}
    return subprocess.run([sys.executable, str(SELECTOR), "--nvidia-smi", str(tmp_path / "nvidia-smi"), *args],
                          capture_output=True, text=True, env=env, timeout=30)


def test_select_mps_budgets_the_cap_not_live_free_memory(tmp_path: Path) -> None:
    # Both cards are nearly full (5 GiB free) but each replica's 47.5 GiB cap fits.
    gpus = fake_gpus(2, free_mib=5 << 10)
    common = ("select", "--mode", "2", "--concurrency", "64", "--max-context-tokens", "auto",
              "--retained-turns", "20", "--minimum-expert-layers", "1",
              "--gpu-memory-cap", "47.5GiB")
    without = _selector(tmp_path / "a", *common, gpus=gpus)
    assert without.returncode != 0, "live free memory must refuse a nearly full card"
    with_mps = _selector(tmp_path / "b", *common, "--mps", gpus=gpus)
    assert with_mps.returncode == 0, with_mps.stderr
    assert json.loads(with_mps.stdout)["count"] == 2


def test_admit_budget_holds_a_shared_device(tmp_path: Path) -> None:
    deployment = tmp_path / "plan.json"
    deployment.write_text(json.dumps({"spark_ranks": 4, "spark_expert_world": 4, "memory_layout": {"devices": [
        {"kind": "rtx", "index": 0, "items": [{"category": "weights", "bytes": 20 << 30},
                                               {"category": "experts", "bytes": 10 << 30},
                                               {"category": "kv", "bytes": 10 << 30}]}]}}))
    gpus = fake_gpus(1, free_mib=5 << 10)
    uuid = gpus[0]["uuid"]
    without = _selector(tmp_path / "a", "admit", "--uuids", uuid, "--deployment", str(deployment), gpus=gpus)
    assert without.returncode != 0, "live free memory must refuse a nearly full card"
    with_budget = _selector(tmp_path / "b", "admit", "--uuids", uuid, "--deployment", str(deployment),
                            "--budget", "47.5GiB", gpus=gpus)
    assert with_budget.returncode == 0, with_budget.stderr


# --- the two example configs ------------------------------------------------

@pytest.mark.parametrize("name,instance,port,expert_port", [
    ("deepseek-v41-mps44-a.config", "mps44a", "8813", "20160"),
    ("deepseek-v41-mps44-b.config", "mps44b", "8814", "20161"),
])
def test_mps44_example_configs_load(tmp_path: Path, name: str, instance: str, port: str, expert_port: str) -> None:
    text = (EXAMPLES / name).read_text().replace("REPLACE-ME-spark-", "spark-")
    config = tmp_path / name
    config.write_text(text)
    result = subprocess.run(
        ["bash", "-euc", 'source scripts/lib/release-common.sh; release_load_config "$1"; '
         'printf "%s %s %s %s %s %s\\n" "$INSTANCE" "$ADDR" "$EXPERT_PORT" "$GPU_MEMORY_CAP" "$MPS" "$SPARK_COUNT"',
         "test", str(config)], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [instance, f"0.0.0.0:{port}", expert_port, "47.5GiB", "on", "4"]


# --- the coordinator's MPS client environment -------------------------------

def _mps_env_block() -> str:
    text = (ROOT / "scripts/launch/run-family.sh").read_text()
    start = text.index("mps_env_args=() mps_mount_args=()")
    end = text.index("\nfi\n", start) + len("\nfi\n")
    return text[start:end]


def test_mps_env_reaches_the_coordinator_with_the_cap_as_the_limit(tmp_path: Path) -> None:
    script = ('set -euo pipefail\nsource scripts/lib/release-common.sh\n'
              'v41_mps=on; v41_mps_pipe=/tmp/nvidia-mps; v41_mps_threads=50; v41_mps_limit=\n'
              'GPU_MEMORY_CAP=47.5GiB\n'
              'get() { printf "%s" "${!1:-${2:-}}"; }\n'
              + _mps_env_block() +
              '\nprintf "env=%s\\n" "${mps_env_args[*]}"\nprintf "mount=%s\\n" "${mps_mount_args[*]}"\n')
    result = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps" in lines[0]
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50" in lines[0]
    assert "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=51002736640" in lines[0]
    assert lines[1] == "mount=-v /tmp/nvidia-mps:/tmp/nvidia-mps"


def test_mps_off_adds_no_client_environment(tmp_path: Path) -> None:
    script = ('set -euo pipefail\nsource scripts/lib/release-common.sh\n'
              'v41_mps=off; v41_mps_pipe=/tmp/nvidia-mps; v41_mps_threads=50; v41_mps_limit=\n'
              'GPU_MEMORY_CAP=47.5GiB\n'
              'get() { printf "%s" "${!1:-${2:-}}"; }\n'
              + _mps_env_block() +
              '\nprintf "env=%s mount=%s\\n" "${mps_env_args[*]:-}" "${mps_mount_args[*]:-}"\n')
    result = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "env= mount="
