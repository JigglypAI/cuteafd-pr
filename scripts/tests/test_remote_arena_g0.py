"""Pure-CPU unit tests for scripts/bench/remote-arena-g0.py (fleet plan, leases, dry-run, teardown)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench/remote-arena-g0.py"


def load_module():
    spec = importlib.util.spec_from_file_location("remote_arena_g0", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_canonical_lock_order_and_lease_enforcement():
    mod = load_module()
    assert mod.required_hardware_locks(["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"], 0) == [
        "sparks",
        "gpu0",
        "rhea",
        "moa",
    ]
    assert mod.required_hardware_locks(["ostrich", "moa"], 1) == ["sparks", "gpu1", "moa"]
    assert mod.required_hardware_locks(["rhea"], 0) == ["gpu0", "rhea"]

    with pytest.raises(ValueError, match="unknown Spark host"):
        mod.required_hardware_locks(["unknown-spark"], 0)

    # Exact lease match passes.
    mod.check_enclosing_lease(
        ["sparks", "gpu0", "rhea", "moa"],
        env={"PEERSWARM_LOCKS_HELD": "sparks,gpu0,rhea,moa"},
    )
    # Missing lock fails closed with exact missing lock name.
    with pytest.raises(RuntimeError, match="missing required PeerSwarm hardware locks"):
        mod.check_enclosing_lease(
            ["sparks", "gpu0", "rhea", "moa"],
            env={"PEERSWARM_LOCKS_HELD": "sparks,gpu1,rhea"},
        )


def test_dry_run_builds_complete_six_spark_rdma_plan_without_locks(tmp_path: Path):
    out_dir = tmp_path / "g0-plan"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--wip-slot",
            "agy-m2a-hw-460",
            "--cache-root",
            "/caches",
            "--cuda-device",
            "0",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PEERSWARM_LOCKS_HELD": ""},
    )
    plan = json.loads(result.stdout)
    assert plan["mode"] == "rdma"
    assert plan["required_locks"] == ["sparks", "gpu0", "rhea", "moa"]
    assert plan["lease_command"][:6] == [
        "peerswarm",
        "resource",
        "exec",
        "--locks",
        "sparks,gpu0,rhea,moa",
        "--max-run",
    ]
    assert len(plan["targets"]) == 6
    assert [t["host"] for t in plan["targets"]] == [
        "ostrich",
        "dodo",
        "emu",
        "kiwi",
        "rhea",
        "moa",
    ]
    assert [t["fabric_ip"] for t in plan["targets"]] == [
        "10.55.0.1",
        "10.55.0.2",
        "10.55.0.3",
        "10.55.0.4",
        "10.55.0.5",
        "10.55.0.6",
    ]
    # Coordinator command exercises all 4 suites, exact write-limits, and all 6 peers.
    coord = plan["coordinator_command"]
    assert coord[0] == "/caches/wip-roots/agy-m2a-hw-460/coordinator/workspace/.cuteafd-wip/cuteafd"
    assert "bench-remote-arena" in coord
    assert "--peers" in coord
    peers_arg = coord[coord.index("--peers") + 1]
    assert peers_arg == (
        "10.55.0.1:18760,10.55.0.2:18761,10.55.0.3:18762,"
        "10.55.0.4:18763,10.55.0.5:18764,10.55.0.6:18765"
    )
    assert coord[coord.index("--write-limits") + 1] == "1048576,2097152,unbounded"
    assert coord[coord.index("--engram-batches") + 1] == "4,256,11008"
    assert coord[coord.index("--kv-sizes") + 1] == "41984,91136"
    assert coord[coord.index("--rank-counts") + 1] == "1,2,6"
    # Every Spark SSH command sets ulimit -l unlimited and remote timeout watchdog.
    for host in ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"):
        ssh_cmd = plan["spark_commands"][host]
        assert ssh_cmd[0] == "ssh"
        assert host in ssh_cmd
        assert "ulimit -l unlimited" in ssh_cmd[-1]
        assert "timeout --signal=TERM --kill-after=5s" in ssh_cmd[-1]
        assert "bench-remote-arena --mode server" in ssh_cmd[-1]
    # Dry-run creates zero side-effect directories.
    assert not out_dir.exists()


def test_dry_run_containerized_spark_commands_and_mock_plan(tmp_path: Path):
    mod = load_module()
    parser = mod.build_parser()

    args = parser.parse_args(
        [
            "--hosts",
            "ostrich,moa",
            "--wip-slot",
            "agy-m2a-hw-460",
            "--cache-root",
            "/caches",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--cuda-device",
            "1",
            "--arena-bytes",
            str(1 << 30),
            "--output-dir",
            str(tmp_path / "c-out"),
        ]
    )
    plan = mod.build_fleet_plan(args, session_id="sess42")
    assert plan.required_locks == ["sparks", "gpu1", "moa"]
    assert "docker run --rm --name cuteafd-g0-sess42-r0" in plan.spark_commands["ostrich"][-1]
    assert "--device=/dev/infiniband" in plan.spark_commands["ostrich"][-1]
    assert "docker rm -f cuteafd-g0-sess42-r0" in plan.spark_cleanup_commands["ostrich"][-1]

    mock_args = parser.parse_args(
        [
            "--mock",
            "--mock-ranks",
            "2",
            "--coordinator-bin",
            "/tmp/fake-cuteafd",
            "--output-dir",
            str(tmp_path / "m-out"),
        ]
    )
    mock_plan = mod.build_fleet_plan(mock_args, session_id="mock1")
    assert mock_plan.mode == "mock"
    assert mock_plan.required_locks == []
    assert "--mock" in mock_plan.coordinator_command
    assert "--peers" not in mock_plan.coordinator_command


def test_managed_fleet_readiness_and_clean_teardown_on_client_failure(tmp_path: Path):
    """Proves remote servers are cleanly reaped with zero orphan processes even when client crashes."""
    mod = load_module()
    fake_server = tmp_path / "fake_server.py"
    fake_server.write_text(
        "import json, signal, sys, time\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('REMOTE_ARENA_G0_READY ' + json.dumps({'rank': int(sys.argv[1]), 'pid': 1}), flush=True)\n"
        "while running:\n"
        "    time.sleep(0.05)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_failing_client = tmp_path / "fake_client.py"
    fake_failing_client.write_text("import sys; sys.exit(7)\n", encoding="utf-8")

    targets = [
        mod.SparkTarget(rank=0, host="ostrich", fabric_ip="127.0.0.1", port=18760, container_name="c0"),
        mod.SparkTarget(rank=1, host="dodo", fabric_ip="127.0.0.1", port=18761, container_name="c1"),
    ]
    plan = mod.FleetPlan(
        mode="rdma",
        session_id="test-teardown",
        required_locks=["sparks", "gpu0"],
        lease_command=[],
        cuda_device=0,
        suites="all",
        arena_bytes=2 * 1024 * 1024,
        targets=targets,
        spark_commands={
            "ostrich": [sys.executable, str(fake_server), "0"],
            "dodo": [sys.executable, str(fake_server), "1"],
        },
        spark_cleanup_commands={},
        coordinator_command=[sys.executable, str(fake_failing_client)],
        output_dir=str(tmp_path / "out"),
    )

    t0 = time.monotonic()
    rc = mod.run_plan(plan, startup_timeout_s=5.0)
    elapsed = time.monotonic() - t0
    assert rc == 7
    assert elapsed < 10.0

    exits = json.loads((tmp_path / "out" / "spark-exit-codes.json").read_text())
    assert exits == {"ostrich": 0, "dodo": 0}
    assert (tmp_path / "out" / "fleet-plan.json").is_file()
