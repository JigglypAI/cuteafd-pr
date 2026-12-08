"""Pure-CPU unit tests for scripts/bench/remote-arena-g0.py (fleet plan, leases, dry-run, teardown)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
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
    assert plan["control_transport"] == "ssh_tunnel"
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
    assert all(t["control_tunneled"] is True for t in plan["targets"])
    # Coordinator command exercises all 4 suites, exact write-limits, and loopback SSH-tunneled peers.
    coord = plan["coordinator_command"]
    assert coord[0] == "/caches/wip-roots/agy-m2a-hw-460/coordinator/workspace/.cuteafd-wip/cuteafd"
    assert "bench-remote-arena" in coord
    assert "--peers" in coord
    peers_arg = coord[coord.index("--peers") + 1]
    assert peers_arg == (
        "127.0.0.1:18760,127.0.0.1:18761,127.0.0.1:18762,"
        "127.0.0.1:18763,127.0.0.1:18764,127.0.0.1:18765"
    )
    assert coord[coord.index("--write-limits") + 1] == "1048576,2097152,unbounded"
    assert coord[coord.index("--engram-batches") + 1] == "4,256,11008"
    assert coord[coord.index("--kv-sizes") + 1] == "41984,91136"
    assert coord[coord.index("--rank-counts") + 1] == "1,2,6"
    # Every Spark SSH command binds responder strictly to 127.0.0.1 behind an ssh -L tunnel,
    # sets ulimit -l unlimited and remote timeout watchdog, and keeps cleanup forwarding-free.
    for rank, host in enumerate(("ostrich", "dodo", "emu", "kiwi", "rhea", "moa")):
        port = 18760 + rank
        fabric_ip = f"10.55.0.{rank + 1}"
        ssh_cmd = plan["spark_commands"][host]
        assert ssh_cmd[0] == "ssh"
        assert host in ssh_cmd
        assert "-L" in ssh_cmd
        assert ssh_cmd[ssh_cmd.index("-L") + 1] == f"127.0.0.1:{port}:127.0.0.1:{port}"
        assert "ClearAllForwardings=no" in ssh_cmd
        assert "ClearAllForwardings=yes" not in ssh_cmd
        assert "ExitOnForwardFailure=yes" in ssh_cmd
        assert "ForwardAgent=no" in ssh_cmd
        assert "ForwardX11=no" in ssh_cmd
        assert "ulimit -l unlimited" in ssh_cmd[-1]
        assert "timeout --signal=TERM --kill-after=5s" in ssh_cmd[-1]
        assert f"bench-remote-arena --mode server --listen 127.0.0.1:{port}" in ssh_cmd[-1]
        assert fabric_ip not in ssh_cmd[-1]

        cleanup_cmd = plan["spark_cleanup_commands"][host]
        assert "-L" not in cleanup_cmd
        assert "ClearAllForwardings=yes" in cleanup_cmd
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
    assert plan.control_transport == "ssh_tunnel"
    assert plan.required_locks == ["sparks", "gpu1", "moa"]
    ostrich_ssh = plan.spark_commands["ostrich"]
    assert "-L" in ostrich_ssh
    assert ostrich_ssh[ostrich_ssh.index("-L") + 1] == "127.0.0.1:18760:127.0.0.1:18760"
    assert "ExitOnForwardFailure=yes" in ostrich_ssh
    assert "docker run --rm --name cuteafd-g0-sess42-r0" in ostrich_ssh[-1]
    assert "--gpus all" in ostrich_ssh[-1]
    assert "--listen 127.0.0.1:18760" in ostrich_ssh[-1]
    assert "--device=/dev/infiniband" in ostrich_ssh[-1]
    assert "docker rm -f cuteafd-g0-sess42-r0" in plan.spark_cleanup_commands["ostrich"][-1]
    assert "-L" not in plan.spark_cleanup_commands["ostrich"]
    assert plan.coordinator_command[plan.coordinator_command.index("--peers") + 1] == (
        "127.0.0.1:18760,127.0.0.1:18761"
    )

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
    assert mock_plan.control_transport == "mock"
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


def test_lease_command_replays_exact_displayed_plan_with_all_effective_options(
    tmp_path: Path, monkeypatch
):
    """Finding #1: advertised lease command must preserve every effective CLI option."""
    mod = load_module()
    parser = mod.build_parser()

    argv = [
        "--hosts",
        "ostrich,rhea",
        "--peer-ips",
        "10.99.0.11,10.99.0.15",
        "--base-port",
        "24500",
        "--cuda-device",
        "1",
        "--suites",
        "decisive,write-inflight-ab",
        "--arena-bytes",
        str(2 * (1 << 30)),
        "--qps",
        "8",
        "--window",
        "128",
        "--warmup",
        "2",
        "--repeats",
        "7",
        "--engram-batches",
        "4,64",
        "--kv-sizes",
        "41984",
        "--kv-batch",
        "512",
        "--rank-counts",
        "1,2",
        "--write-limits",
        "1MiB,unbounded",
        "--timeout-ms",
        "90000",
        "--max-run-seconds",
        "900",
        "--startup-timeout-s",
        "25.5",
        "--output-dir",
        str(tmp_path / "replay-out"),
        "--wip-slot",
        "agy-custom",
        "--cache-root",
        "/custom-caches",
        "--coordinator-bin",
        "/override/bin/cuteafd",
        "--spark-image",
        "cuteafd-spark-custom",
        "--rdma-device",
        "mlx5_2",
        "--rdma-port",
        "2",
        "--gid-index",
        "5",
        "--spark-rdma-device",
        "mlx5_1",
        "--spark-rdma-port",
        "1",
        "--spark-gid-index",
        "4",
        "--sysfs-root",
        "/fake-sys",
        "--skip-gpu-probe",
        "--dry-run",
        "--allow-unleased",
    ]
    args = parser.parse_args(argv)
    plan = mod.build_fleet_plan(args, session_id="replay-sess-1")
    # Explicit --peer-ips selects direct-connect mode (no -L tunnel, ClearAllForwardings=yes).
    assert plan.control_transport == "direct"
    assert plan.coordinator_command[plan.coordinator_command.index("--peers") + 1] == (
        "10.99.0.11:24500,10.99.0.15:24501"
    )
    assert "-L" not in plan.spark_commands["ostrich"]
    assert "ClearAllForwardings=yes" in plan.spark_commands["ostrich"]
    assert "--listen 10.99.0.11:24500" in plan.spark_commands["ostrich"][-1]

    sep = plan.lease_command.index("--")
    self_cmd = plan.lease_command[sep + 1 :]
    assert self_cmd[:2] == ["python3", "scripts/bench/remote-arena-g0.py"]
    assert "--dry-run" not in self_cmd
    assert "--allow-unleased" not in self_cmd
    for expected_flag in (
        "--peer-ips",
        "--base-port",
        "--write-limits",
        "--rdma-device",
        "--rdma-port",
        "--gid-index",
        "--spark-rdma-device",
        "--spark-rdma-port",
        "--spark-gid-index",
        "--cache-root",
        "--coordinator-bin",
        "--skip-gpu-probe",
    ):
        assert expected_flag in self_cmd

    replayed_args = parser.parse_args(self_cmd[2:])
    replayed_plan = mod.build_fleet_plan(replayed_args, session_id="replay-sess-1")
    assert replayed_plan == plan

    # Also verify default SSH-tunneled mode (no --peer-ips) replays identically!
    tunneled_args = parser.parse_args(
        [
            "--hosts",
            "ostrich,rhea",
            "--base-port",
            "24600",
            "--wip-slot",
            "agy-custom",
            "--cache-root",
            "/custom-caches",
            "--output-dir",
            str(tmp_path / "tunneled-replay-out"),
            "--dry-run",
        ]
    )
    tunneled_plan = mod.build_fleet_plan(tunneled_args, session_id="replay-tunnel-1")
    assert tunneled_plan.control_transport == "ssh_tunnel"
    assert tunneled_plan.coordinator_command[
        tunneled_plan.coordinator_command.index("--peers") + 1
    ] == "127.0.0.1:24600,127.0.0.1:24601"
    assert "-L" in tunneled_plan.spark_commands["ostrich"]
    assert (
        tunneled_plan.spark_commands["ostrich"][
            tunneled_plan.spark_commands["ostrich"].index("-L") + 1
        ]
        == "127.0.0.1:24600:127.0.0.1:24600"
    )
    assert "--listen 127.0.0.1:24600" in tunneled_plan.spark_commands["ostrich"][-1]
    t_sep = tunneled_plan.lease_command.index("--")
    t_self_cmd = tunneled_plan.lease_command[t_sep + 1 :]
    assert "--peer-ips" not in t_self_cmd
    replayed_tunneled = mod.build_fleet_plan(
        parser.parse_args(t_self_cmd[2:]), session_id="replay-tunnel-1"
    )
    assert replayed_tunneled == tunneled_plan

    # Also verify non-wip-slot env-resolved CUTEAFD_NATIVE_LIB replays identically without env.
    monkeypatch.setenv("CUTEAFD_NATIVE_LIB", "/env/lib/libcuteafd_native.so")
    env_args = parser.parse_args(
        [
            "--hosts",
            "ostrich",
            "--peer-ips",
            "10.88.0.1",
            "--base-port",
            "19000",
            "--write-limits",
            "2MiB,unbounded",
            "--output-dir",
            str(tmp_path / "env-out"),
            "--dry-run",
        ]
    )
    env_plan = mod.build_fleet_plan(env_args, session_id="replay-env")
    monkeypatch.delenv("CUTEAFD_NATIVE_LIB", raising=False)
    env_sep = env_plan.lease_command.index("--")
    replayed_env_args = parser.parse_args(env_plan.lease_command[env_sep + 3 :])
    assert mod.build_fleet_plan(replayed_env_args, session_id="replay-env") == env_plan


def test_startup_failure_invalidates_stale_artifacts_and_seal_requires_all_expected(tmp_path: Path):
    """Finding #2: startup failure must leave no stale results/SHA256SUMS alongside new plan."""
    mod = load_module()
    out_dir = tmp_path / "rerun-out"
    out_dir.mkdir()
    for name, body in (
        ("results.json", '{"stale": true}\n'),
        ("REPORT.md", "# stale report\n"),
        ("fleet-plan.json", '{"session_id": "old-session"}\n'),
        ("spark-exit-codes.json", '{"ostrich": 0}\n'),
        ("SHA256SUMS", "0000  results.json\n"),
    ):
        (out_dir / name).write_text(body, encoding="utf-8")

    failing_server = tmp_path / "crash_server.py"
    failing_server.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    target = mod.SparkTarget(
        rank=0, host="ostrich", fabric_ip="127.0.0.1", port=18760, container_name="c0"
    )
    plan = mod.FleetPlan(
        mode="rdma",
        session_id="new-failed-session",
        required_locks=["sparks", "gpu0"],
        lease_command=[],
        cuda_device=0,
        suites="all",
        arena_bytes=2 * 1024 * 1024,
        targets=[target],
        spark_commands={"ostrich": [sys.executable, str(failing_server)]},
        spark_cleanup_commands={},
        coordinator_command=[sys.executable, "-c", "import sys; sys.exit(0)"],
        output_dir=str(out_dir),
    )

    with pytest.raises(RuntimeError, match="exited early"):
        mod.run_plan(plan, startup_timeout_s=5.0)

    assert json.loads((out_dir / "fleet-plan.json").read_text())["session_id"] == "new-failed-session"
    assert not (out_dir / "results.json").exists()
    assert not (out_dir / "REPORT.md").exists()
    assert not (out_dir / "SHA256SUMS").exists()

    # seal_sha256sums must fail closed when any expected artifact is missing.
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "results.json").write_text("{}", encoding="utf-8")
    (incomplete_dir / "fleet-plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="REPORT.md"):
        mod.seal_sha256sums(incomplete_dir, ("results.json", "REPORT.md", "fleet-plan.json"))
    assert not (incomplete_dir / "SHA256SUMS").exists()


def test_per_run_auth_token_passes_privately_and_never_leaks_to_plan_or_logs(tmp_path: Path):
    """Findings #8 & #11: fresh per-run token delivered privately via stdin/env, never persisted."""
    mod = load_module()
    out_dir = tmp_path / "auth-out"
    srv_tok_file = tmp_path / "server_seen_token.txt"
    cli_tok_file = tmp_path / "client_seen_token.txt"

    fake_server = tmp_path / "auth_server.py"
    fake_server.write_text(
        "import json, os, pathlib, signal, sys, time\n"
        "tok = sys.stdin.readline().strip()\n"
        "pathlib.Path(sys.argv[1]).write_text(tok, encoding='utf-8')\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('REMOTE_ARENA_G0_READY ' + json.dumps({'rank': 0, 'pid': os.getpid()}), flush=True)\n"
        "while running:\n"
        "    time.sleep(0.05)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_client = tmp_path / "auth_client.py"
    fake_client.write_text(
        "import os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "tok = os.environ.get('CUTEAFD_G0_AUTH_TOKEN', '')\n"
        "pathlib.Path(sys.argv[2]).write_text(tok, encoding='utf-8')\n"
        "(out / 'results.json').write_text('{\"ok\": true}\\n', encoding='utf-8')\n"
        "(out / 'REPORT.md').write_text('# OK\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    target = mod.SparkTarget(
        rank=0, host="ostrich", fabric_ip="127.0.0.1", port=18760, container_name="auth-c0"
    )
    plan = mod.FleetPlan(
        mode="rdma",
        session_id="auth-sess",
        required_locks=["sparks", "gpu0"],
        lease_command=[],
        cuda_device=0,
        suites="all",
        arena_bytes=2 * 1024 * 1024,
        targets=[target],
        spark_commands={"ostrich": [sys.executable, str(fake_server), str(srv_tok_file)]},
        spark_cleanup_commands={},
        coordinator_command=[sys.executable, str(fake_client), str(out_dir), str(cli_tok_file)],
        output_dir=str(out_dir),
    )

    rc = mod.run_plan(plan, startup_timeout_s=5.0)
    assert rc == 0

    srv_tok = srv_tok_file.read_text(encoding="utf-8")
    cli_tok = cli_tok_file.read_text(encoding="utf-8")
    assert len(srv_tok) == 64
    assert srv_tok == cli_tok

    # Verify token does not leak anywhere in output directory artifacts or logs.
    for artifact in out_dir.rglob("*"):
        if artifact.is_file():
            assert srv_tok not in artifact.read_text(encoding="utf-8", errors="replace"), (
                f"auth token leaked into {artifact}"
            )
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    for expected in ("REPORT.md", "fleet-plan.json", "results.json", "spark-exit-codes.json"):
        assert f"  {expected}\n" in sums


def test_port_collision_teardown_never_kills_unrelated_preexisting_responder(tmp_path: Path):
    """Finding #10: session-scoped PID + environ cleanup must not kill pre-existing responders."""
    mod = load_module()

    # Reserve a free localhost port so the test never collides with real services.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    holder_script = tmp_path / "bind_holder.py"
    holder_script.write_text(
        "import os, signal, socket, sys, time\n"
        "port = int(sys.argv[1])\n"
        "sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "sock.bind(('127.0.0.1', port))\n"
        "sock.listen(1)\n"
        "print(f'BOUND {os.getpid()}', flush=True)\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "while running:\n"
        "    time.sleep(0.05)\n"
        "sock.close()\n",
        encoding="utf-8",
    )

    # Start an unrelated pre-existing responder whose cmdline matches the endpoint string
    # (the exact process a naive `pkill -f ... --listen 127.0.0.1:<port>` would kill!).
    preexisting = subprocess.Popen(
        [
            sys.executable,
            str(holder_script),
            str(port),
            "bench-remote-arena",
            "--mode",
            "server",
            "--listen",
            f"127.0.0.1:{port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    owned_stuck = None
    try:
        assert preexisting.stdout is not None
        bound_line = preexisting.stdout.readline().strip()
        assert bound_line.startswith("BOUND "), f"preexisting responder failed to bind: {bound_line}"

        # Now launch Run B targeting the same port, using the real session-scoped launch/cleanup logic.
        sess_b = "sess-collision-b"
        target_b = mod.SparkTarget(
            rank=0,
            host="ostrich",
            fabric_ip="127.0.0.1",
            port=port,
            container_name=f"cuteafd-g0-{sess_b}-r0",
        )
        # Verify production cleanup command never uses endpoint-scoped pkill.
        _, prod_cleanup = mod.build_spark_ssh_command(
            target=target_b,
            session_id=sess_b,
            spark_bin="/bin/cuteafd",
            spark_native_lib="/lib/libcuteafd_native.so",
            arena_bytes=2 * 1024 * 1024,
            qps=4,
            timeout_ms=5000,
            watchdog_seconds=60,
        )
        assert "pkill" not in prod_cleanup[-1]
        assert f"CUTEAFD_G0_SESSION_ID=$SESS" in prod_cleanup[-1]

        collision_launch_script = (
            f"export CUTEAFD_G0_SESSION_ID={shlex.quote(sess_b)}; "
            f"PIDFILE={shlex.quote(target_b.pidfile)}; "
            f"{shlex.join([sys.executable, str(holder_script), str(port), 'bench-remote-arena', '--mode', 'server', '--listen', target_b.endpoint])} & "
            "CHILD_PID=$!; "
            'printf "%s\\n" "$CHILD_PID" > "$PIDFILE"; '
            f'printf \'{mod.LAUNCH_PREFIX}{{"rank":0,"session_id":"{sess_b}","pid":%s}}\\n\' "$CHILD_PID"; '
            'wait "$CHILD_PID"'
        )
        local_cleanup = [
            "sh",
            "-c",
            mod.build_session_cleanup_script(session_id=sess_b, pidfile=target_b.pidfile),
        ]
        plan_b = mod.FleetPlan(
            mode="rdma",
            session_id=sess_b,
            required_locks=["sparks", "gpu0"],
            lease_command=[],
            cuda_device=0,
            suites="all",
            arena_bytes=2 * 1024 * 1024,
            targets=[target_b],
            spark_commands={"ostrich": ["sh", "-c", collision_launch_script]},
            spark_cleanup_commands={"ostrich": local_cleanup},
            coordinator_command=[sys.executable, "-c", "import sys; sys.exit(0)"],
            output_dir=str(tmp_path / "collision-out"),
        )

        with pytest.raises(RuntimeError, match="exited early"):
            mod.run_plan(plan_b, startup_timeout_s=5.0)

        # Critical invariant: the unrelated pre-existing responder on the same port MUST survive!
        time.sleep(0.2)
        assert preexisting.poll() is None, "teardown killed unrelated pre-existing responder!"

        # Positive control: a process that DOES belong to session C IS cleanly terminated by
        # session C's cleanup script, while the unrelated pre-existing responder STILL survives.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe2:
            probe2.bind(("127.0.0.1", 0))
            port2 = probe2.getsockname()[1]
        sess_c = "sess-owned-c"
        pidfile_c = str(tmp_path / "owned-c.pid")
        owned_stuck = subprocess.Popen(
            [
                sys.executable,
                str(holder_script),
                str(port2),
                "bench-remote-arena",
                "--mode",
                "server",
                "--listen",
                f"127.0.0.1:{port2}",
            ],
            env={**os.environ, "CUTEAFD_G0_SESSION_ID": sess_c},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert owned_stuck.stdout is not None
        assert owned_stuck.stdout.readline().startswith("BOUND ")
        Path(pidfile_c).write_text(f"{owned_stuck.pid}\n", encoding="utf-8")

        cleanup_c = mod.build_session_cleanup_script(session_id=sess_c, pidfile=pidfile_c)
        subprocess.run(["sh", "-c", cleanup_c], check=True, timeout=5)
        owned_stuck.wait(timeout=5)
        assert owned_stuck.returncode is not None
        assert not Path(pidfile_c).exists()
        assert preexisting.poll() is None, "session C cleanup harmed unrelated pre-existing responder!"
    finally:
        for p in (preexisting, owned_stuck):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=2)
