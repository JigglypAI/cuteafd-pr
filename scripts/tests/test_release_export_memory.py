"""Coordinator release-export memory cap.

The coordinator (x86) AOT export compiles on the build host with no memory cap:
its rustc reached 9.9 GiB (container 10.3 GiB) and two concurrent exports
OOM-killed a serving process on another host. CUTEAFD_EXPORT_MEMORY caps the
container and derives its cargo/cmake job budget from the cap. Unset = no cap
and no job override, so the docker run argv is byte-identical to the previous
build.sh.

The job budget reserves the largest crate's own peak (cuteafd-daemon, ~9.9 GiB)
plus a 0.4 GiB non-rustc base, then 2 GiB per additional rustc job:
    jobs = 1 + floor((X - 0.4 GiB - 9.9 GiB) / 2 GiB), min 1
A cap below 10.5 GiB cannot hold the largest crate plus the base and is refused.

Everything here is text/CPU-only: no Docker, image or GPU is contacted.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIB = REPO / "scripts" / "build" / "release-export-memory.sh"
BUILD = REPO / "build.sh"


def run(body: str) -> subprocess.CompletedProcess:
    script = f"set -euo pipefail\nsource {LIB}\n{body}"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


def test_memory_flags_are_emitted_when_set():
    result = run("release_export_memory_flags 16g")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["--memory", "16g", "--memory-swap", "16g"]


def test_memory_flags_are_empty_when_unset():
    result = run('release_export_memory_flags ""')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_jobs_follow_the_formula():
    # 1 + floor((X - 0.4 GiB - 9.9 GiB) / 2 GiB), min 1.
    for size, expected in [
        ("10.5g", 1), ("11g", 1), ("12g", 1), ("14g", 2), ("16g", 3), ("24g", 7),
    ]:
        result = run(f"release_export_jobs {size}")
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == str(expected), (size, result.stdout)


def test_jobs_env_flags_carry_cargo_and_cmake():
    result = run("release_export_jobs_flags 16g")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [
        "-e", "CARGO_BUILD_JOBS=3", "-e", "CMAKE_BUILD_PARALLEL_LEVEL=3",
    ]


def test_invalid_size_is_refused():
    # Upstream's sm121_memory() regex is [1-9][0-9]*[kmg]?, so 0g is refused too.
    for bad in ("8x", "0g", "g", "8G"):
        result = run(f"release_export_memory_validate {bad}")
        assert result.returncode == 2, bad
        assert "CUTEAFD_EXPORT_MEMORY must be a docker size" in result.stderr, bad


def test_size_below_the_largest_crate_is_refused():
    # 8g cannot hold cuteafd-daemon (~9.9 GiB) plus the 0.4 GiB base.
    for bad in ("8g", "10g", "10240m"):
        result = run(f"release_export_memory_validate {bad}")
        assert result.returncode == 2, bad
        assert "CUTEAFD_EXPORT_MEMORY must be at least 10.5g" in result.stderr, bad
        assert "the largest crate needs ~9.9 GiB plus 0.4 GiB base" in result.stderr, bad


def test_build_sh_wires_the_cap_into_the_coordinator_export():
    text = BUILD.read_text()
    assert "release-export-memory.sh" in text
    assert '"${release_export_memory_args[@]}"' in text
    assert '"${release_export_jobs_env_args[@]}"' in text
    # The cap is coordinator-only: the Spark leg's docker run carries no --memory.
    lines = text.splitlines()
    start = next(
        i for i, line in enumerate(lines)
        if 'docker run --rm --name "$export_container"' in line
    )
    end = next(
        i for i in range(start, len(lines))
        if "spark_export_status=$?" in lines[i]
    )
    spark_block = "\n".join(lines[start:end + 1])
    assert "--memory" not in spark_block


def _render_argv(build_text: str, export_memory: str = "") -> list[str]:
    """Render the coordinator export docker run argv without Docker."""
    lines = build_text.splitlines()
    # Start at build.sh's own array init so the real CUTEAFD_EXPORT_MEMORY branch runs.
    start = next(
        i for i, line in enumerate(lines)
        if line.strip() == "release_export_memory_args=()"
    )
    end = next(
        i for i in range(start, len(lines))
        if "coordinator_export_status=$?" in lines[i]
    )
    block = "\n".join(lines[start:end + 1])
    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "docker"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        stub.chmod(0o755)
        script = f"""set -euo pipefail
export_timeout=7200
coordinator_export_container=fixture-coordinator
release_build_user_args=(--user 1000:1000)
compiler_cache_args=(--mount type=bind,src=/cache,dst=/cache)
export_cache_args=(--mount type=bind,src=/export-cache,dst=/export-cache)
native_build_env_args=()
release_build_root_args=()
pmul_coord_mount=()
release_source_dir=/src
artifact_dir=/out
COORDINATOR_DOCKER_DEV=fixture-dev:tag
bf16_families=
audio_aot=ON
source {LIB}
{block}
"""
        env = {k: v for k, v in os.environ.items() if k != "CUTEAFD_EXPORT_MEMORY"}
        env["PATH"] = f"{tmp}:" + os.environ["PATH"]
        if export_memory:
            env["CUTEAFD_EXPORT_MEMORY"] = export_memory
        result = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=60,
            env=env,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()


def _without_cap_lines(build_text: str) -> str:
    """build.sh with the two cap insertions removed: the argv before this change."""
    return "\n".join(
        line for line in build_text.splitlines()
        if "release_export_memory_args[@]" not in line
        and "release_export_jobs_env_args[@]" not in line
    )


def test_unset_argv_is_identical_without_the_cap_lines():
    # Unset must add nothing: the rendered argv equals the same build.sh with the
    # two insertion lines deleted. No pinned base sha, so later edits to the
    # export docker run keep this test meaningful.
    text = BUILD.read_text()
    assert _render_argv(_without_cap_lines(text)) == _render_argv(text)


def test_set_cap_adds_only_the_memory_and_job_flags():
    text = BUILD.read_text()
    unset = _render_argv(text)
    capped = _render_argv(text, "16g")
    for flag in ("--memory", "--memory-swap"):
        i = capped.index(flag)
        assert capped[i + 1] == "16g"
    assert "CARGO_BUILD_JOBS=3" in capped
    assert "CMAKE_BUILD_PARALLEL_LEVEL=3" in capped
    rest = list(capped)
    for pair in (["--memory", "16g"], ["--memory-swap", "16g"],
                 ["-e", "CARGO_BUILD_JOBS=3"], ["-e", "CMAKE_BUILD_PARALLEL_LEVEL=3"]):
        i = next(j for j in range(len(rest) - 1) if rest[j:j + 2] == pair)
        del rest[i:i + 2]
    assert rest == unset
