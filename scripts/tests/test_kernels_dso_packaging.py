"""Tests for Item #738 Phase 3A: single shared baseline x86-64 libcuteafd_kernels.so."""
from __future__ import annotations

import hashlib
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VERSION_SCRIPT = ROOT / "native/shared/src/cuteafd_kernels.version"
CHECK_HOST_ISA = ROOT / "scripts/build/check-host-isa.py"
WIP_NATIVE_STORE = ROOT / "scripts/build/wip-native-store.sh"
RELEASE_COMMON = ROOT / "scripts/lib/release-common.sh"


def test_release_and_wip_packaging_ship_one_shared_kernels_dso_never_duplicated():
    dockerfile = (ROOT / "docker/Dockerfile.release").read_text()
    assert "COPY .cuteafd-release-image/libcuteafd_kernels.so /opt/cuteafd/lib/libcuteafd_kernels.so" in dockerfile
    assert "x86-64-v4/libcuteafd_kernels.so" not in dockerfile

    build_sh = (ROOT / "build.sh").read_text()
    assert 'docker cp "$coordinator_container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$repo_root/dist/coordinator/libcuteafd_kernels.so"' in build_sh
    assert 'docker cp "$container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$destination/libcuteafd_kernels.so"' in build_sh
    assert "coordinator/libcuteafd_kernels.so" in build_sh
    assert "spark-expert/libcuteafd_kernels.so" in build_sh
    assert "x86-64-v4/libcuteafd_kernels.so" not in build_sh

    rel_art = (ROOT / "scripts/build/build-release-artifacts.sh").read_text()
    assert 'test -s "$output_dir/libcuteafd_kernels.so"' in rel_art
    assert '"$output_dir/libcuteafd_native.so" "$output_dir/libcuteafd_kernels.so"' in rel_art

    wip_art = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    native_items_line = wip_art.split("native_items=(", 1)[1].split(")", 1)[0]
    assert "libcuteafd_kernels.so" in native_items_line.split()
    assert "lib-variants/$host_isa/libcuteafd_kernels.so" not in wip_art
    assert '[[ ! -f libcuteafd_kernels.so ]] || kernels_files+=(libcuteafd_kernels.so)' in wip_art

    finalize = (ROOT / "scripts/build/finalize-wip-slot.sh").read_text()
    assert "$incoming/workspace/.cuteafd-wip/libcuteafd_kernels.so" in finalize

    run_family = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert run_family.count('mv "$raw/libcuteafd_kernels.so" "$tmp_dir/lib/"') == 2

    golden_run = (ROOT / "scripts/bench/golden-run.py").read_text()
    assert golden_run.count("f'{SLOT_LIB}/libcuteafd_kernels.so'") == 3


def test_wip_native_store_requires_kernels_dso_and_rejects_presplit_entry(tmp_path: Path):
    script_with_aot = (
        f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; '
        'role=coordinator; host_isas=(x86-64-v4); v41_coordinator_aot=OFF; v41_nvfp4_aot=OFF; '
        'v41_expert_aot=OFF; exl3_aot=OFF; expert_families=""; bf16_families=""; '
        'CUTEAFD_WIP_MINIMAX_AOT=ON; wip_native_required_items'
    )
    res = subprocess.run(["bash", "-c", script_with_aot], capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" in res.stdout.splitlines()

    script_without_aot = (
        f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; '
        'role=coordinator; host_isas=(x86-64-v4); v41_coordinator_aot=OFF; v41_nvfp4_aot=OFF; '
        'v41_expert_aot=OFF; exl3_aot=OFF; expert_families=""; bf16_families=""; '
        'wip_native_required_items'
    )
    res_off = subprocess.run(["bash", "-c", script_without_aot], capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" not in res_off.stdout.splitlines()

    # Stale pre-split cache entry missing libcuteafd_kernels.so must be rejected.
    entry = tmp_path / "entry"
    out = entry / "output"
    for d in ("lib-variants", "V41_EXPERT_WORKSPACES"):
        (out / d).mkdir(parents=True)
    for name in (
        "libcuteafd_native.so",
        "PROGRAMS.json",
        "V41_EXPERT_AOT.json",
        "V41_EXPERT_TP_AOT.json",
        "V41_FP8_AOT.json",
    ):
        (out / name).write_bytes(b"ok\n")
    sums = "\n".join(
        f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  ./{n}"
        for n in sorted(p.name for p in out.iterdir() if p.is_file())
    )
    (entry / "NATIVE_SHA256SUMS").write_text(sums + "\n")
    (entry / "COMPLETE").write_text("deadbeef\n")
    req = tmp_path / "required"
    req.write_text(res.stdout)

    check = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; wip_native_store_valid "{entry}" "{req}"'],
        capture_output=True,
        text=True,
    )
    assert check.returncode != 0
    assert "missing required file libcuteafd_kernels.so" in check.stderr

    # Adding libcuteafd_kernels.so and updating NATIVE_SHA256SUMS makes the entry valid.
    (out / "libcuteafd_kernels.so").write_bytes(b"kernels\n")
    sums = "\n".join(
        f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  ./{n}"
        for n in sorted(p.name for p in out.iterdir() if p.is_file())
    )
    (entry / "NATIVE_SHA256SUMS").write_text(sums + "\n")
    check_ok = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; wip_native_store_valid "{entry}" "{req}"'],
        capture_output=True,
        text=True,
    )
    assert check_ok.returncode == 0, check_ok.stderr


def test_release_stage_wip_tree_places_kernels_dso_in_lib_not_share(tmp_path: Path):
    wip_root = tmp_path / "wip"
    slot_ws = wip_root / "slots/test-slot/coordinator/workspace"
    art = slot_ws / ".cuteafd-wip"
    (art / "lib-variants/x86-64-v4").mkdir(parents=True)
    (art / "bin-variants/x86-64-v4").mkdir(parents=True)
    (slot_ws / "docker").mkdir(parents=True)
    (slot_ws / "third_party/sparkinfer").mkdir(parents=True)
    (slot_ws / "scripts/build").mkdir(parents=True)

    (art / "cuteafd").write_text("#!/bin/sh\n")
    (art / "cuteafd").chmod(0o755)
    (art / "bin-variants/x86-64-v4/cuteafd").write_text("#!/bin/sh\n")
    (art / "libcuteafd_native.so").write_bytes(b"native-v2")
    (art / "lib-variants/x86-64-v4/libcuteafd_native.so").write_bytes(b"native-v4")
    (art / "libcuteafd_kernels.so").write_bytes(b"kernels-baseline")
    (art / "PROGRAMS.json").write_text('{"programs":[]}\n')
    (slot_ws / "docker/release-entrypoint.sh").write_text("#!/bin/sh\n")
    (slot_ws / "third_party/sparkinfer.lock.json").write_text("{}\n")
    (slot_ws / "scripts/build/verify-sparkinfer-source.py").write_text("#!/usr/bin/env python3\n")

    dest = tmp_path / "staged"
    dest.mkdir()
    res = subprocess.run(
        [
            "bash",
            "-c",
            f'set -euo pipefail; export WIP_ROOT="{wip_root}"; source "{RELEASE_COMMON}"; '
            f'release_stage_wip_tree nonexistent-container test-slot coordinator "{dest}"',
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert (dest / "lib/libcuteafd_native.so").read_bytes() == b"native-v2"
    assert (dest / "lib/x86-64-v4/libcuteafd_native.so").read_bytes() == b"native-v4"
    assert (dest / "lib/libcuteafd_kernels.so").read_bytes() == b"kernels-baseline"
    assert not (dest / "share/libcuteafd_kernels.so").exists()
    assert not (dest / "lib/x86-64-v4/libcuteafd_kernels.so").exists()


@pytest.mark.skipif(
    platform.machine() != "x86_64" or shutil.which("cc") is None or shutil.which("nm") is None,
    reason="requires x86_64 C compiler and binutils",
)
def test_kernels_version_script_hides_stubs_and_baseline_isa_has_no_avx(tmp_path: Path):
    stub_src = tmp_path / "stub.c"
    stub_obj = tmp_path / "stub.o"
    stub_archive = tmp_path / "libstub.a"
    wrapper_src = tmp_path / "wrapper.c"
    wrapper_obj = tmp_path / "wrapper.o"
    dso = tmp_path / "libcuteafd_kernels.so"

    stub_src.write_text(
        "int _mlir_cuteafd_fake_kernel_cuda_init(void **a) { (void)a; return 0; }\n"
        "int cuteafd_fake_kernel_stub(int n) { int s = 0; for (int i = 0; i < n; ++i) s += i; return s; }\n"
    )
    wrapper_src.write_text(
        "#include <stdint.h>\n"
        "extern int _mlir_cuteafd_fake_kernel_cuda_init(void **);\n"
        "extern int cuteafd_fake_kernel_stub(int);\n"
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_api(void *p) { (void)p; return cuteafd_fake_kernel_stub(4); }\n'
        '__attribute__((visibility("default"))) uint32_t cuteafd_kernels_program_count(void) { void *a[1] = {0}; return (uint32_t)_mlir_cuteafd_fake_kernel_cuda_init(a) + 1u; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_info(uint32_t i, void *o) { (void)i; (void)o; return 0; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_load(uint32_t i) { (void)i; return 0; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *st) { (void)i;(void)p;(void)s;(void)st; return 0; }\n'
    )
    compile_flags = ["-fPIC", "-O2", "-march=x86-64", "-ffp-contract=off", "-fvisibility=hidden"]
    subprocess.run(["cc", "-c", *compile_flags, str(stub_src), "-o", str(stub_obj)], check=True)
    subprocess.run(["ar", "qcs", str(stub_archive), str(stub_obj)], check=True)
    subprocess.run(["cc", "-c", *compile_flags, str(wrapper_src), "-o", str(wrapper_obj)], check=True)
    subprocess.run(
        [
            "cc",
            "-shared",
            str(wrapper_obj),
            "-Wl,--whole-archive",
            str(stub_archive),
            "-Wl,--no-whole-archive",
            f"-Wl,--version-script={VERSION_SCRIPT}",
            "-Wl,-z,defs",
            "-Wl,--enable-new-dtags",
            "-Wl,-rpath,$ORIGIN",
            "-o",
            str(dso),
        ],
        check=True,
    )

    # 1. Dynamic symbol table exports ONLY the 5 explicit cuteafd_kernels_* entry points.
    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(dso)], text=True)
    exported = {
        line.split()[-1].split("@", 1)[0]
        for line in nm_out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] in ("T", "W", "D", "B", "R")
    }
    expected = {
        "cuteafd_kernels_api",
        "cuteafd_kernels_program_count",
        "cuteafd_kernels_program_info",
        "cuteafd_kernels_program_load",
        "cuteafd_kernels_program_launch",
    }
    assert expected <= exported, exported
    assert not any("_mlir_" in sym or "fake_kernel" in sym for sym in exported), exported
    assert not any("memory_failure" in sym for sym in exported), exported

    # 2. Baseline x86-64 compilation emits zero AVX/AVX2/AVX-512 instructions.
    disasm = subprocess.check_output(["objdump", "-dw", str(dso)], text=True)
    assert not re.search(r"\b(?:ymm|zmm)[0-9]+\b|\bk[0-7]\b", disasm), "AVX/AVX-512 leaked into baseline x86-64 DSO"

    # 3. Release host-ISA checker accepts the baseline DSO and never exempts libcuteafd_kernels.so.
    isa_check = subprocess.run([sys.executable, str(CHECK_HOST_ISA), str(dso)], capture_output=True, text=True)
    assert isa_check.returncode == 0, isa_check.stderr

    # 4. DT_RUNPATH (not legacy DT_RPATH) is recorded with $ORIGIN.
    dyn = subprocess.check_output(["readelf", "-d", str(dso)], text=True)
    assert "(RUNPATH)" in dyn and "$ORIGIN" in dyn, dyn
    assert "(RPATH)" not in dyn, dyn
