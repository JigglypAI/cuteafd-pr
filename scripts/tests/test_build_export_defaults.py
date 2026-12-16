"""Site build defaults are configuration values, not serving placement."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]


def test_seed_admission_after_reuse_and_release_before_coordinator_native():
    text = (ROOT / 'wip.sh').read_text()
    flow = text.split('wip_build_selected_roles() {', 1)[1].split('\n}\n', 1)[0]
    assert flow.index('build_coordinator rust') < flow.index('wip_build_resource_acquire')
    assert flow.index('build_expert') < flow.index('wip_build_resource_release')
    assert flow.index('wip_build_resource_release') < flow.index('wip_distribute_sealed_expert') < flow.index('build_coordinator native')
    assert text.index('wip_build_selected_roles\n') > text.index('wip_reused_expert=1')


def test_every_fingerprinted_build_input_reaches_both_build_containers():
    # A key in the slot fingerprint that never reaches the build would seal a
    # slot whose name claims inputs it was not built with (EXL3_BITS did).
    text = (ROOT / 'wip.sh').read_text()
    keys = text.split('for key in EXL3_AOT', 1)[1].split('; do', 1)[0].replace('\\', ' ').split()
    keys = ['EXL3_AOT', *keys]
    coordinator = text.split('local -a coordinator_build=(docker exec', 1)[1].split('"$coordinator_container"', 1)[0]
    spark = text.split('build_command="docker exec', 1)[1].split('\n', 1)[0]
    consumed = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    for key in keys:
        name = 'CUTEAFD_WIP_' + key
        if name not in consumed:
            continue
        assert name in coordinator, f'{name} is fingerprinted but not passed to the coordinator build'
    assert 'CUTEAFD_WIP_EXL3_BITS' not in spark


def test_dense_qwen_aot_opt_in_reaches_native_and_fingerprints():
    wip = (ROOT / 'wip.sh').read_text()
    keys = wip.split('for key in EXL3_AOT', 1)[1].split('; do', 1)[0].split()
    assert 'QWEN_DENSE_AOT' in keys
    cmake = (ROOT / 'native/CMakeLists.txt').read_text()
    assert 'option(CUTEAFD_ENABLE_QWEN_DENSE_AOT ' in cmake
    assert cmake.split('option(CUTEAFD_ENABLE_QWEN_DENSE_AOT ', 1)[1].splitlines()[0].endswith(' OFF)')
    assert cmake.count('OR CUTEAFD_ENABLE_QWEN_DENSE_AOT') == 2
    assert 'set(CUTEAFD_BUILD_DSV4_PROGRAMS ON)' in cmake
    assert 'add_library(cuteafd_kernels SHARED shared/src/dsv4_programs.cc)' in cmake
    programs = (ROOT / 'native/cmake/shared/dsv4_programs.cmake').read_text()
    dense = programs.split('if(CUTEAFD_ENABLE_QWEN_DENSE_AOT)', 1)[1].split('set(CUTEAFD_DSV4_DIR', 1)[0]
    assert '"qwen35,qwen38"' in dense
    assert '"${CUTEAFD_PROGRAM_GEOMETRY},qwen35,qwen38"' in dense
    for mode, launcher in [('wip', wip), ('release', (ROOT / 'build.sh').read_text())]:
        variable = f'CUTEAFD_{mode.upper()}_QWEN_DENSE_AOT'
        assert f'-e "{variable}=${{{variable}:-OFF}}"' in launcher
        build = (ROOT / f'scripts/build/build-{mode}-artifacts.sh').read_text()
        assert f'-DCUTEAFD_ENABLE_QWEN_DENSE_AOT="$( [[ "$role" == coordinator ]] && echo "${{{variable}:-OFF}}" || echo OFF)"' in build


def test_exl3_release_exports_named_families_and_compact_companions():
    cmake = (ROOT / 'native/cmake/shared/exl3.cmake').read_text()
    release = (ROOT / 'scripts/build/build-release-artifacts.sh').read_text()
    assert 'CUTEAFD_V41_EXL3_BIT_FAMILIES' not in cmake
    assert 'CUTEAFD_RELEASE_EXL3_BIT_FAMILIES' not in release
    assert 'release_family_list' in release
    assert '--compact-companions' in cmake


def test_spark_exec_forwards_cpu_export_env():
    wip = (ROOT / 'wip.sh').read_text()
    remote = wip.split('ensure_remote_container() {', 1)[1].split('\nREMOTE\n}', 1)[0]
    assert 'run -d --init --name "$container"' in remote
    assert '--user "$(id -u):$(id -g)"' in remote
    spark = wip.split('build_command="docker exec', 1)[1].split('\n', 1)[0]
    assert "CUDA_VISIBLE_DEVICES=" in spark
    assert "NVIDIA_VISIBLE_DEVICES=void" in spark
    cards = (ROOT / 'scripts/bench/wip-cards.py').read_text()
    scopes = cards.split('def build_scopes(cards):', 1)[1].split('def package_dir', 1)[0]
    assert 'CMAKE_BUILD_PARALLEL_LEVEL' not in scopes


@pytest.mark.parametrize('mode', ['release', 'wip'])
@pytest.mark.parametrize('features', [None, '', 'jemalloc'])
def test_coordinator_allocator_features_reach_cargo(mode, features):
    """Execute launcher argv and the artifact script's feature selection, not grep.

    Docker is replaced by a shell function that imports its actual -e arguments
    into a clean container environment before running the real selection block.
    No hardware, Docker daemon or compiler is contacted.
    """
    launcher = (ROOT / ('build.sh' if mode == 'release' else 'wip.sh')).read_text()
    artifact = (ROOT / f'scripts/build/build-{mode}-artifacts.sh').read_text()
    if mode == 'release':
        start = launcher.index('timeout --foreground "$export_timeout" docker run')
        end = launcher.index(' ||\n  coordinator_export_status=$?', start)
        launch = launcher[start:end]
        start = artifact.index('cargo_feature_args=()')
        selection = artifact[start:artifact.index('\nhost_isa_jobs=()', start)]
        setup = 'export_timeout=30\ntimeout() { shift 2; "$@"; }\n'
        variable = 'CUTEAFD_RELEASE_COORDINATOR_FEATURES'
    else:
        start = launcher.index('wip_cargo_features="')
        validation = launcher[start:launcher.index('\nwip_build_key=', start)]
        start = launcher.index('  local -a coordinator_build=(docker exec')
        end = launcher.index('\n  # Cargo and CPU-only AOT exports', start)
        launch = launcher[start:end].replace('local -a', 'declare -a')
        launch += '\n"${coordinator_build[@]}" rust\n'
        start = artifact.index('cargo_features="')
        selection = artifact[start:artifact.index('\nwip_rust_fingerprint=', start)]
        setup = validation + '\n'
        variable = 'CUTEAFD_WIP_CARGO_FEATURES'
    script = '''set -eo pipefail
release_die() { echo "$*" >&2; exit 2; }
docker() (
    # No host environment inheritance: the feature must cross the -e boundary.
    unset CUTEAFD_RELEASE_COORDINATOR_FEATURES CUTEAFD_WIP_CARGO_FEATURES
    while (($#)); do
        if [[ "$1" == -e ]]; then export "$2"; shift 2; else shift; fi
    done
    role=coordinator
''' + selection + '''
    printf '<%s>\\n' "${cargo_feature_args[@]}"
)
''' + setup + launch
    env = {k: v for k, v in minimal_env().items()
           if k not in ('CUTEAFD_RELEASE_COORDINATOR_FEATURES', 'CUTEAFD_WIP_CARGO_FEATURES')}
    if features is not None:
        env[variable] = features
    result = subprocess.run(['bash', '-c', script], env=env, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == (['<--features>', '<jemalloc>'] if features else ['<>'])


@pytest.mark.parametrize('features,expected', [('jemalloc,dev-probe', 0), ('unknown', 2)])
def test_wip_allocator_features_keep_the_validation_allowlist(features, expected):
    text = (ROOT / 'wip.sh').read_text()
    start = text.index('wip_cargo_features="')
    block = text[start:text.index('\nwip_build_key=', start)]
    result = subprocess.run(['bash', '-c', 'release_die() { echo "$*"; exit 2; }\n' + block],
                            env={**minimal_env(), 'CUTEAFD_WIP_CARGO_FEATURES': features},
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
def test_release_artifacts_purge_stale_exl3_and_fp8_directories(tmp_path, role):
    """M5 (#868): build-release-artifacts.sh purges stale exl3/ and fp8/ directories
    before staging while preserving sibling artifacts and keeping all scoped packages."""
    script = (ROOT / 'scripts/build/build-release-artifacts.sh').read_text()
    start = script.index('IFS=\';\' read -ra release_family_list <<<"$expert_families"')
    end = script.index('\ninstall -m 0644 "$build_root/native/v41_experts/v41_experts.json"', start)
    block = script[start:end]

    build_root = tmp_path / 'build'
    output = tmp_path / 'output'
    (build_root / 'source/third_party').mkdir(parents=True)
    (build_root / 'source/third_party/sparkinfer.lock.json').write_text('{"revision":"deadbeef"}\n')
    for pkg in ('native/exl3-glm-k45', 'native/fp8/fp8-glm', 'native/fp8/fp8-mimo'):
        (build_root / pkg).mkdir(parents=True, exist_ok=True)
    (output / 'exl3/stale-exl3').mkdir(parents=True)
    (output / 'exl3/stale-exl3/old.so').write_bytes(b'old')
    (output / 'fp8/stale-fp8').mkdir(parents=True)
    (output / 'fp8/stale-fp8/old.so').write_bytes(b'old')
    (output / 'keep.txt').write_text('sibling')

    fake = (
        'python3() {\n'
        '  if [[ "${1:-}" == "-c" ]]; then printf "deadbeef\\n"; return 0; fi\n'
        '  local cmd="${2:-}" pkg="" out=""\n'
        '  while (($#)); do case "$1" in --package) pkg="$2"; shift 2 ;; --output) out="$2"; shift 2 ;; *) shift ;; esac; done\n'
        '  if [[ "$cmd" == install ]]; then mkdir -p "$out"; touch "$out/ok"; fi\n'
        '}\n'
    )
    base_env = {
        'PATH': '/usr/bin:/bin',
        'role': role,
        'output_dir': str(output),
        'build_root': str(build_root),
        'bf16_families': '',
    }

    # Empty scope leaves clean empty exl3/ and fp8/ directories and preserves sibling files.
    subprocess.run(
        ['bash', '-euo', 'pipefail', '-c', fake + block],
        check=True,
        env={**base_env, 'expert_families': ''},
    )
    assert (output / 'exl3').is_dir() and list((output / 'exl3').iterdir()) == []
    assert (output / 'fp8').is_dir() and list((output / 'fp8').iterdir()) == []
    assert (output / 'keep.txt').read_text() == 'sibling'

    # Multi-package scope purges stale subdirs first and preserves every package staged across the loop.
    (output / 'exl3/stale-exl3').mkdir()
    (output / 'fp8/stale-fp8').mkdir()
    subprocess.run(
        ['bash', '-euo', 'pipefail', '-c', fake + block],
        check=True,
        env={**base_env, 'expert_families': 'glm:exl3-k45;glm:fp8;mimo:fp8'},
    )
    assert sorted(p.name for p in (output / 'exl3').iterdir()) == ['exl3-glm-k45']
    assert sorted(p.name for p in (output / 'fp8').iterdir()) == ['fp8-glm', 'fp8-mimo']
    assert (output / 'keep.txt').read_text() == 'sibling'
