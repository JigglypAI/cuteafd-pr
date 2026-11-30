"""scripts/dev/cache-gc: idle selection and the mount/process/lock safety rules."""
import datetime as dt
import fcntl
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
LOADER = importlib.machinery.SourceFileLoader('cache_gc', str(SCRIPT))
SPEC = importlib.util.spec_from_loader('cache_gc', LOADER)
gc = importlib.util.module_from_spec(SPEC)
sys.modules['cache_gc'] = gc  # dataclasses resolve annotations through sys.modules
LOADER.exec_module(gc)

NOW = time.time()
OLD = NOW - 30 * 86400


def make(path, age=OLD, size=16):
    """A file at path (parents created), with every created entry back-dated to age."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)
    return touch(path, age)


def touch(path, age):
    os.utime(path, (age, age), follow_symlinks=False)
    return path


def backdate(root, age=OLD):
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            touch(Path(directory) / name, age)
    touch(root, age)


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / 'cuteafd'
    make(root / 'builds/idle/target/debug/big.rlib')
    make(root / 'builds/fresh/target/debug/big.rlib')
    make(root / 'builds/fresh/STATUS.md', age=NOW)  # one fresh file keeps the whole task
    make(root / 'builds/active/STATUS.md', age=NOW)
    make(root / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob')
    make(root / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib')
    make(root / 'builds/active/base/tmp/old')
    make(root / 'builds/compiler-cache/kache/x86_64/blob')
    make(root / 'builds/codex-runs/brief.md')
    make(root / 'wip-run/slot/serve-default/bin/cuteafd')
    make(root / 'wip-run/inst/slot/serve-x/lib/libcuteafd_native.so')
    make(root / 'wip-run/slot2.tmp/raw/cuteafd')
    make(root / 'wip-run/live/serve-default/bin/cuteafd', age=NOW)
    for store in ('bench/bench.sqlite', 'fidelity/rows/a.json', 'console/secret', 'instances/default/usage/usage.sqlite',
                  'jit/abc/x86_64/triton/k', 'kache/x86_64/b', 'sccache/x86_64/c', 'cargo-home/x86_64/registry/r',
                  'hwq/q', 'tools/x86_64/kache', 'wip-slots/s.json', 'run-config/a.config'):
        make(root / store)
    make(root / 'gpu1.lock', size=0)
    backdate(root / 'builds/idle')
    for path in (root / 'builds/active/head', root / 'builds/active/base', root / 'builds/active/head/tmp',
                 root / 'builds/active/head/target-cpu-gate'):
        backdate(path)
    for path in (root / 'wip-run/slot', root / 'wip-run/inst', root / 'wip-run/slot2.tmp'):
        backdate(path)
    return root


def chosen(root, env=None, days=7):
    selected, kept = gc.plan(root, days, NOW, env or gc.Environment())
    return {str(c.path.relative_to(root)) for c in selected}, {str(c.path.relative_to(root)): c.reason for c in kept}


def test_selects_only_idle_scratch_and_never_shared_stores(cache):
    selected, kept = chosen(cache)
    assert selected == {'builds/idle', 'builds/active/head/tmp', 'builds/active/head/target-cpu-gate',
                        'builds/active/base/tmp', 'wip-run/slot/serve-default', 'wip-run/inst/slot/serve-x',
                        'wip-run/slot2.tmp'}
    assert kept == {}
    # Fresh anywhere inside keeps the entry; shared stores are never even candidates.
    assert not any(p.startswith(('builds/fresh', 'builds/compiler-cache', 'builds/codex-runs', 'wip-run/live'))
                   for p in selected)
    roots = {str(c.path.relative_to(cache)).split('/')[0] for c in gc.candidates(cache)}
    assert roots == {'builds', 'wip-run'}


def test_days_threshold(cache):
    selected, _ = chosen(cache, days=60)
    assert selected == set()


def test_directory_mtime_counts_too(cache):
    touch(cache / 'builds/idle/target/debug', NOW)  # a file was just deleted there: still active
    selected, _ = chosen(cache)
    assert 'builds/idle' not in selected


@pytest.mark.parametrize('mount, protected', [
    ('builds/idle', 'builds/idle'),                       # is the mount source
    ('builds/idle/target', 'builds/idle'),                # contains the mount source
    ('builds', 'builds/idle'),                            # inside the mount source
    ('builds/active/head/tmp/pytest', 'builds/active/head/tmp'),
])
def test_container_mount_sources_are_never_deleted(cache, mount, protected):
    env = gc.Environment(mounts=[gc.real(cache / mount)])
    selected, kept = chosen(cache, env)
    assert protected not in selected
    assert 'mounted by a Docker container' in kept[protected]


def test_unrelated_mount_does_not_protect(cache):
    env = gc.Environment(mounts=[gc.real(cache / 'builds/idle-not')], busy=[gc.real(cache / 'builds/idler')])
    selected, _ = chosen(cache, env)
    assert 'builds/idle' in selected  # path-component match, not string prefix


def test_process_cwd_or_open_file_protects(cache):
    env = gc.Environment(busy=[gc.real(cache / 'builds/idle/target/debug')])
    selected, kept = chosen(cache, env)
    assert 'builds/idle' not in selected and 'in use by a process' in kept['builds/idle']


def test_held_lock_inside_protects(cache):
    inode = (cache / 'builds/idle/target/debug/big.rlib').stat().st_ino
    selected, kept = chosen(cache, gc.Environment(held_inodes={inode}))
    assert 'builds/idle' not in selected and 'locked file' in kept['builds/idle']


def test_live_process_scan_sees_cwd_and_open_files(cache):
    target = cache / 'builds/idle/target/debug'
    held = cache / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob'
    process = subprocess.Popen([sys.executable, '-c', f'f = open({str(held)!r}); import time; time.sleep(30)'],
                               cwd=target)
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            busy, _ = gc.process_paths(cache)
            if gc.real(held) in busy:
                break
            time.sleep(0.05)
        assert gc.real(target) in busy and gc.real(held) in busy
    finally:
        process.kill()
        process.wait()


def test_held_flock_is_found_in_proc_locks(cache):
    path = cache / 'builds/idle/target/debug/big.rlib'
    with open(path) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert path.stat().st_ino in gc.held_lock_inodes()


def test_unreadable_or_foreign_directories_are_kept(cache):
    locked = cache / 'builds/idle/target'
    locked.chmod(0o000)
    try:
        selected, kept = chosen(cache)
    finally:
        locked.chmod(0o755)
    if os.getuid() == 0:
        pytest.skip('root reads everything')
    assert 'builds/idle' not in selected and 'unreadable' in kept['builds/idle']


def test_remove_handles_read_only_directories(tmp_path):
    tree = tmp_path / 'tree'
    make(tree / 'a/b/c')
    (tree / 'a/b').chmod(0o500)
    (tree / 'a').chmod(0o500)
    gc.remove(tree)
    assert not tree.exists()


def run_script(cache, *args, path=None):
    env = {**os.environ, 'PATH': path if path is not None else os.environ['PATH']}
    return subprocess.run([sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune', '--no-placement-prune', *args],
                          capture_output=True, text=True, env=env, timeout=120)


def fake_docker(tmp_path, mounts, fail=False):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    docker = bin_dir / 'docker'
    lines = '\n'.join(str(m) for m in mounts)
    docker.write_text('#!/bin/sh\n' + ('exit 1\n' if fail else '') +
                      f'case "$1" in ps) echo abc ;; inspect) printf "%s\\n" "{lines}" ;; esac\n')
    docker.chmod(0o755)
    return f'{bin_dir}:{os.environ["PATH"]}'


def test_dry_run_deletes_nothing_and_logs_nothing(cache, tmp_path):
    result = run_script(cache, '--dry-run', path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert 'would delete build' in result.stdout and str(cache / 'builds/idle') in result.stdout
    assert (cache / 'builds/idle').exists() and not (cache / 'cache-gc.log').exists()


def test_run_deletes_idle_keeps_mounted_and_logs_one_line(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [cache / 'wip-run/slot/serve-default']))
    assert result.returncode == 0, result.stderr
    assert not (cache / 'builds/idle').exists()
    assert not (cache / 'builds/active/head/tmp').exists()
    assert (cache / 'builds/active/STATUS.md').exists() and (cache / 'builds/fresh').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()  # mounted by a container
    assert not (cache / 'wip-run/inst').exists()  # emptied, then pruned
    for store in ('bench', 'fidelity', 'console', 'instances', 'jit', 'kache', 'sccache', 'cargo-home', 'hwq',
                  'tools', 'wip-slots', 'run-config', 'gpu1.lock', 'builds/compiler-cache', 'builds/codex-runs'):
        assert (cache / store).exists(), store
    log = (cache / 'cache-gc.log').read_text().splitlines()
    assert len(log) == 1 and 'deleted 6/6' in log[0] and 'freed' in log[0] and '(df)' in log[0]
    assert 'kept 1' in log[0]


def test_docker_failure_aborts_without_deleting(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [], fail=True))
    assert result.returncode == 2
    assert 'deleting nothing' in result.stderr
    assert (cache / 'builds/idle').exists()


def write_pins(cache, pins, schema=1):
    payload = {'schema': schema, 'pins': pins}
    (cache / gc.PINS_FILE).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def test_active_evidence_pins_protect_builds_wip_run_and_nested_candidates(cache, tmp_path):
    today = dt.date.today()
    expires_today = today.isoformat()
    expires_future = (today + dt.timedelta(days=14)).isoformat()
    # Empty pinned directory under wip-run must also survive prune_empty.
    empty_pinned = cache / 'wip-run/pinned-empty/slot'
    empty_pinned.mkdir(parents=True)
    backdate(cache / 'wip-run/pinned-empty')
    write_pins(cache, [
        {'path': 'builds/idle/target', 'owner': 'agy', 'expires': expires_today, 'reason': 'Item #94 exact-day pin'},
        {'path': 'builds/active', 'owner': 'claude', 'expires': expires_future, 'reason': 'Keep active cpu-gate scratch'},
        {'path': 'wip-run/slot/serve-default', 'owner': 'codex', 'expires': expires_future, 'reason': 'Staged wip evidence'},
        {'path': 'wip-run/pinned-empty/slot', 'owner': 'agy', 'expires': expires_future, 'reason': 'Empty pinned slot'},
    ])
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert (cache / 'builds/idle/target/debug/big.rlib').exists()
    assert (cache / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob').exists()
    assert (cache / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib').exists()
    assert (cache / 'builds/active/base/tmp/old').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()
    assert empty_pinned.exists()
    # Unpinned idle wip-run entries are still deleted normally.
    assert not (cache / 'wip-run/inst').exists()
    assert not (cache / 'wip-run/slot2.tmp').exists()
    assert f'pinned by agy until {expires_today}: Item #94 exact-day pin' in result.stdout
    assert f'pinned by claude until {expires_future}: Keep active cpu-gate scratch' in result.stdout
    assert f'pinned by codex until {expires_future}: Staged wip evidence' in result.stdout
    assert (cache / gc.PINS_FILE).exists()


def test_expired_evidence_pin_does_not_protect_and_is_logged(cache, tmp_path):
    yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    env_path = fake_docker(tmp_path, [])
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': yesterday, 'reason': 'Old completed item'},
    ])
    dry = run_script(cache, '--dry-run', path=env_path)
    assert dry.returncode == 0, dry.stderr
    assert 'expired evidence pin (not protecting): builds/idle' in dry.stderr
    assert f'expired={yesterday}' in dry.stderr
    assert 'would delete build' in dry.stdout and str(cache / 'builds/idle') in dry.stdout
    assert (cache / 'builds/idle').exists()

    live = run_script(cache, path=env_path)
    assert live.returncode == 0, live.stderr
    assert 'expired evidence pin (not protecting): builds/idle' in live.stderr
    assert not (cache / 'builds/idle').exists()


def test_unrelated_pin_name_prefix_does_not_protect(cache):
    future = (dt.date.today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/idle-other', 'owner': 'agy', 'expires': future, 'reason': 'Different dir'},
    ])
    active, expired = gc.load_pins(cache)
    assert len(active) == 1 and not expired
    selected, kept = chosen(cache, gc.Environment(pins=active))
    assert 'builds/idle' in selected and 'builds/idle' not in kept


@pytest.mark.parametrize('raw_content', [
    '{not valid json',
    '[]',
    json.dumps({'schema': 2, 'pins': []}),
    json.dumps({'schema': True, 'pins': []}),
    json.dumps({'schema': 1, 'pins': [], 'extra': 1}),
    json.dumps({'schema': 1, 'pins': 'not-a-list'}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-31'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expiry': '2026-12-31', 'reason': 'typo'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': '', 'expires': '2026-12-31', 'reason': 'empty owner'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'bad\nline'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-2-5', 'reason': 'bad date fmt'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-02-30', 'reason': 'bad cal date'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': '/abs/builds/idle', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'abs path'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/../kache', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'traversal'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'global disable'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'wip-run', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'global disable'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'kache/x86_64', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'wrong root'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/*', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'wildcard'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle?', 'owner': 'agy', 'expires': '2026-12-31', 'reason': 'wildcard'}]}),
])
def test_malformed_or_invalid_pin_manifest_fails_closed_without_deleting(cache, tmp_path, raw_content):
    (cache / gc.PINS_FILE).write_text(raw_content, encoding='utf-8')
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert result.returncode == 2
    assert 'invalid evidence pin manifest' in result.stderr
    assert 'deleting nothing' in result.stderr
    assert (cache / 'builds/idle').exists()
    assert (cache / 'wip-run/slot2.tmp').exists()
    assert not (cache / 'cache-gc.log').exists()


def test_escaping_symlink_pin_and_manifest_symlink_fail_closed(cache, tmp_path):
    env_path = fake_docker(tmp_path, [])
    outside = tmp_path / 'outside'
    outside.mkdir()
    escape = cache / 'builds/escape'
    escape.symlink_to(outside)
    future = (dt.date.today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [{'path': 'builds/escape', 'owner': 'agy', 'expires': future, 'reason': 'symlink escape'}])
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Symlink pointing back to builds/ itself must also fail closed (cannot disable GC globally).
    escape.unlink()
    escape.symlink_to(cache / 'builds')
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Manifest file itself as a symlink escaping cache root must fail closed.
    escape.unlink()
    outside_pins = outside / 'pins.json'
    outside_pins.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    (cache / gc.PINS_FILE).unlink()
    (cache / gc.PINS_FILE).symlink_to(outside_pins)
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'symlink escapes cache root' in result.stderr
    assert (cache / 'builds/idle').exists()
