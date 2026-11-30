"""scripts/dev/prune-placement-inputs: keep every referenced publication, delete only the rest."""
import datetime as dt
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
SCRIPT = ROOT / 'scripts/dev/prune-placement-inputs'
LOADER = importlib.machinery.SourceFileLoader('prune_placement_inputs', str(SCRIPT))
SPEC = importlib.util.spec_from_loader('prune_placement_inputs', LOADER)
prune = importlib.util.module_from_spec(SPEC)
sys.modules['prune_placement_inputs'] = prune
LOADER.exec_module(prune)

NOW = time.time()


def sha(index):
    return f'{index:040x}'


def publish(store, name, commit, age_days):
    path = store / name
    (path / 'share').mkdir(parents=True)
    (path / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': commit, 'files': {}}, indent=2))
    (path / 'share/PROGRAMS.json').write_text('{}')
    stamp = NOW - age_days * 86400
    for item in (path / 'share/PROGRAMS.json', path / 'share', path / 'INPUTS.json', path):
        os.utime(item, (stamp, stamp), follow_symlinks=False)
    return path


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / 'cuteafd'
    store = root / 'builds/placement-inputs'
    v4 = root / 'builds/v4-placement-inputs'
    for index in range(1, 9):  # 1 newest .. 8 oldest
        publish(store, sha(index), sha(index), age_days=index)
    publish(v4, sha(101), sha(101), age_days=1)
    publish(v4, sha(102), sha(102), age_days=2)
    (store / 'current').symlink_to(sha(6))
    (v4 / 'current').symlink_to(sha(102))
    (store / 'by-key').mkdir()
    (store / 'by-key/abc').symlink_to(f'../{sha(7)}')
    # Not publications: staging, logs, expect files, and a link escaping the store.
    (store / 'staging-x/programs').mkdir(parents=True)
    (store / 'export.log').write_text('log')
    outside = tmp_path / 'outside'
    publish(outside, sha(200), sha(200), age_days=30)
    (store / sha(200)).symlink_to(outside / sha(200))
    # A link inside a doomed publication must not be followed by the delete.
    (store / sha(8) / 'share/escape').symlink_to(outside / sha(200))
    # A sealed WIP slot built from commit 5.
    slot = root / 'builds/wip-x/slots/c/coordinator'
    (slot / 'workspace').mkdir(parents=True)
    (slot / 'META.json').write_text('{}')
    (slot / 'workspace/BUILD_IDENTITY.json').write_text(json.dumps({'commit': sha(5), 'dirty': False}))
    return root


def references(cache, heads=None, mounts=(), busy=()):
    return prune.References(heads=heads or {}, slots=prune.sealed_slot_commits(cache / 'builds'),
                            gc=prune.GC.Environment(mounts=[Path(os.path.realpath(m)) for m in mounts],
                                                    busy=[Path(os.path.realpath(b)) for b in busy]))


def names(publications):
    return {p.path.name for p in publications}


def test_keeps_links_open_prs_sealed_slots_mounts_processes_and_newest(cache):
    store = cache / 'builds/placement-inputs'
    chosen, kept = prune.plan(cache, 2, references(
        cache, heads={sha(4): 2900}, mounts=[store / sha(3) / 'share'], busy=[store / sha(8) / 'share/PROGRAMS.json']))
    reasons = {p.path.name: p.reason for p in kept}
    assert names(chosen) == set()  # everything in this fixture is referenced
    assert reasons[sha(1)] == reasons[sha(2)] == 'among the 2 newest'
    assert 'mounted by a Docker container' in reasons[sha(3)]
    assert reasons[sha(4)] == 'commit on open PR #2900'
    assert reasons[sha(5)] == 'source of sealed WIP slot wip-x/slots/c/coordinator'
    assert reasons[sha(6)] == 'target of current'
    assert reasons[sha(7)] == 'target of by-key/abc'
    assert 'in use by a process' in reasons[sha(8)]
    assert sha(102) in reasons and reasons[sha(101)] == 'among the 2 newest'


def test_unreferenced_publications_are_chosen_with_sizes_and_nothing_else(cache):
    chosen, kept = prune.plan(cache, 2, references(cache))
    assert names(chosen) == {sha(3), sha(4), sha(8)}
    assert all(p.allocated > 0 and p.store == 'placement-inputs' for p in chosen)
    assert sha(200) not in names(chosen) | names(kept)  # a symlinked entry is never a publication


def run(cache, monkeypatch, *args, heads=None, mounts=None):
    monkeypatch.setattr(prune, 'open_pr_commits', lambda repository=prune.REPOSITORY: heads)
    monkeypatch.setattr(prune.GC, 'docker_mounts', lambda: mounts)
    monkeypatch.setattr(prune.GC, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    return prune.main(['--root', str(cache), '--keep-newest', '2', *args])


def test_dry_run_is_the_default_and_deletes_nothing(cache, monkeypatch, capsys):
    assert run(cache, monkeypatch, heads={}, mounts=[]) == 0
    out = capsys.readouterr().out
    assert sum(line.startswith('would delete ') for line in out.splitlines()) == 3 and 'would delete 3' in out
    assert all((cache / 'builds/placement-inputs' / sha(i)).is_dir() for i in range(1, 9))
    assert not (cache / 'cache-gc.log').exists()


def test_delete_removes_only_unreferenced_and_never_current_or_outside(cache, monkeypatch, tmp_path):
    store = cache / 'builds/placement-inputs'
    assert run(cache, monkeypatch, '--delete', heads={sha(4): 1}, mounts=[]) == 0
    assert not (store / sha(3)).exists() and not (store / sha(8)).exists()
    for index in (1, 2, 4, 5, 6, 7):
        assert (store / sha(index) / 'INPUTS.json').is_file()
    assert (store / 'current').is_symlink() and os.readlink(store / 'current') == sha(6)
    assert (store / 'by-key/abc').is_symlink()
    assert (store / sha(200)).is_symlink() and (tmp_path / 'outside' / sha(200) / 'INPUTS.json').is_file()
    assert (store / 'staging-x/programs').is_dir() and (store / 'export.log').is_file()
    assert (cache / 'builds/v4-placement-inputs' / sha(102)).is_dir()
    log = (cache / 'cache-gc.log').read_text().splitlines()
    assert len(log) == 1 and 'deleted 2/2' in log[0]


@pytest.mark.parametrize('heads,mounts', [(None, []), ({}, None)])
def test_unlistable_prs_or_containers_delete_nothing(cache, monkeypatch, heads, mounts):
    assert run(cache, monkeypatch, '--delete', heads=heads, mounts=mounts) == 2
    assert all((cache / 'builds/placement-inputs' / sha(i)).is_dir() for i in range(1, 9))


def test_cache_gc_runs_the_prune_dry_unless_deleting(cache, tmp_path):
    import subprocess
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool, body in (('docker', 'case "$1" in ps) ;; esac\n'), ('gh', 'echo \'{"data":{"repository":{"pullRequests":{"pageInfo":{"hasNextPage":false},"nodes":[]}}}}\'\n')):
        (bin_dir / tool).write_text('#!/bin/sh\n' + body)
        (bin_dir / tool).chmod(0o755)
    env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}'}
    for index in range(300, 310):  # ten newer publications push the old ones past --keep-newest 10
        publish(cache / 'builds/placement-inputs', sha(index), sha(index), age_days=0.1)
    command = [sys.executable, str(ROOT / 'scripts/dev/cache-gc'), '--root', str(cache), '--no-docker-prune',
               '--days', '10000']
    dry = subprocess.run([*command, '--dry-run'], capture_output=True, text=True, env=env, timeout=120)
    assert dry.returncode == 0, dry.stderr
    assert 'placement publications: would delete' in dry.stdout
    assert (cache / 'builds/placement-inputs' / sha(8)).is_dir()
    real = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
    assert real.returncode == 0, real.stderr
    assert not (cache / 'builds/placement-inputs' / sha(8)).exists()
    assert (cache / 'builds/placement-inputs' / sha(6)).is_dir()  # current
    assert (cache / 'builds/placement-inputs' / sha(5)).is_dir()  # sealed slot


def test_open_pr_rule_covers_branch_commits_and_force_pushed_heads(monkeypatch):
    import subprocess
    pages = [
        {'pageInfo': {'hasNextPage': True, 'endCursor': 'c1'}, 'nodes': [
            {'number': 2877, 'headRefOid': sha(1), 'commits': {'totalCount': 2, 'nodes': [
                {'commit': {'oid': sha(2)}}, {'commit': {'oid': sha(1)}}]},
             'timelineItems': {'nodes': [{'beforeCommit': {'oid': sha(3)}, 'afterCommit': {'oid': sha(1)}}, {}]}}]},
        {'pageInfo': {'hasNextPage': False, 'endCursor': None}, 'nodes': [
            {'number': 2878, 'headRefOid': sha(4), 'commits': {'totalCount': 1, 'nodes': [{'commit': {'oid': sha(4)}}]},
             'timelineItems': {'nodes': []}}]}]
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        page = pages[len(calls) - 1]
        return subprocess.CompletedProcess(command, 0, json.dumps(
            {'data': {'repository': {'pullRequests': page}}}), '')

    monkeypatch.setattr(prune.subprocess, 'run', fake_run)
    assert prune.open_pr_commits() == {sha(1): 2877, sha(2): 2877, sha(3): 2877, sha(4): 2878}
    assert 'after=c1' in calls[1]
    pages[1]['nodes'][0]['commits']['totalCount'] = 400  # truncated history refuses, never under-protects
    calls.clear()
    assert prune.open_pr_commits() is None
    monkeypatch.setattr(prune.subprocess, 'run', lambda command, **kwargs: subprocess.CompletedProcess(command, 1, '', 'x'))
    assert prune.open_pr_commits() is None


def test_store_ancestor_mounts_do_not_protect_but_store_and_inside_mounts_do(cache):
    store = cache / 'builds/placement-inputs'
    for ancestor in (cache.parent, cache, cache / 'builds'):
        chosen, _ = prune.plan(cache, 2, references(cache, mounts=[ancestor]))
        assert names(chosen) == {sha(3), sha(4), sha(8)}, ancestor
    chosen, kept = prune.plan(cache, 2, references(cache, mounts=[store]))
    assert not names(chosen) and all(p.reason for p in kept)
    chosen, kept = prune.plan(cache, 2, references(cache, mounts=[store / sha(3), store / sha(8) / 'share']))
    assert names(chosen) == {sha(4)}
    chosen, _ = prune.plan(cache, 2, references(cache, mounts=[store / 'staging-x']))  # not a publication
    assert names(chosen) == {sha(3), sha(4), sha(8)}
    chosen, _ = prune.plan(cache, 2, references(cache, mounts=[store / 'current']))  # resolves to its target
    assert sha(6) not in names(chosen)


def _fake_tools(tmp_path, *, docker_fail=False, gh_fail=False):
    bin_dir = tmp_path / 'bin_tools'
    bin_dir.mkdir(exist_ok=True)
    docker_body = 'exit 1\n' if docker_fail else 'case "$1" in ps) ;; esac\n'
    gh_body = ('exit 1\n' if gh_fail else
               'echo \'{"data":{"repository":{"pullRequests":{"pageInfo":{"hasNextPage":false},"nodes":[]}}}}\'\n')
    for tool, body in (('docker', docker_body), ('gh', gh_body)):
        script = bin_dir / tool
        script.write_text('#!/bin/sh\n' + body)
        script.chmod(0o755)
    return {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}'}


def _write_pins(cache, pins):
    (cache / prune.GC.PINS_FILE).write_text(json.dumps({'schema': 1, 'pins': pins}, indent=2) + '\n', encoding='utf-8')


def test_active_and_grace_evidence_pins_keep_placement_publications_direct_and_via_cache_gc(cache, tmp_path):
    store = cache / 'builds/placement-inputs'
    v4 = cache / 'builds/v4-placement-inputs'
    # Add 10 newer publications to push sha(3), sha(4), sha(8) past --keep-newest 10 for cache-gc too.
    for index in range(300, 310):
        publish(store, sha(index), sha(index), age_days=0.1)
    # Also add an extra older v4 publication that is unreferenced except via store-level grace pin.
    publish(v4, sha(103), sha(103), age_days=20)
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    future = (today_utc + dt.timedelta(days=14)).isoformat()
    in_grace = (today_utc - dt.timedelta(days=3)).isoformat()  # within 7-day post-expiry grace window
    _write_pins(cache, [
        {'path': f'builds/placement-inputs/{sha(8)}', 'owner': 'agy', 'expires': future, 'reason': 'Exact pinned pub'},
        {'path': f'builds/placement-inputs/{sha(3)}/INPUTS.json', 'owner': 'claude', 'expires': future, 'reason': 'Child file pin'},
        {'path': 'builds/v4-placement-inputs', 'owner': 'codex', 'expires': in_grace, 'reason': 'Whole store grace pin'},
    ])
    env = _fake_tools(tmp_path)

    # 1. Direct real script invocation (dry-run then --delete with --keep-newest 2).
    direct_dry = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '2', '--verbose'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert direct_dry.returncode == 0, direct_dry.stderr
    assert f'pinned by agy until {future}' in direct_dry.stdout
    assert f'pinned by claude until {future}' in direct_dry.stdout
    assert f'pinned by codex until {in_grace} (grace' in direct_dry.stdout
    assert sha(8) not in direct_dry.stdout.split('kept')[0]

    direct_del = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '2', '--delete', '--verbose'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert direct_del.returncode == 0, direct_del.stderr
    # Pinned publications (exact, child-pinned, and parent-store grace-pinned) MUST survive.
    assert (store / sha(8) / 'INPUTS.json').is_file()
    assert (store / sha(3) / 'INPUTS.json').is_file()
    assert (v4 / sha(103) / 'INPUTS.json').is_file()
    # Unpinned unreferenced publication sha(4) is deleted normally.
    assert not (store / sha(4)).exists()

    # 2. Invoked through real cache-gc (with placement cleanup ON, default --keep-newest 10).
    for index in range(310, 320):  # ensure 10 newer pubs push sha(3), sha(8), sha(9) past --keep-newest 10
        publish(store, sha(index), sha(index), age_days=0.05)
    for index in range(410, 420):  # ensure 10 newer v4 pubs push sha(103) past --keep-newest 10
        publish(v4, sha(index), sha(index), age_days=0.05)
    publish(store, sha(9), sha(9), age_days=25)  # unpinned doomed pub for cache-gc pass
    via_gc = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/dev/cache-gc'), '--root', str(cache),
         '--no-docker-prune', '--days', '10000'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert via_gc.returncode == 0, via_gc.stderr
    assert (store / sha(8) / 'INPUTS.json').is_file()
    assert (store / sha(3) / 'INPUTS.json').is_file()
    assert (v4 / sha(103) / 'INPUTS.json').is_file()
    assert not (store / sha(9)).exists()


def test_expired_evidence_pin_past_grace_allows_placement_pruning_direct_and_via_cache_gc(cache, tmp_path):
    store = cache / 'builds/placement-inputs'
    for index in range(300, 310):
        publish(store, sha(index), sha(index), age_days=0.1)
    publish(store, sha(9), sha(9), age_days=25)
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    expired = (today_utc - dt.timedelta(days=8)).isoformat()  # strictly past 7-day grace window
    _write_pins(cache, [
        {'path': f'builds/placement-inputs/{sha(8)}', 'owner': 'agy', 'expires': expired, 'reason': 'Expired direct'},
        {'path': f'builds/placement-inputs/{sha(9)}', 'owner': 'agy', 'expires': expired, 'reason': 'Expired via gc'},
    ])
    env = _fake_tools(tmp_path)

    # Direct invocation deletes expired sha(8) and sha(9).
    direct = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '10', '--delete'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert direct.returncode == 0, direct.stderr
    assert f'expired evidence pin (not protecting): builds/placement-inputs/{sha(8)}' in direct.stderr
    assert not (store / sha(8)).exists()
    assert not (store / sha(9)).exists()

    # Recreate sha(9) and verify cache-gc also prunes past-grace expired placement pin.
    publish(store, sha(9), sha(9), age_days=25)
    via_gc = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/dev/cache-gc'), '--root', str(cache),
         '--no-docker-prune', '--days', '10000'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert via_gc.returncode == 0, via_gc.stderr
    assert not (store / sha(9)).exists()


@pytest.mark.parametrize('bad_manifest', [
    '{not valid json',
    '{"schema": 1, "pins": [], "pins": []}',
])
def test_bad_manifest_stops_placement_prune_exit_2_direct_and_via_cache_gc(cache, tmp_path, bad_manifest):
    store = cache / 'builds/placement-inputs'
    for index in range(300, 310):
        publish(store, sha(index), sha(index), age_days=0.1)
    (cache / prune.GC.PINS_FILE).write_text(bad_manifest, encoding='utf-8')
    env = _fake_tools(tmp_path)

    # Direct dry-run: exits 2, deletes nothing, does not write cache-gc.log.
    dry = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '2'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert dry.returncode == 2
    assert 'invalid evidence pin manifest' in dry.stderr
    assert 'deleting nothing' in dry.stderr
    assert (store / sha(8)).is_dir()
    assert not (cache / 'cache-gc.log').exists()

    # Direct --delete: exits 2, deletes nothing, logs ABORTED exit=2 to cache-gc.log.
    direct = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '2', '--delete'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert direct.returncode == 2
    assert 'invalid evidence pin manifest' in direct.stderr
    assert (store / sha(8)).is_dir() and (store / sha(4)).is_dir() and (store / sha(3)).is_dir()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/0' in log_lines[0]

    # Via cache-gc (with placement cleanup ON): exits 2, deletes nothing, logs ABORTED exit=2.
    via_gc = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/dev/cache-gc'), '--root', str(cache),
         '--no-docker-prune', '--days', '10000'],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert via_gc.returncode == 2
    assert 'invalid evidence pin manifest' in via_gc.stderr
    assert (store / sha(8)).is_dir() and (store / sha(4)).is_dir() and (store / sha(3)).is_dir()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 2
    assert 'ABORTED exit=2' in log_lines[1]


def test_mid_run_manifest_corruption_stops_placement_prune_with_exit_2_and_logs_aborted(cache, monkeypatch):
    store = cache / 'builds/placement-inputs'
    real_remove = prune.remove
    removed = []

    def corrupt_after_first(publication, store_dir):
        real_remove(publication, store_dir)
        removed.append(publication.path.name)
        if len(removed) == 1:
            (cache / prune.GC.PINS_FILE).write_text('{corrupt mid-run', encoding='utf-8')

    monkeypatch.setattr(prune, 'remove', corrupt_after_first)
    code = run(cache, monkeypatch, '--delete', heads={}, mounts=[])
    assert code == 2
    assert len(removed) == 1
    # Two of the three eligible publications (sha 3, 4, 8) remain untouched after abort.
    remaining = [s for s in (sha(3), sha(4), sha(8)) if (store / s).is_dir()]
    assert len(remaining) == 2
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=1/3' in log_lines[0] and 'errors=0' in log_lines[0]


def test_mid_run_abort_in_placement_prune_preserves_error_count_and_verbose_kept(cache, monkeypatch, capsys):
    # Review #292 NIT 1 & NIT 3: earlier OSError count and --verbose kept lines are preserved on mid-run abort.
    store = cache / 'builds/placement-inputs'
    calls = []

    def fail_then_corrupt(publication, store_dir):
        calls.append(publication.path.name)
        if len(calls) == 1:
            (cache / prune.GC.PINS_FILE).write_text('{corrupt after oserror', encoding='utf-8')
            raise OSError('simulated publication delete error')
        raise AssertionError(f'unexpected second remove: {publication.path}')

    monkeypatch.setattr(prune, 'remove', fail_then_corrupt)
    code = run(cache, monkeypatch, '--delete', '--verbose', heads={}, mounts=[])
    assert code == 2
    out = capsys.readouterr().out
    assert 'kept         placement-inputs' in out and 'target of current' in out
    assert 'ABORTED exit=2' in out and 'errors=1' in out
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/3' in log_lines[0] and 'errors=1' in log_lines[0]
    assert all((store / s).is_dir() for s in (sha(3), sha(4), sha(8)))


def test_expired_escaping_symlink_in_placement_prune_vs_grace_cutoff(cache, tmp_path, monkeypatch):
    # Review #292 I1: grace-window escaping symlink halts placement prune (exit 2); expired one does not.
    store = cache / 'builds/placement-inputs'
    outside = tmp_path / 'outside_escape'
    outside.mkdir()
    (store / 'repointed_pub').symlink_to(outside)
    _write_pins(cache, [
        {'path': 'builds/placement-inputs/repointed_pub', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Old link'},
    ])
    monkeypatch.setattr(prune, 'open_pr_commits', lambda repository=prune.REPOSITORY: {})
    monkeypatch.setattr(prune.GC, 'docker_mounts', lambda: [])
    monkeypatch.setattr(prune.GC, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    args = type('Args', (), {'delete': True, 'keep_newest': 2, 'verbose': False})()

    t_grace = dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
    t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)

    assert prune.run(cache, args, now_utc=t_grace) == 2
    assert (store / sha(8)).is_dir()

    assert prune.run(cache, args, now_utc=t_expired) == 0
    assert not (store / sha(8)).exists()


def test_oserror_and_000_dir_in_placement_prune_fail_closed_exit_2(cache, tmp_path, monkeypatch):
    # Review #310 I1 + #2724: EIO (start & mid-run reread) and 0o000 dir in prune-placement-inputs
    # fail closed with exit 2 and ABORTED log line (deleted & kept counts preserved).
    import errno
    store = cache / 'builds/placement-inputs'
    future = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=10)).isoformat()
    _write_pins(cache, [
        {'path': f'builds/placement-inputs/{sha(8)}', 'owner': 'agy', 'expires': future, 'reason': 'EIO placement pin'},
    ])
    orig_stat = os.stat
    target_real = prune.GC.real(store / sha(8))

    # 1. Start-of-run EIO fails closed exit 2 without deleting anything.
    def fail_eio(path, *args, **kwargs):
        if Path(path) == target_real:
            raise OSError(errno.EIO, 'Simulated placement EIO', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', fail_eio)
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    assert (store / sha(3)).is_dir() and (store / sha(4)).is_dir() and (store / sha(8)).is_dir()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1 and 'ABORTED exit=2' in log_lines[0] and "pins[0].path cannot stat" in log_lines[0]

    # 2. Mid-run reread EIO after deleting 1st unpinned publication (sha 3 or 4) stops with exit 2 + counts.
    (cache / 'cache-gc.log').unlink()
    reread = {'trigger': False}
    real_remove = prune.remove

    def trigger_after_first(publication, store_dir):
        real_remove(publication, store_dir)
        reread['trigger'] = True

    def fail_midrun_eio(path, *args, **kwargs):
        if reread['trigger'] and Path(path) == target_real:
            raise OSError(errno.EIO, 'Simulated mid-run placement EIO', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(prune, 'remove', trigger_after_first)
    monkeypatch.setattr(os, 'stat', fail_midrun_eio)
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    monkeypatch.setattr(prune, 'remove', real_remove)
    mid_log = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(mid_log) == 1
    assert 'ABORTED exit=2' in mid_log[0] and 'deleted=1/2' in mid_log[0] and 'kept=8' in mid_log[0] and 'errors=0' in mid_log[0]

    # 3. Real 0o000 unsearchable folder via real prune-placement-inputs subprocess (when non-root).
    if os.geteuid() != 0:
        locked = cache / 'builds/locked_pub_dir'
        (locked / 'secret').mkdir(parents=True)
        holder = cache / 'builds/holder_pub_locked'
        holder.mkdir(parents=True)
        (holder / 'link').symlink_to('../locked_pub_dir/secret')
        _write_pins(cache, [
            {'path': 'builds/holder_pub_locked/link', 'owner': 'agy', 'expires': future, 'reason': '000 dir placement'},
        ])
        (cache / 'cache-gc.log').unlink()
        env = _fake_tools(tmp_path)
        locked.chmod(0o000)
        try:
            res = subprocess.run(
                [sys.executable, str(SCRIPT), '--root', str(cache), '--keep-newest', '2', '--delete'],
                capture_output=True, text=True, env=env, timeout=60,
            )
        finally:
            locked.chmod(0o755)
        assert res.returncode == 2
        assert "pins[0].path cannot stat 'builds/holder_pub_locked/link'" in res.stderr
        assert 'Traceback' not in res.stderr
        sub_log = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
        assert len(sub_log) == 1 and 'ABORTED exit=2' in sub_log[0]
