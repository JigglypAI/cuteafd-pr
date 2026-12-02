"""scripts/dev/land-pr: verify, merge, then promote current on every host, fail-closed."""
import hashlib
import copy
from datetime import timedelta
from email.utils import format_datetime
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOADER = importlib.machinery.SourceFileLoader('land_pr', str(ROOT / 'scripts/dev/land-pr'))
SPEC = importlib.util.spec_from_loader('land_pr', LOADER)
land = importlib.util.module_from_spec(SPEC)
sys.modules['land_pr'] = land
LOADER.exec_module(land)

FINGERPRINT = {'sparkinfer_revision': 'f' * 40, 'source_tree_sha256': 'e' * 64,
               'engine_sources_sha256': {'python/tools/aot/a.py': '1' * 64}}


def git(cwd, *args):
    return subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
                               'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}).stdout.strip()


def commit(work, name):
    (work / name).write_text(name)
    git(work, 'add', name)
    git(work, 'commit', '-qm', name)
    return git(work, 'rev-parse', 'HEAD')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(store, name, engine_commit, fingerprint=FINGERPRINT, changes=None):
    path = store / name
    (path / 'share').mkdir(parents=True)
    (path / 'share/PROGRAMS.json').write_text('{"programs": []}')
    if changes is not None:
        (path / 'CHANGES.json').write_text(json.dumps(changes))
    files = {'share/PROGRAMS.json': sha256(path / 'share/PROGRAMS.json')}
    (path / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': engine_commit, **fingerprint,
                                                  'files': files}, indent=2))
    return sha256(path / 'INPUTS.json')


class FakeRemote(land.LocalTransport):
    """A second host: its own store directory, reached without ssh."""


@pytest.fixture
def world(tmp_path, monkeypatch):
    origin = tmp_path / 'origin.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'dev', str(origin)], check=True)
    work = tmp_path / 'work'
    subprocess.run(['git', 'clone', '-q', str(origin), str(work)], check=True, capture_output=True)
    git(work, 'checkout', '-q', '-b', 'dev')
    base = commit(work, 'base')
    git(work, 'push', '-q', 'origin', 'dev')
    git(work, 'checkout', '-q', '-b', 'feature')
    head = commit(work, 'feature')
    git(work, 'push', '-q', 'origin', f'{head}:refs/pull/7/head')
    clone = tmp_path / 'coordinator'
    subprocess.run(['git', 'clone', '-q', str(origin), str(clone)], check=True, capture_output=True)
    monkeypatch.setattr(land, 'REPO', clone)
    local, remote = tmp_path / 'raptor/builds', tmp_path / 'maxq/builds'
    for builds in (local, remote):
        for store in land.STORES.values():
            (builds / store).mkdir(parents=True)
    old = publish(local / 'placement-inputs', 'a' * 40, base, fingerprint={**FINGERPRINT, 'source_tree_sha256': 'd' * 64})
    publish(remote / 'placement-inputs', 'a' * 40, base, fingerprint={**FINGERPRINT, 'source_tree_sha256': 'd' * 64})
    v4 = publish(local / 'v4-placement-inputs', 'b' * 40, base)
    publish(remote / 'v4-placement-inputs', 'b' * 40, base)
    for builds in (local, remote):
        (builds / 'placement-inputs/current').symlink_to('a' * 40)
        (builds / 'v4-placement-inputs/current').symlink_to('b' * 40)
    candidate = publish(local / 'placement-inputs', head, head)
    merged = []

    def merge_pr(number, sha):
        merged.append((number, sha))
        git(work, 'checkout', '-q', 'dev')
        git(work, 'merge', '-q', '--no-ff', '-m', f'Merge #{number}', sha)
        git(work, 'push', '-q', 'origin', 'dev')

    pr = {'state': 'OPEN', 'isDraft': False, 'baseRefName': 'dev', 'headRefOid': head}
    hosts = [land.Host('raptor', local, land.LocalTransport()), land.Host('maxq', remote, FakeRemote())]
    return SimpleNamespace(base=base, head=head, local=local, remote=remote, candidate=candidate, old=old, v4=v4,
                           work=work, clone=clone, origin=origin, merged=merged, merge_pr=merge_pr, pr=pr, hosts=hosts)


def args(world, **overrides):
    values = dict(pr=7, match_head_commit=world.head, publication=world.head, inputs_sha256=world.candidate,
                  v4_publication=None, v4_inputs_sha256=None, dry_run=False)
    return SimpleNamespace(**{**values, **overrides})


def run(world, fingerprints=None, hosts=None, **overrides):
    expected = fingerprints or {'all': FINGERPRINT, 'v4': FINGERPRINT}
    return land.run(args(world, **overrides), hosts or world.hosts, fingerprints=lambda head: expected,
                    view=lambda number: world.pr, merge_pr=world.merge_pr)


def link(builds, store='placement-inputs'):
    return os.readlink(builds / store / 'current')


def test_lands_copies_to_the_remote_and_flips_both_hosts(world, capsys):
    assert run(world) == 0
    assert world.merged == [(7, world.head)]
    out = capsys.readouterr()
    dev = git(world.origin, 'rev-parse', 'dev')
    assert f'dev {dev}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head and link(builds, 'v4-placement-inputs') == 'b' * 40
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate
    assert not list(world.remote.glob('placement-inputs/.*tmp*'))
    assert f'maxq:{world.remote}/placement-inputs/current -> {world.head}' in out.out


def test_unchanged_inputs_keep_current_and_still_require_both_hosts_to_agree(world):
    assert run(world, fingerprints={'all': {**FINGERPRINT, 'source_tree_sha256': 'd' * 64}, 'v4': FINGERPRINT},
               publication=None, inputs_sha256=None) == 0
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_changed_inputs_without_a_named_publication_refuse_before_merging(world, capsys):
    assert run(world, publication=None, inputs_sha256=None) == 2
    assert 'changes placement-inputs inputs' in capsys.readouterr().err
    assert world.merged == [] and link(world.local) == 'a' * 40


@pytest.mark.parametrize('mutation,message', [
    ('head', 'head is'), ('draft', 'draft'), ('base', 'targets'), ('stale', 'does not contain origin/dev'),
    ('sha', 'INPUTS.json sha256'), ('commit', 'was published from'), ('pin', 'changes placement-inputs inputs'),
    ('leaks', 'leaks'), ('modified', 'listed file differs'), ('remote-differs', 'differs'), ('current', 'not a real publication directory'),
])
def test_every_failed_check_refuses_before_merging(world, capsys, mutation, message):
    overrides, fingerprints = {}, None
    if mutation == 'head':
        world.pr['headRefOid'] = '0' * 40
    elif mutation == 'draft':
        world.pr['isDraft'] = True
    elif mutation == 'base':
        world.pr['baseRefName'] = 'main'
    elif mutation == 'stale':
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'concurrent')
        git(world.work, 'push', '-q', 'origin', 'dev')
    elif mutation == 'sha':
        overrides['inputs_sha256'] = '0' * 64
    elif mutation == 'commit':
        other = git(world.work, 'rev-parse', 'dev')
        overrides.update(publication='c' * 40, inputs_sha256=publish(world.local / 'placement-inputs', 'c' * 40, other))
    elif mutation == 'pin':
        fingerprints = {'all': {**FINGERPRINT, 'sparkinfer_revision': '9' * 40}, 'v4': FINGERPRINT}
    elif mutation == 'leaks':
        name = 'd' * 40
        overrides.update(publication=name, inputs_sha256=publish(
            world.local / 'placement-inputs', name, world.head, changes={'leaks': ['x'], 'sm170_mismatches': []}))
    elif mutation == 'modified':
        (world.local / 'placement-inputs' / world.head / 'share/PROGRAMS.json').write_text('changed')
    elif mutation == 'remote-differs':
        publish(world.remote / 'placement-inputs', world.head, world.head)
        (world.remote / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{}')
    elif mutation == 'current':
        overrides['publication'] = 'current'
    assert run(world, fingerprints, **overrides) == 2
    assert message in capsys.readouterr().err
    assert world.merged == []
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_dry_run_checks_and_changes_nothing(world, capsys):
    assert run(world, dry_run=True) == 0
    assert 'would copy' in capsys.readouterr().err
    assert world.merged == [] and not (world.remote / 'placement-inputs' / world.head).exists()
    assert link(world.local) == 'a' * 40


def test_failed_remote_copy_leaves_no_partial_publication_and_does_not_merge(world, capsys):
    class Broken(FakeRemote):
        def copy(self, source, destination):
            super().copy(source, destination)
            (Path(destination) / 'share/PROGRAMS.json').write_text('truncated')

    hosts = [world.hosts[0], land.Host('maxq', world.remote, Broken())]
    assert run(world, hosts=hosts) == 2
    assert 'failed verification' in capsys.readouterr().err
    assert world.merged == [] and not list((world.remote / 'placement-inputs').glob(f'*{world.head}*'))


@pytest.mark.parametrize('status', [405, 409, 422])
def test_rejected_merge_retains_http_reason_without_false_concurrency(world, monkeypatch, capsys, status):
    real_run = land.subprocess.run
    def gh_or_git(args, **kwargs):
        if args[:2] == ['gh', 'api']:
            return SimpleNamespace(returncode=1, stdout=f'HTTP/2.0 {status} Rejected\n\n{{"message":"private reply"}}', stderr='private stderr')
        return real_run(args, **kwargs)
    monkeypatch.setattr(land.subprocess, 'run', gh_or_git)
    plan = land.Plan(7, world.head, world.base)
    with pytest.raises(land.Refused, match='merge request failed or was not confirmed'):
        land.merge(plan)
    err = capsys.readouterr().err
    assert f'HTTP {status}' in err and 'another merge landed concurrently' not in err
    assert 'private reply' not in err and 'private stderr' not in err
    assert git(world.origin, 'rev-parse', 'dev') == world.base


def test_concurrent_merge_is_detected_and_current_is_not_flipped(world, capsys):
    def racing_merge(number, sha):
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'raced')
        git(world.work, 'merge', '-q', '--no-ff', '-m', 'merge', sha)
        git(world.work, 'push', '-q', 'origin', 'dev')

    world.merge_pr = racing_merge
    assert run(world) == 2
    assert 'another merge landed concurrently' in capsys.readouterr().err
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_hosts_that_disagree_after_flipping_are_not_success(world, capsys):
    class Lagging(FakeRemote):
        def run(self, argv, stdin):
            if argv[2] == 'flip':
                return subprocess.CompletedProcess(argv, 0, json.dumps({'ok': True}), '')
            return super().run(argv, stdin)

    hosts = [world.hosts[0], land.Host('maxq', world.remote, Lagging())]
    assert run(world, hosts=hosts) == 3
    assert 'hosts disagree' in capsys.readouterr().err
    assert link(world.local) == world.head and link(world.remote) == 'a' * 40


def test_ssh_transport_runs_ops_remotely_and_rsyncs_into_a_temporary(world, tmp_path, monkeypatch, capsys):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    calls = tmp_path / 'calls'
    # ssh -o BatchMode=yes HOST 'COMMAND': run COMMAND here; rsync SRC/ HOST:DST/: strip the host.
    (bin_dir / 'ssh').write_text(f'#!/bin/sh\necho "ssh $3" >> {calls}\nshift 3\nexec sh -c "$1"\n')
    (bin_dir / 'rsync').write_text(f'#!/bin/sh\necho "rsync $*" >> {calls}\n'
                                   'eval last=\\${$#}\nset -- $(echo "$@" | sed "s/ maxq:/ /")\n'
                                   f'exec {subprocess.check_output(["which", "rsync"], text=True).strip()} "$@"\n')
    for tool in ('ssh', 'rsync'):
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    hosts = [world.hosts[0], land.Host('maxq', world.remote, land.SshTransport('maxq'))]
    assert run(world, hosts=hosts) == 0, capsys.readouterr().err
    assert link(world.remote) == world.head
    assert sha256(world.remote / 'placement-inputs/current/INPUTS.json') == world.candidate
    log = calls.read_text()
    assert 'ssh maxq' in log and f'maxq:{world.remote}/placement-inputs/.{world.head}.tmp-' in log


def test_exporters_refuse_to_write_a_current_link_or_its_target(tmp_path):
    publisher = land  # noqa: F841  (keep the module import order stable)
    spec = importlib.util.spec_from_file_location('guard_publisher', ROOT / 'scripts/build/export-placement-inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    store = tmp_path / 'placement-inputs'
    (store / ('a' * 40)).mkdir(parents=True)
    (store / 'current').symlink_to('a' * 40)
    for path in (store / 'current', store / 'current/share', store / ('a' * 40), store / ('a' * 40) / 'x'):
        with pytest.raises(ValueError, match='land-pr'):
            module.refuse_current(path)
    module.refuse_current(store / ('b' * 40), store / f'staging-{"b" * 40}')
    for script, argv in (('export-placement-inputs.py', ['--output', str(store / 'current'), '--staging', str(tmp_path / 's')]),
                         ('compare-sm-exports.py', ['--v4-placement-inputs', str(store / 'current'),
                                                    '--output-dir', str(tmp_path / 's')])):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/build' / script), *argv],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode != 0 and 'land-pr' in result.stderr, (script, result.stderr[-400:])
        assert os.readlink(store / 'current') == 'a' * 40


def make_fake_gh(tmp_path, monkeypatch, body):
    bin_dir = tmp_path / 'fake-gh-bin'
    bin_dir.mkdir(exist_ok=True)
    log_file = tmp_path / 'gh-calls.log'
    script = bin_dir / 'gh'
    script.write_text(f'#!/bin/sh\necho "$*" >> "{log_file}"\n{body}\n')
    script.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    return log_file


def branch_args(world, branch='work/agy/demo', **overrides):
    values = dict(
        pr=None, branch=branch, sha=world.head, match_head_commit=None,
        pr_title=None, pr_body=None, no_pr=False, resume_promotion=False,
        publication=world.head, inputs_sha256=world.candidate,
        v4_publication=None, v4_inputs_sha256=None, dry_run=False,
    )
    return SimpleNamespace(**{**values, **overrides})


def run_branch(world, branch='work/agy/demo', fingerprints=None, hosts=None, create_pr=None, push_dev=None,
               **overrides):
    expected = fingerprints or {'all': FINGERPRINT, 'v4': FINGERPRINT}
    kwargs = {'fingerprints': lambda head: expected}
    if create_pr is not None:
        kwargs['create_pr'] = create_pr
    if push_dev is not None:
        kwargs['push_dev'] = push_dev
    return land.run(branch_args(world, branch=branch, **overrides), hosts or world.hosts, **kwargs)


def seed_local_branch(world, branch='work/agy/demo', commit_sha=None):
    target = commit_sha or world.head
    git(world.clone, 'fetch', '-q', 'origin', f'+refs/pull/7/head:refs/heads/{branch}')
    if target != world.head:
        git(world.clone, 'branch', '-f', branch, target)


def test_branch_mode_happy_path_creates_best_effort_pr_pushes_dev_and_flips_both_hosts(
        world, tmp_path, monkeypatch, capfd):
    seed_local_branch(world, 'work/agy/demo')
    gh_log = make_fake_gh(tmp_path, monkeypatch, '''
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then
    echo "[]"
    exit 0
fi
if [ "$1 $2 $3 $4" = "api --include --method POST" ]; then
    printf 'HTTP/2.0 201 Created\\n\\n%s\\n' '{"number":999,"html_url":"https://github.com/tpurtell/cuteafd/pull/999"}'
    exit 0
fi
exit 1
''')
    rc = run_branch(world, branch='work/agy/demo', pr_title='Demo landing', pr_body='Automated test body')
    out = capfd.readouterr()
    assert rc == 0, out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert git(world.origin, 'rev-parse', 'refs/heads/work/agy/demo') == world.head
    assert f'landed branch work/agy/demo (https://github.com/tpurtell/cuteafd/pull/999): dev {world.head}' in out.out
    assert f'maxq:{world.remote}/placement-inputs/current -> {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head and link(builds, 'v4-placement-inputs') == 'b' * 40
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate
    calls = gh_log.read_text()
    assert 'pr list --repo tpurtell/cuteafd --head work/agy/demo --base dev --state open' in calls
    assert 'api --include --method POST repos/tpurtell/cuteafd/pulls -f base=dev -f head=work/agy/demo -f title=Demo landing -f body=Automated test body' in calls


def test_branch_mode_remote_only_branch_reuses_open_pr_and_cleans_temp_ref(world, tmp_path, monkeypatch, capfd):
    git(world.work, 'push', '-q', 'origin', f'{world.head}:refs/heads/work/codex/remote-only')
    gh_log = make_fake_gh(tmp_path, monkeypatch, '''
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then
    echo '[{"number": 42, "url": "https://github.com/tpurtell/cuteafd/pull/42"}]'
    exit 0
fi
echo "unexpected gh call: $*" >&2
exit 1
''')
    rc = run_branch(world, branch='work/codex/remote-only', sha=None)
    out = capfd.readouterr()
    assert rc == 0, out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert 'https://github.com/tpurtell/cuteafd/pull/42' in out.out
    assert '--method POST' not in gh_log.read_text()
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
    temp_refs = git(world.clone, 'for-each-ref', 'refs/land-pr-branch/')
    assert temp_refs == ''


@pytest.mark.parametrize('failure_mode', [
    'gh-fails', 'gh-bad-json', 'gh-missing',
    'gh-json-object', 'gh-json-null', 'gh-json-scalar-list', 'gh-json-empty-dict',
])
def test_branch_mode_gh_offline_still_pushes_dev_and_flips_both_hosts(
        world, tmp_path, monkeypatch, capsys, failure_mode):
    seed_local_branch(world, 'work/agy/offline')
    if failure_mode == 'gh-fails':
        make_fake_gh(tmp_path, monkeypatch, 'echo "could not resolve host: api.github.com" >&2; exit 1')
    elif failure_mode == 'gh-bad-json':
        make_fake_gh(tmp_path, monkeypatch, 'echo "not-json"; exit 0')
    elif failure_mode == 'gh-json-object':
        make_fake_gh(tmp_path, monkeypatch, 'echo "{}"; exit 0')
    elif failure_mode == 'gh-json-null':
        make_fake_gh(tmp_path, monkeypatch, 'echo "null"; exit 0')
    elif failure_mode == 'gh-json-scalar-list':
        make_fake_gh(tmp_path, monkeypatch, 'echo "[123]"; exit 0')
    elif failure_mode == 'gh-json-empty-dict':
        make_fake_gh(tmp_path, monkeypatch, 'echo "[{}]"; exit 0')
    elif failure_mode == 'gh-missing':
        real_which = land.shutil.which
        monkeypatch.setattr(land.shutil, 'which', lambda cmd: None if cmd == 'gh' else real_which(cmd))

    rc = run_branch(world, branch='work/agy/offline')
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert 'warning: best-effort GitHub PR skipped' in out.err
    assert 'continuing with direct local push' in out.err
    assert f'landed branch work/agy/offline: dev {world.head}' in out.out
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_no_pr_skips_gh_entirely_and_lands(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/nopr')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/nopr', no_pr=True)
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert not gh_log.exists()
    assert 'skipping best-effort GitHub PR (--no-pr)' in out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    for builds in (world.local, world.remote):
        assert link(builds) == world.head


@pytest.mark.parametrize('mutation,message', [
    ('sha-mismatch', 'head is'),
    ('stale', 'does not contain origin/dev'),
    ('no-commits', 'has no commits ahead of origin/dev'),
    ('missing-pub', 'not a real publication directory'),
    ('corrupt-inputs', 'missing or invalid'),
    ('modified-file', 'listed file differs'),
    ('remote-differs', 'differs'),
    ('origin-prefix', 'without the origin/ prefix'),
    ('dev-branch', 'non-dev branch name'),
])
def test_branch_mode_refuses_invalid_states_before_pr_push_or_flip(
        world, tmp_path, monkeypatch, capsys, mutation, message):
    seed_local_branch(world, 'work/agy/bad')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    overrides = {}
    branch = 'work/agy/bad'
    if mutation == 'sha-mismatch':
        overrides['sha'] = '0' * 40
    elif mutation == 'stale':
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'concurrent-dev')
        git(world.work, 'push', '-q', 'origin', 'dev')
    elif mutation == 'no-commits':
        seed_local_branch(world, 'work/agy/bad', commit_sha=world.base)
        overrides['sha'] = world.base
    elif mutation == 'missing-pub':
        overrides['publication'] = 'does-not-exist'
    elif mutation == 'corrupt-inputs':
        (world.local / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{broken')
    elif mutation == 'modified-file':
        (world.local / 'placement-inputs' / world.head / 'share/PROGRAMS.json').write_text('tampered')
    elif mutation == 'remote-differs':
        publish(world.remote / 'placement-inputs', world.head, world.head)
        (world.remote / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{}')
    elif mutation == 'origin-prefix':
        branch = 'origin/work/agy/bad'
    elif mutation == 'dev-branch':
        branch = 'dev'

    dev_before = git(world.origin, 'rev-parse', 'dev')
    rc = run_branch(world, branch=branch, **overrides)
    err = capsys.readouterr().err
    assert rc == 2
    assert message in err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == dev_before
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_concurrent_push_race_refuses_before_flipping_current(world, capsys):
    seed_local_branch(world, 'work/agy/race')
    raced_sha = []

    def racing_pr(plan_, title=None, body=None):
        git(world.work, 'checkout', '-q', 'dev')
        raced_sha.append(commit(world.work, 'raced-on-dev'))
        git(world.work, 'push', '-q', 'origin', 'dev')
        return None

    rc = run_branch(world, branch='work/agy/race', create_pr=racing_pr)
    err = capsys.readouterr().err
    assert rc == 2
    assert 'concurrently' in err and 'current was NOT flipped' in err
    assert git(world.origin, 'rev-parse', 'dev') == raced_sha[0]
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_post_push_readback_failure_exits_1_and_resume_promotion_finishes(
        world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/post-push')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    real_git = land.git
    fetch_calls = {'count': 0}

    def fail_second_fetch(*git_args):
        if git_args and git_args[0] == 'fetch':
            fetch_calls['count'] += 1
            if fetch_calls['count'] == 2:
                raise land.Refused('simulated transient post-push fetch drop')
        return real_git(*git_args)

    monkeypatch.setattr(land, 'git', fail_second_fetch)
    rc = run_branch(world, branch='work/agy/post-push', no_pr=True)
    err = capsys.readouterr().err
    assert rc == 1
    assert 'POST-PUSH ERROR' in err
    assert 'REFUSED before merging' not in err
    assert '--resume-promotion' in err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local) == link(world.remote) == 'a' * 40

    # Restore git and safely resume staging + atomic promotion without pushing or calling gh.
    monkeypatch.setattr(land, 'git', real_git)
    rc_resume = run_branch(world, branch='work/agy/post-push', resume_promotion=True)
    out = capsys.readouterr()
    assert rc_resume == 0, out.err
    assert not gh_log.exists()
    assert f'resumed promotion for branch work/agy/post-push: dev {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_transport_drop_nonzero_push_exits_1_with_full_resume_hint_and_recovers(
        world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/transport-drop')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    real_run = land.subprocess.run

    def drop_after_push(cmd, *pos, **kw):
        res = real_run(cmd, *pos, **kw)
        if isinstance(cmd, list) and 'push' in cmd and any(':refs/heads/dev' in str(a) for a in cmd):
            return subprocess.CompletedProcess(cmd, 128, '', 'fatal: the remote end hung up unexpectedly\n')
        return res

    monkeypatch.setattr(land.subprocess, 'run', drop_after_push)
    rc = run_branch(world, branch='work/agy/transport-drop', no_pr=True,
                    host=['maxq', 'spare'], remote_builds='/custom/builds')
    err = capsys.readouterr().err
    assert rc == 1
    assert 'POST-PUSH ERROR' in err
    assert 'REFUSED before merging' not in err
    assert 'uncertain remote state' in err
    assert f'--publication {world.head} --inputs-sha256 {world.candidate}' in err
    assert '--host maxq --host spare' in err
    assert '--remote-builds /custom/builds' in err
    assert '--resume-promotion' in err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local) == link(world.remote) == 'a' * 40

    monkeypatch.setattr(land.subprocess, 'run', real_run)
    rc_resume = run_branch(world, branch='work/agy/transport-drop', resume_promotion=True)
    out = capsys.readouterr()
    assert rc_resume == 0, out.err
    assert not gh_log.exists()
    assert f'resumed promotion for branch work/agy/transport-drop: dev {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_resume_promotion_refuses_when_dev_is_not_yet_at_head(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/not-pushed')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/not-pushed', resume_promotion=True)
    err = capsys.readouterr().err
    assert rc == 2
    assert '--resume-promotion requires origin/dev' in err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_dry_run_mutates_nothing(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/dry')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/dry', dry_run=True)
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert f'dry run: branch work/agy/dry at {world.head} is ready to land onto dev' in out.out
    assert 'remote refs and placement links unchanged' in out.out
    assert 'would copy' in out.err
    assert 'best-effort GitHub PR' in out.err
    assert 'would flip' in out.err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert git(world.origin, 'ls-remote', '--heads', '.', 'refs/heads/work/agy/dry') == ''
    assert not (world.remote / 'placement-inputs' / world.head).exists()
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_parse_args_validates_pr_and_branch_modes():
    sha = 'a' * 40
    digest = 'b' * 64
    parsed = land.parse_args(['7', '--match-head-commit', sha])
    assert parsed.pr == 7 and parsed.branch is None and parsed.match_head_commit == sha

    parsed = land.parse_args(['--branch', 'work/agy/demo', '--sha', sha, '--no-pr', '--resume-promotion',
                              '--publication', sha, '--inputs-sha256', digest])
    assert (parsed.pr is None and parsed.branch == 'work/agy/demo' and parsed.sha == sha
            and parsed.no_pr and parsed.resume_promotion)

    parsed = land.parse_args(['--branch', 'work/agy/demo'])
    assert parsed.pr is None and parsed.branch == 'work/agy/demo' and parsed.sha is None and not parsed.resume_promotion

    for bad_argv in (
        [],
        ['7'],
        ['7', '--branch', 'work/agy/demo', '--match-head-commit', sha],
        ['7', '--match-head-commit', sha, '--no-pr'],
        ['7', '--match-head-commit', sha, '--resume-promotion'],
        ['7', '--match-head-commit', sha, '--sha', sha],
        ['--branch', 'work/agy/demo', '--sha', ''],
        ['--branch', 'work/agy/demo', '--sha', 'not-a-sha'],
        ['--branch', 'work/agy/demo', '--sha', sha, '--match-head-commit', 'c' * 40],
    ):
        with pytest.raises(SystemExit):
            land.parse_args(bad_argv)


def test_pr_operation_known_merge_is_unique_and_head_exact(monkeypatch):
    head = 'a' * 40
    plan = land.Plan(None, head, 'b' * 40, branch='work/agy/demo')
    row = dict(id=18, branch=plan.branch, head_sha=head, base_branch='dev',
               status='testing', item_id=6, gh_pr_number=None)
    rows = [row, dict(row, id=19, head_sha='c' * 40), dict(row, id=20, status='merged')]
    monkeypatch.setattr(land, 'swarm_root', lambda: Path('/mock/coordinator'))
    def fake(args, **kwargs):
        assert args[:2] == ['peerswarm', 'merge'] and args[-2:] == ['list', '--json']
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows))
    monkeypatch.setattr(land.subprocess, 'run', fake)
    assert land.known_merge_id(plan) == 18
    assert land.known_merge_id(plan, 19) is None
    rows.append(dict(row, id=21))
    assert land.known_merge_id(plan) is None
    assert land.known_merge_id(plan, 18) == 18
    rows[:] = [dict(row, head_sha='a' * 8)]
    assert land.known_merge_id(plan) is None


def test_receipt_root_is_main_checkout_not_linked_worktree(world, tmp_path, monkeypatch):
    # Real scratch Git worktree; fake local DB is just an existence sentinel.
    main = world.clone
    linked = tmp_path / 'linked'
    git(main, 'worktree', 'add', '--detach', str(linked), world.base)
    (main / 'peerswarm.toml').write_text('[project]\nstate_dir="peerswarm.state"\n')
    db = main / 'peerswarm.state/work/peerswarm.db'
    db.parent.mkdir(parents=True)
    db.write_bytes(b'fake-scratch-only')
    monkeypatch.setattr(land, 'REPO', linked)
    monkeypatch.setattr(land.shutil, 'which', lambda cmd: '/fake/peerswarm' if cmd == 'peerswarm' else None)
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(tmp_path / 'wrong-state'))
    monkeypatch.setenv('PEERSWARM_ROOT', str(tmp_path / 'wrong-root'))
    monkeypatch.setenv('PEERSWARM_PEER', 'fake')
    assert land.swarm_root() == main.resolve()
    actual_run = land.subprocess.run
    seen = []
    def fake(args, **kwargs):
        if args[0] != 'peerswarm':
            return actual_run(args, **kwargs)
        seen.append(args)
        assert args[args.index('--root') + 1] == str(main.resolve())
        assert not any(k.startswith('PEERSWARM_') for k in kwargs['env'])
        if args[1] == 'merge':
            return SimpleNamespace(returncode=0, stdout=json.dumps([dict(id=18, head_sha=world.head,
                branch='work/agy/demo', base_branch='dev', status='testing')]))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(land.subprocess, 'run', fake)
    plan = land.Plan(None, world.head, world.base, branch='work/agy/demo')
    assert land.known_merge_id(plan) == 18
    land.record_pr_operation(999, 18)
    assert len(seen) == 2
    assert not (linked / 'peerswarm.state').exists()
    assert not (tmp_path / 'wrong-state').exists()
    db.unlink()
    assert land.swarm_root() is None
    assert land.known_merge_id(plan) is None
    land.record_pr_operation(999, 18)
    assert len(seen) == 2 and not db.exists()


@pytest.mark.parametrize('fail_promotion', [False, True])
@pytest.mark.parametrize('bookkeeping_error', [TimeoutError, RuntimeError])
def test_merge_receipt_after_promotion_even_on_failure(world, monkeypatch, fail_promotion, bookkeeping_error):
    seed_local_branch(world, 'work/agy/demo')
    order = []
    real_promote = land.promote
    expected = dict(title='Known', body='Known', head_sha=world.head, head_ref='work/agy/demo',
                    base_ref='dev', draft=False)
    before = {'number': 999, 'state': 'open'}
    monkeypatch.setattr(land, 'known_merge_id', lambda plan, explicit: 18)
    monkeypatch.setattr(land, 'expected_pr_before_merge', lambda n, p: (expected, before, {'history': 'before'}))
    monkeypatch.setattr(land, 'before_cas_push', lambda *_: {'server_at': 'pre-push'})
    def record(*args, **options):
        if len(args) > 2 and args[2] == 'merge':
            order.append('receipt')
            assert order == ['promote', 'receipt']
            assert args[-2] == (before, {'history': 'before'})
            assert args[-1]['kind'] == 'cas_push' and options['observation'][1] > land.time.monotonic()
            raise bookkeeping_error('test failure')
    def promote(hosts, targets):
        order.append('promote')
        if fail_promotion:
            raise land.Refused('test failed promotion')
        return real_promote(hosts, targets)
    monkeypatch.setattr(land, 'record_pr_operation', record)
    monkeypatch.setattr(land, 'promote', promote)
    assert run_branch(world, create_pr=lambda *a, **kw: 'https://github.com/tpurtell/cuteafd/pull/999') == (3 if fail_promotion else 0)
    assert order == ['promote', 'receipt']
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    if not fail_promotion:
        assert link(world.local) == world.head and link(world.remote) == world.head


def test_pr_number_bad_type_refuses_without_throwing():
    assert land.pr_number({}) is None
    assert land.pr_number(123) is None
    assert land.pr_number('https://github.com/other/project/pull/19') is None
    assert land.pr_number('https://github.com/tpurtell/cuteafd/pull/19/files') is None


PROOF = ROOT / 'scripts/tests/fixtures/github/pr-operation-proof.json'


def receipt_inputs(kind):
    return json.loads(PROOF.read_text())[kind]


def fake_readback(monkeypatch, receipt, snapshots):
    """Exercise the actual collector with immutable REST/GraphQL HTTP responses."""
    pr_number = receipt['issue']['number']
    repo = receipt['pull']['base']['repo']['full_name']
    monkeypatch.setattr(land, 'REPOSITORY', repo)
    monkeypatch.setattr(land, 'swarm_root', lambda: Path('/mock/coordinator'))
    calls = []
    pending = list(snapshots)
    snapshot = None
    def http(args, status, timeout):
        nonlocal snapshot
        assert status == 200 and 0 < timeout <= 15
        calls.append(args)
        if args == [f'repos/{repo}/pulls/{pr_number}']:
            snapshot = pending.pop(0)
            headers = land.pr_proof.Parser().parsestr('Date: ' + format_datetime(land.pr_proof.timestamp(snapshot[2]['captured_at'])))
            return headers, copy.deepcopy(snapshot[0])
        if args == [f'repos/{repo}/issues/{pr_number}']:
            return {}, copy.deepcopy(snapshot[1])
        assert args[0] == 'graphql'
        query = next(x[6:] for x in args if x.startswith('query='))
        key = 'timeline_pages' if 'timelineItems(first:100' in query else 'edit_pages'
        assert 'itemTypes' not in query and 'hasNextPage endCursor' in query
        cursor = next((x[7:] for x in args if x.startswith('cursor=')), None)
        page = next((p for p in snapshot[2][key] if p['after'] == cursor), None)
        if page is None:
            raise ValueError('missing mocked GraphQL page')
        headers = land.pr_proof.Parser().parsestr('Date: ' + format_datetime(land.pr_proof.timestamp(page['server_at'])))
        return headers, {'data': {'repository': {'pullRequest': copy.deepcopy(page['pr'])}}}
    monkeypatch.setattr(land.pr_proof, 'gh_response', http)
    monkeypatch.setattr(land.pr_proof, 'clock', lambda: snapshot[2]['captured_at'])
    return calls


def assemble(monkeypatch, receipt, prior=None):
    proof = receipt['proof']
    snapshots = [(receipt['pull'], receipt['issue'], proof['after']),
                 (proof['confirmed_pull'], proof['confirmed_issue'], proof['confirmed_after'])]
    fake_readback(monkeypatch, receipt, snapshots)
    return land.operation_receipt(receipt['issue']['number'], receipt['operation'], receipt['expected'],
                                  receipt['started_at'], receipt['finished_at'], receipt['merge_sha'],
                                  prior or ((receipt['before_issue'], proof['before']) if proof['before'] else None),
                                  proof['operation'])


@pytest.mark.parametrize('kind', ['create', 'merge'])
def test_shared_receipt_round_trip_and_private_cli(kind, monkeypatch, tmp_path):
    receipt = receipt_inputs(kind)
    assembled = assemble(monkeypatch, receipt)
    # The same fixture drives the backend's real CLI, SQLite and poll tests.
    # HTTP Date is normalized to ISO UTC by the Python collector.
    for stage in ('after', 'confirmed_after'):
        for pages in ('edit_pages', 'timeline_pages'):
            for page in receipt['proof'][stage][pages]:
                page['server_at'] = land.pr_proof.timestamp(page['server_at']).isoformat()
    assert assembled == receipt
    monkeypatch.setattr(land, 'BUILDS', tmp_path)
    monkeypatch.setattr(land, 'operation_receipt', lambda *args: assembled)
    captured = []
    def cli(args, **kwargs):
        path = Path(args[args.index('--receipt-file')+1])
        assert path.stat().st_mode & 0o777 == 0o600
        assert args[:2] == ['peerswarm', 'gh'] and args[args.index('--merge')+1] == '18'
        captured.append(json.loads(path.read_text()))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(land.subprocess, 'run', cli)
    land.record_pr_operation(19, 18, kind, receipt['expected'], receipt['started_at'], receipt['finished_at'],
                             receipt['merge_sha'], None, receipt['proof']['operation'])
    assert captured == [assembled] and list(tmp_path.iterdir()) == []


def test_before_snapshot_null_body_and_route(monkeypatch):
    opened, merged = receipt_inputs('create'), receipt_inputs('merge')
    opened['pull']['body'] = opened['issue']['body'] = None
    before = merged['proof']['before']
    snapshots = [(opened['pull'], opened['issue'], before)] * 2
    fake_readback(monkeypatch, opened, snapshots)
    expected = opened['expected']
    plan = land.Plan(None, expected['head_sha'], 'c'*40, branch=expected['head_ref'])
    actual, issue, history = land.expected_pr_before_merge(19, plan)
    assert actual['body'] == '' and issue['body'] is None
    assert land.pr_proof.nodes(history, 'timeline') == land.pr_proof.nodes(before, 'timeline')
    opened['pull']['head']['repo']['full_name'] = 'other/project'
    assert land.expected_pr_before_merge(19, plan) is None


@pytest.mark.parametrize('event', ['LabeledEvent', 'UnlabeledEvent', 'AssignedEvent', 'UnassignedEvent', 'MilestonedEvent',
                                   'LockedEvent', 'RenamedTitleEvent', 'ReopenedEvent', 'ClosedEvent', 'PullRequestReview',
                                   'IssueComment', 'HeadRefForcePushedEvent', 'CrossReferencedEvent', 'HeadRefDeletedEvent',
                                   'SomeFutureEvent'])
@pytest.mark.parametrize('kind', ['create', 'merge'])
def test_every_unexpected_event_stays_unread(monkeypatch, kind, event):
    receipt = receipt_inputs(kind)
    for stage in ('after', 'confirmed_after'):
        conn = receipt['proof'][stage]['timeline_pages'][0]['pr']['timelineItems']
        conn['nodes'].insert(0, dict(id='manual-event', __typename=event))
        conn['totalCount'] += 1
    with pytest.raises(ValueError):
        assemble(monkeypatch, receipt)


@pytest.mark.parametrize('field,value', [('labels', [{'name':'manual'}]), ('assignees', [{'id':1}]),
                                         ('milestone', {'id':42}), ('locked', True)])
@pytest.mark.parametrize('kind', ['create', 'merge'])
def test_manual_metadata_even_without_timeline_event(monkeypatch, kind, field, value):
    receipt = receipt_inputs(kind)
    proof = receipt['proof']
    rows = [receipt['pull'], receipt['issue'], proof['confirmed_pull'], proof['confirmed_issue']]
    if kind == 'create':
        rows.append(proof['operation']['response'])
    for row in rows:
        row[field] = value
    reason = 'manual PR creation activity' if kind == 'create' else 'inconsistent REST field'
    with pytest.raises(ValueError, match=reason):
        assemble(monkeypatch, receipt)


@pytest.mark.parametrize('kind', ['create', 'merge'])
def test_edit_then_undo_keeps_original_body_unread(monkeypatch, kind):
    receipt = receipt_inputs(kind)
    # Even when final body and lastEditedAt match, immutable edit IDs expose an undo.
    now = receipt['finished_at']
    for stage in ('after', 'confirmed_after'):
        conn = receipt['proof'][stage]['edit_pages'][0]['pr']['userContentEdits']
        conn['nodes'] = [dict(id=str(i), editedAt=now, createdAt=now, updatedAt=now, deletedAt=None, diff=change)
                         for i, change in enumerate(('edit', 'undo'))]
        conn['totalCount'] = len(conn['nodes'])
        conn['pageInfo'] = dict(hasNextPage=False, endCursor='last-edit')
    reason = 'manual PR creation activity' if kind == 'create' else 'PR content edited'
    with pytest.raises(ValueError, match=reason):
        assemble(monkeypatch, receipt)


@pytest.mark.parametrize('failure', ['incomplete', 'missing-id', 'same-second', 'unknown-time', 'changed-confirmation',
                                     'changed-prefix', 'inexact-merge', 'already-merged', 'bad-causal-time'])
def test_uncertain_lifecycle_stays_unread(monkeypatch, failure):
    r = receipt_inputs('merge')
    proof = r['proof']
    page = proof['after']['timeline_pages'][0]
    conn = page['pr']['timelineItems']
    if failure == 'incomplete':
        conn['totalCount'] += 1
    elif failure == 'missing-id':
        del conn['nodes'][0]['id']
    elif failure == 'same-second':
        page['server_at'] = r['issue']['updated_at']
    elif failure == 'unknown-time':
        page['pr']['updatedAt'] = r['before_issue']['updated_at']
    elif failure == 'changed-confirmation':
        proof['confirmed_issue']['labels'].append({'id':99})
    elif failure == 'changed-prefix':
        proof['before']['timeline_pages'][0]['pr']['timelineItems']['nodes'][0]['id'] = 'another commit node'
    elif failure == 'inexact-merge':
        proof['operation']['response']['sha'] = 'c'*40
    elif failure == 'already-merged':
        proof['operation']['response']['message'] = 'Pull request was already merged.'
    else:
        r['started_at'] = r['finished_at'] = r['before_issue']['created_at']
    with pytest.raises((KeyError, ValueError)):
        assemble(monkeypatch, r)


def test_collector_verifies_cursor_chain_and_duplicate_nodes(monkeypatch):
    r = receipt_inputs('merge')
    for stage in ('after', 'confirmed_after'):
        pages = r['proof'][stage]['timeline_pages']
        first = pages[0]['pr']['timelineItems']
        second = copy.deepcopy(pages[0])
        last = second['pr']['timelineItems']
        first['nodes'], last['nodes'] = first['nodes'][:1], last['nodes'][1:]
        first['pageInfo'] = {'hasNextPage':True, 'endCursor':'next'}
        second['after'] = 'next'
        pages.append(second)
    assert len(assemble(monkeypatch, r)['proof']['after']['timeline_pages']) == 2
    pages = r['proof']['after']['timeline_pages']
    pages[1]['pr']['timelineItems']['nodes'][0]['id'] = pages[0]['pr']['timelineItems']['nodes'][0]['id']
    with pytest.raises(ValueError, match='duplicate'):
        assemble(monkeypatch, r)
    pages.pop()
    with pytest.raises(ValueError, match='missing mocked GraphQL page'):
        assemble(monkeypatch, r)


def test_timeout_records_only_link(monkeypatch):
    monkeypatch.setattr(land, 'swarm_root', lambda:Path('/mock'))
    monkeypatch.setattr(land, 'github_pr_snapshot', lambda *a: (_ for _ in ()).throw(subprocess.TimeoutExpired('gh', 1)))
    calls = []
    monkeypatch.setattr(land.subprocess, 'run', lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0))
    land.record_pr_operation(19, 18, 'merge', {}, 'start', 'end', 'b'*40, None, {'kind':'api_merge'})
    assert len(calls) == 1 and '--merge' in calls[0] and '--receipt-file' not in calls[0]


def test_cas_submission_has_separate_bounded_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(land, 'swarm_root', lambda: Path('/mock'))
    monkeypatch.setattr(land, 'BUILDS', tmp_path)
    elapsed = [0]
    monkeypatch.setattr(land, 'time', SimpleNamespace(monotonic=lambda: elapsed[0]))
    receipt = receipt_inputs('merge')
    def late_proof(*args):
        elapsed[0] = 20
        return receipt
    monkeypatch.setattr(land, 'operation_receipt', late_proof)
    calls = []
    def cli(args, **kwargs):
        calls.append(kwargs['timeout'])
        assert '--receipt-file' in args
        assert json.loads(Path(args[args.index('--receipt-file')+1]).read_text()) == receipt
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(land.subprocess, 'run', cli)
    land.record_pr_operation(19, 18, 'merge', receipt['expected'], receipt['started_at'], receipt['finished_at'],
                             receipt['merge_sha'], None, receipt['proof']['operation'],
                             (receipt['finished_at'], 20))
    assert calls == [15]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('status,expected', [
    ('422 Unprocessable Entity', 'creation refused'),
    ('500 Server Error', 'create result unclear'),
])
def test_create_rejection_or_uncertainty_logged_without_retry(world, tmp_path, monkeypatch, capfd, status, expected):
    seed_local_branch(world)
    gh_log = make_fake_gh(tmp_path, monkeypatch, f"""
if [ "$1 $2" = "pr list" ]; then echo '[]'; exit 0; fi
if [ "$1 $2 $3 $4" = "api --include --method POST" ]; then
  printf 'HTTP/2.0 {status}\n\n%s\n' '{{"message":"private reply"}}'
  exit 1
fi
exit 1
""")
    assert run_branch(world, pr_title='test', pr_body='private body') == 0
    err = capfd.readouterr().err
    assert expected in err and 'private reply' not in err and 'private body' not in err
    assert gh_log.read_text().count('api --include --method POST') == 1
    assert git(world.origin, 'rev-parse', 'dev') == world.head


def test_cas_uses_real_changed_ref_response_and_rejects_noop(world):
    seed_local_branch(world, 'work/agy/demo')
    plan = land.Plan(None, world.head, world.base, branch='work/agy/demo')
    assert land.push_branch_to_dev(plan) == world.head
    response = plan.mutation['response']
    assert str(world.origin) not in response['porcelain']
    expected = dict(base_ref='dev', head_sha=world.head)
    land.pr_proof.validate_mutation('cas_push', response, expected, {}, world.head)
    assert land.push_branch_to_dev(plan) == world.head  # already pushed by someone else
    with pytest.raises(ValueError):
        land.pr_proof.validate_mutation('cas_push', plan.mutation['response'], expected, {}, world.head)


def test_parent_verification_after_uncertain_api_merge_cannot_create_receipt(world):
    # Simulate a human who merges between the preview and the synchronous PUT.
    world.merge_pr(7, world.head)
    plan = land.Plan(7, world.head, world.base)
    assert land.merge(plan, lambda *_: None) == git(world.origin, 'rev-parse', 'dev')
    assert plan.mutation is None


def test_gh_http_parser_refuses_successful_exit_with_ambiguous_status(monkeypatch):
    monkeypatch.setattr(land.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0, stdout='HTTP/2.0 200 OK\n\n{}'))
    with pytest.raises(ValueError, match='response status'):
        land.pr_proof.mutation('POST', 'repos/demo/project/pulls', {}, 201, 1)


@pytest.mark.parametrize('route', ['cas', 'api'])
@pytest.mark.parametrize('manual', [False, True])
def test_real_landing_captures_only_proven_lifecycle_receipts(world, tmp_path, monkeypatch, route, manual):
    branch = 'work/agy/demo'
    seed_local_branch(world, branch)
    # Keep the real git origin, two simulated promotion hosts, landing code,
    # JSON proof collector and private receipt writer. Only HTTP and the final
    # peerswarm CLI are mocked; every state change is in this pytest directory.
    raw = PROOF.read_text().replace('a'*40, world.head).replace('work/codex/fixture', branch)
    cases = json.loads(raw)
    created, merged = cases['create'], cases['merge']
    create_proof, merge_proof = created['proof'], merged['proof']
    if manual:
        for key in ('after', 'confirmed_after'):
            conn = merge_proof[key]['timeline_pages'][0]['pr']['timelineItems']
            conn['nodes'].insert(1, dict(id='manual-labeled', __typename='LabeledEvent'))
            conn['totalCount'] += 1
    before = (created['pull'], created['issue'], merge_proof['before'])
    def after(receipt):
        proof = receipt['proof']
        return [(receipt['pull'], receipt['issue'], proof['after']),
                (proof['confirmed_pull'], proof['confirmed_issue'], proof['confirmed_after'])]
    samples = (after(created) + [before, before] if route == 'cas' else [before]) + after(merged)
    fake_readback(monkeypatch, created, samples)
    read = land.pr_proof.gh_response
    make_fake_gh(tmp_path, monkeypatch, 'if [ "$1 $2" = "pr list" ]; then echo "[]"; else exit 1; fi')
    monkeypatch.setattr(land, 'BUILDS', tmp_path)
    monkeypatch.setattr(land, 'known_merge_id', lambda *_:18)
    times = []
    for r in ([created] if route == 'cas' else []):
        times.extend([r['started_at'], r['finished_at'], r['proof']['after']['captured_at'],
                      r['proof']['after']['captured_at'], r['proof']['confirmed_after']['captured_at']])
    times.extend([merge_proof['before']['captured_at'], merged['started_at'], merged['finished_at'],
                  merge_proof['after']['captured_at'], merge_proof['after']['captured_at'],
                  merge_proof['confirmed_after']['captured_at']])
    if route == 'cas':
        times.insert(-3, merged['finished_at'])  # post-promotion observation begins
    monkeypatch.setattr(land.pr_proof, 'clock', lambda:times.pop(0))
    def http(args, status, timeout):
        if args[:2] == ['--method', 'POST']:
            assert status == 201 and 'head='+branch in args
            return {}, create_proof['operation']['response']
        if args[:2] == ['--method', 'PUT']:
            assert status == 200 and 'sha='+world.head in args and 'merge_method=merge' in args
            world.merge_pr(19, world.head)
            new = git(world.origin, 'rev-parse', 'dev')
            bind_merge(new)
            return {}, merge_proof['operation']['response']
        return read(args, status, timeout)
    def bind_merge(sha):
        merged['merge_sha'] = merge_proof['operation']['response']['sha'] = sha
        for pull in (merged['pull'], merge_proof['confirmed_pull']):
            pull['merge_commit_sha'] = sha
        for key in ('after', 'confirmed_after'):
            items = merge_proof[key]['timeline_pages'][0]['pr']['timelineItems']['nodes']
            next(n for n in items if n['__typename'] == 'MergedEvent')['commit']['oid'] = sha
    monkeypatch.setattr(land.pr_proof, 'gh_response', http)
    records = []
    actual_run = land.subprocess.run
    def call(args, **kwargs):
        if args[:2] != ['peerswarm', 'gh']:
            return actual_run(args, **kwargs)
        assert not any(k.startswith('PEERSWARM_') for k in kwargs['env'])
        if '--receipt-file' in args:
            records.append(json.loads(Path(args[args.index('--receipt-file')+1]).read_text()))
        else:
            records.append('link-only')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(land.subprocess, 'run', call)
    if route == 'cas':
        bind_merge(world.head)
        result = run_branch(world, branch, pr_title=created['expected']['title'], pr_body=created['expected']['body'])
    else:
        git(world.origin, "update-ref", "refs/pull/19/head", world.head)
        options = args(world)
        options.pr = 19
        result = land.run(options, world.hosts, fingerprints=lambda *_: {'all':FINGERPRINT, 'v4':FINGERPRINT},
                          view=lambda _:world.pr, merge_pr=land.pr_merge)
    assert result == 0 and link(world.local) == link(world.remote) == world.head
    assert 'link-only' in records
    receipts = [row for row in records if row != 'link-only']
    expected = (['api_create'] if route == 'cas' else []) + ([] if manual else ['cas_push' if route == 'cas' else 'api_merge'])
    assert [row['proof']['operation']['kind'] for row in receipts] == expected
    assert not list(tmp_path.glob('pr-operation-*.json'))


@pytest.mark.parametrize('kind', ['create', 'merge'])
def test_normalize_empty_body_across_rest_endpoints(monkeypatch, kind):
    receipt = receipt_inputs(kind)
    receipt['expected']['body'] = ''
    proof = receipt['proof']
    for row in [receipt['pull'], proof['confirmed_issue']]:
        row['body'] = None
    for row in [receipt['issue'], proof['confirmed_pull']]:
        row['body'] = ''
    if kind == 'create':
        proof['operation']['response']['body'] = None
    else:
        receipt['before_issue']['body'] = None
    assert assemble(monkeypatch, receipt)['expected']['body'] == ''


def test_interrupted_promotion_skips_receipt(world, monkeypatch):
    seed_local_branch(world, 'work/agy/demo')
    monkeypatch.setattr(land, 'known_merge_id', lambda *_: 18)
    monkeypatch.setattr(land, 'expected_pr_before_merge', lambda *_: ({}, {}, {}))
    monkeypatch.setattr(land, 'before_cas_push', lambda *_: {'server_at': 'pre-push'})
    operations = []
    monkeypatch.setattr(land, 'record_pr_operation', lambda *args, **kwargs: operations.append(args))

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(land, 'promote', interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_branch(world, create_pr=lambda *a, **kw: 'https://github.com/tpurtell/cuteafd/pull/19')
    assert operations == [(19, 18)]
    assert git(world.origin, 'rev-parse', 'dev') == world.head

CAS_CASES = json.loads((PROOF.parent / 'pr-cas-proof-cases.json').read_text())


def cas_samples(case):
    """Construct operation readbacks from the same timing table the Rust CLI tests use."""
    epoch = land.pr_proof.timestamp(CAS_CASES['epoch'])
    timing = {key: (epoch + timedelta(seconds=offset)).isoformat()
              for key, offset in zip(CAS_CASES['columns'], CAS_CASES['timings'][case['timing']], strict=True)}
    receipt = receipt_inputs('merge')
    created = receipt_inputs('create')
    proof = receipt['proof']
    head = receipt['expected']['head_sha']
    old = 'c' * 40
    receipt.update(started_at=timing['push_started'], finished_at=timing['push_finished'], merge_sha=head)
    proof['observation_started_at'] = timing['push_finished']
    proof['operation'] = dict(kind='cas_push', response=dict(
        before_push=dict(server_at=timing['push_started'], pull=created['pull']),
        old_base_sha=old, new_base_sha=head, ref='refs/heads/dev',
        porcelain=f' \t{head}:refs/heads/dev\t{old[:7]}..{head[:7]}'))
    condition = case['condition']
    for row in (receipt['pull'], proof['confirmed_pull'], receipt['issue'], proof['confirmed_issue']):
        row.update(updated_at=timing['updated_at'], closed_at=timing['closed_at'])
        row['pull_request']['merged_at'] = timing['merged_at']
        if 'head' in row:
            row.update(merge_commit_sha='f' * 40 if condition == 'wrong_merge_sha' else head,
                       merged_at=timing['merged_at'])
    for key, upper in [('after', 'first_complete_server_at'), ('confirmed_after', 'confirmation_server_at')]:
        snapshot = proof[key]
        snapshot['captured_at'] = timing[upper]
        for page in snapshot['timeline_pages'] + snapshot['edit_pages']:
            page['server_at'] = timing[upper]
            page['pr']['updatedAt'] = timing['updated_at']
        items = snapshot['timeline_pages'][0]['pr']['timelineItems']
        events = items['nodes']
        events[-2].update(createdAt=timing['merged_event_at'], commit=dict(oid=head))
        events[-1]['createdAt'] = timing['closed_event_at']
        if condition == 'reverse_events':
            events[-2:] = reversed(events[-2:])
        if condition in ('LabeledEvent', 'PullRequestReview', 'ClosedEvent'):
            events.append(dict(__typename=condition, id='manual-event', createdAt=timing['updated_at']))
        if condition == 'confirmation_extra_review' and key == 'confirmed_after':
            events.append(dict(__typename='PullRequestReview', id='new-review'))
        items['totalCount'] = len(events)
        if condition == 'missing_page':
            items['pageInfo']['hasNextPage'] = True
        if condition == 'edit_undo':
            edits = snapshot['edit_pages'][0]['pr']['userContentEdits']
            edits['nodes'] = [dict(id=change, diff=change, editedAt=timing['merged_at'],
                                   createdAt=timing['merged_at'], updatedAt=timing['merged_at'], deletedAt=None)
                              for change in ('changed', 'restored')]
            edits.update(totalCount=2, pageInfo=dict(hasNextPage=False, endCursor='last-edit'))
    opened = (created['pull'], receipt['before_issue'], proof['before'])
    samples = []
    for poll in case['polls']:
        if poll.startswith('open'):
            count = {'open': 1, 'open_until_final_probe': 3, 'open_until_deadline': 4}[poll]
            samples.extend([opened] * count)
        else:
            samples.append((receipt['pull'], receipt['issue'], proof['after']))
            samples.append((proof['confirmed_pull'], proof['confirmed_issue'], proof['confirmed_after']))
    return receipt, samples


@pytest.mark.parametrize('case', CAS_CASES['cases'], ids=lambda case: case['name'])
def test_shared_async_cas_observation(monkeypatch, case):
    receipt, snapshots = cas_samples(case)
    calls = fake_readback(monkeypatch, receipt, snapshots)
    elapsed = [0]
    def sleep(delay):
        elapsed[0] += delay
    clock = SimpleNamespace(monotonic=lambda: elapsed[0], sleep=sleep)
    monkeypatch.setattr(land, 'time', clock)
    monkeypatch.setattr(land.pr_proof, 'time', clock)
    proof = receipt['proof']
    def collect():
        return land.operation_receipt(19, 'merge', receipt['expected'], receipt['started_at'], receipt['finished_at'],
                                      receipt['merge_sha'], (receipt['before_issue'], proof['before']),
                                      proof['operation'], (proof['observation_started_at'], 20))
    if case['accept']:
        assert collect()['proof']['operation']['kind'] == 'cas_push'
    else:
        with pytest.raises(ValueError):
            collect()
    if case['condition'] == 'no_completed_merge':
        assert len(calls) == 4 and all('pulls/19' in args[0] for args in calls)
    if case['name'] == 'late_appearance_inside_budget':
        assert elapsed[0] >= 16
    assert elapsed[0] <= 20


def test_async_cas_deadline_includes_proof_collection(monkeypatch):
    receipt, snapshots = cas_samples(CAS_CASES['cases'][0])
    fake_readback(monkeypatch, receipt, snapshots)
    original = land.pr_proof.gh_response
    elapsed = [0]
    clock = SimpleNamespace(monotonic=lambda: elapsed[0], sleep=lambda delay: elapsed.__setitem__(0, elapsed[0]+delay))
    monkeypatch.setattr(land, 'time', clock)
    monkeypatch.setattr(land.pr_proof, 'time', clock)
    def slow(args, status, timeout):
        assert 0 < timeout <= 20 - elapsed[0]
        if timeout < 6:
            elapsed[0] += timeout
            raise subprocess.TimeoutExpired('gh', timeout)
        elapsed[0] += 6
        return original(args, status, timeout)
    monkeypatch.setattr(land.pr_proof, 'gh_response', slow)
    proof = receipt['proof']
    with pytest.raises(subprocess.TimeoutExpired):
        land.operation_receipt(19, 'merge', receipt['expected'], receipt['started_at'], receipt['finished_at'],
                               receipt['merge_sha'], (receipt['before_issue'], proof['before']), proof['operation'],
                               (receipt['finished_at'], 20))
    assert elapsed[0] == 20


def test_cas_refuses_duplicate_merge_and_absent_closure():
    receipt, _ = cas_samples(CAS_CASES['cases'][0])
    for stage in ('after', 'confirmed_after'):
        events = receipt['proof'][stage]['timeline_pages'][0]['pr']['timelineItems']['nodes']
        events[-1] = dict(events[-2], id='second-merge')
    with pytest.raises(ValueError, match='exactly one merge and one close'):
        land.pr_proof.validate_receipt(receipt, 'demo/project', 19)


@pytest.mark.parametrize('field', ['merged_at', 'closed_at', 'updated_at', 'merged_event_at', 'closed_event_at'])
@pytest.mark.parametrize('offset', [-1, 5])
def test_cas_each_timestamp_has_both_server_bounds(field, offset):
    receipt, _ = cas_samples(CAS_CASES['cases'][0])
    value = (land.pr_proof.timestamp(CAS_CASES['epoch']) + timedelta(seconds=offset)).isoformat()
    proof = receipt['proof']
    events = proof['after']['timeline_pages'][0]['pr']['timelineItems']['nodes'][-2:]
    if field.endswith('event_at'):
        events[0 if field == 'merged_event_at' else 1]['createdAt'] = value
    else:
        receipt['pull'][field] = value
    with pytest.raises(ValueError, match='outside GitHub clock bounds'):
        land.pr_proof.validate_cas_window(receipt, 'demo/project', 19, events)


@pytest.mark.parametrize('damage', ['past-anchor', 'missing-date', 'modified-open-body', 'late-confirmation'])
def test_cas_exact_pre_push_and_post_promotion_anchors(damage):
    receipt, _ = cas_samples(CAS_CASES['cases'][0])
    proof = receipt['proof']
    anchor = proof['operation']['response']['before_push']
    if damage == 'past-anchor':
        anchor['server_at'] = receipt['before_issue']['created_at']
    elif damage == 'missing-date':
        del anchor['server_at']
    elif damage == 'modified-open-body':
        anchor['pull']['body'] = 'manual'
    else:
        proof['confirmed_after']['captured_at'] = (land.pr_proof.timestamp(proof['observation_started_at'])
                                                   + timedelta(seconds=21)).isoformat()
    with pytest.raises((KeyError, ValueError)):
        land.pr_proof.validate_receipt(receipt, 'demo/project', 19)


def test_cas_open_read_mutation_stops_before_retry(monkeypatch):
    receipt, samples = cas_samples(CAS_CASES['cases'][0])
    samples[0][0]['body'] = 'manual edit while open'
    calls = fake_readback(monkeypatch, receipt, samples)
    proof = receipt['proof']
    with pytest.raises(ValueError, match='inconsistent REST body'):
        land.operation_receipt(19, 'merge', receipt['expected'], receipt['started_at'], receipt['finished_at'],
                               receipt['merge_sha'], (receipt['before_issue'], proof['before']), proof['operation'],
                               (receipt['finished_at'], land.time.monotonic() + 20))
    assert len(calls) == 1


@pytest.mark.parametrize('promotion_fails', [False, True])
def test_receipt_interrupt_preserves_reported_landing_and_link(world, monkeypatch, capsys, promotion_fails):
    seed_local_branch(world, 'work/agy/demo')
    monkeypatch.setattr(land, 'known_merge_id', lambda *_: 18)
    monkeypatch.setattr(land, 'expected_pr_before_merge', lambda *_: ({}, {}, {}))
    monkeypatch.setattr(land, 'before_cas_push', lambda *_: {'server_at': 'pre-push'})
    links = []
    if promotion_fails:
        def reject(*args):
            raise land.Refused('test readback failure')
        monkeypatch.setattr(land, 'promote', reject)

    def record(*args, **kwargs):
        if len(args) == 2:
            links.append(args)
            return
        output = capsys.readouterr()
        assert ('promotion FAILED' in output.err) if promotion_fails else ('landed branch' in output.out)
        raise KeyboardInterrupt

    monkeypatch.setattr(land, 'record_pr_operation', record)
    try:
        result = run_branch(world, create_pr=lambda *args, **kwargs: 'https://github.com/tpurtell/cuteafd/pull/19')
    except KeyboardInterrupt:
        pytest.fail('receipt interrupt escaped after the landing was reported')
    assert result == (3 if promotion_fails else 0)
    assert 'receipt collection interrupted' in capsys.readouterr().err
    assert links == [(19, 18)]
    assert git(world.origin, 'rev-parse', 'dev') == world.head


def test_synchronous_api_merge_still_requires_equal_rest_lifecycle_times(monkeypatch):
    receipt = receipt_inputs('merge')
    # Events agree with merged_at; only closed_at differs. This must never
    # acquire the asynchronous CAS policy, even with an otherwise complete proof.
    for row in (receipt['pull'], receipt['issue'], receipt['proof']['confirmed_pull'], receipt['proof']['confirmed_issue']):
        row['closed_at'] = '2026-11-30T10:00:59Z'
    with pytest.raises(ValueError, match='single synchronous merge'):
        assemble(monkeypatch, receipt)


def test_issue_merge_marker_must_match_pull(monkeypatch):
    receipt = receipt_inputs('merge')
    receipt['issue']['pull_request']['merged_at'] = None
    with pytest.raises(ValueError, match='issue/pull merge markers differ'):
        assemble(monkeypatch, receipt)


def test_cas_requires_issue_merge_marker():
    receipt, _ = cas_samples(CAS_CASES['cases'][0])
    del receipt['issue']['pull_request']['merged_at']
    del receipt['proof']['confirmed_issue']['pull_request']['merged_at']
    with pytest.raises(ValueError, match='missing CAS issue merge marker'):
        land.pr_proof.validate_receipt(receipt, 'demo/project', 19)
