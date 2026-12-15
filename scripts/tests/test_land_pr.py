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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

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
                          env={**minimal_env(), 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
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


@pytest.fixture
def placement_world(world, tmp_path, monkeypatch):
    """Three distinct checkouts. The landing coordinator stays on dev."""
    import sqlite3

    p = land.parity
    manifest = world.work / p.MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / p.MANIFEST).read_bytes())
    lock = world.work / p.LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_bytes((ROOT / p.LOCK).read_bytes())
    git(world.work, 'add', p.MANIFEST, p.LOCK)
    commit(world.work, 'placement')
    world.head = commit(world.work, 'unrelated-tip')
    world.pr['headRefOid'] = world.head
    git(world.origin, 'fetch', '-q', str(world.work), '+HEAD:refs/pull/7/head')
    seed_local_branch(world)
    world.candidate = publish(world.local / 'placement-inputs', world.head, world.head)
    producer = tmp_path / 'producer'
    git(world.clone, 'worktree', 'add', '--detach', '-q', str(producer), world.head)
    assert git(world.clone, 'rev-parse', 'HEAD') == world.base
    work = tmp_path / 'state'
    monkeypatch.setattr(p, 'work_root', lambda: work)
    monkeypatch.setattr(p, 'coordinator', lambda: True)
    (work / 'data').mkdir(parents=True)
    db = sqlite3.connect(work / 'peerswarm.db')
    db.execute("""CREATE TABLE jobs (id INTEGER PRIMARY KEY, command TEXT, unit_name TEXT,
                  host TEXT, exec_mode TEXT, workdir TEXT, log_path TEXT, status TEXT, exit_code INTEGER,
                  finished_at TEXT, cancel_requested INTEGER, terminate_requested INTEGER)""")
    db.row_factory = sqlite3.Row
    world.producer, world.db = producer, db
    record_placement_job(world, world.base, 42)
    yield world
    db.close()


def record_placement_job(world, base, job_id):
    p, db = land.parity, world.db
    log = f'data/test-{job_id}.log'
    folder = (p.work_root() / log).with_suffix('.parity')
    folder.mkdir()
    command = f'scripts/dev/placement-parity --head {world.head} --inputs /archive.json'
    db.execute("""INSERT INTO jobs VALUES (?, ?, ?, 'local', 'local', ?, ?, 'succeeded', 0, 'finished', 0, 0)""",
               (job_id, command, f'test-{job_id}.service', str(world.producer), log))
    db.commit()
    row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
    cases = ''.join(f'<testcase name="{name}"/>' for name in p.ARCHIVE_TESTS)
    rust = ''.join(f'test {p.RUST_TEST}{name} ... ok\n' for name in p.RUST_CASES)
    pins = {name: ('Reader pins ' + json.dumps(ref)).encode()
            for name, ref in zip(p.OUTPUTS[:2], p.archive_spec()['batches'], strict=True)}
    outputs = {**pins, 'junit.xml': f'<testsuite>{cases}</testsuite>'.encode(), 'rust.txt': rust.encode()}
    receipt = p.evidence(row, world.head, base, outputs, p.archive_spec(),
                         json.loads((world.producer / p.LOCK).read_bytes()))
    for name, data in outputs.items():
        (folder / name).write_bytes(data)
    (folder / 'receipt.json').write_bytes(receipt)
    folder.with_suffix('.log').write_text(p.marker(receipt))
    world.evidence = folder


@pytest.mark.parametrize('mode', ['branch', 'pr'])
def test_landing_verifies_candidate_in_separate_clean_worktree(placement_world, mode):
    world = placement_world
    assert (run_branch(world, no_pr=True) if mode == 'branch' else run(world)) == 0
    assert link(world.local) == link(world.remote) == world.head


@pytest.mark.parametrize('damage', ['host', 'missing', 'dirty', 'moved', 'different-repo', 'retry', 'scope', 'evidence'])
def test_landing_refuses_before_staging(placement_world, monkeypatch, damage, capsys):
    world = placement_world
    if damage == 'host':
        monkeypatch.setattr(land.parity, 'coordinator', lambda: False)
    elif damage == 'missing':
        git(world.clone, 'worktree', 'remove', str(world.producer))
    elif damage == 'dirty':
        (world.producer / 'unexpected').write_text('dirty')
    elif damage == 'moved':
        git(world.producer, 'checkout', '-q', '--detach', world.base)
    elif damage == 'different-repo':
        # Same path and same commit, different Git common directory.
        git(world.clone, 'worktree', 'remove', str(world.producer))
        git(world.work, 'clone', '-q', str(world.work), str(world.producer))
        assert git(world.producer, 'rev-parse', 'HEAD') == world.head
    elif damage == 'retry':
        world.db.execute("UPDATE jobs SET status='running', exit_code=NULL")
        world.db.commit()
    elif damage == 'scope':
        receipt = world.evidence / 'receipt.json'
        modified = {**json.loads(receipt.read_bytes()), 'scope': 'cutover'}
        data = json.dumps(modified, sort_keys=True, separators=(',', ':')).encode()
        receipt.write_bytes(data)
        world.evidence.with_suffix('.log').write_text(land.parity.marker(data))
    else:
        (world.evidence / 'receipt.json').unlink()
    monkeypatch.setattr(land, 'stage', lambda *a: pytest.fail('staged before parity verification'))
    assert run(world) == 2
    assert run_branch(world, no_pr=True, dry_run=True) == 2
    assert 'raptor' in capsys.readouterr().err
    assert not world.merged and git(world.origin, 'rev-parse', 'dev') == world.base
    assert link(world.local) == link(world.remote) == 'a' * 40


@pytest.mark.parametrize('mode', ['branch', 'pr'])
def test_landing_rechecks_after_staging(placement_world, monkeypatch, mode):
    world = placement_world
    stage = land.stage

    def changed(*args):
        stage(*args)
        (world.evidence / 'rust.txt').write_text('changed')

    monkeypatch.setattr(land, 'stage', changed)
    assert (run_branch(world, no_pr=True) if mode == 'branch' else run(world)) == 2
    assert not world.merged and git(world.origin, 'rev-parse', 'dev') == world.base
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_placement_branch_lease_rejects_fast_forward_race_then_recovers(placement_world, monkeypatch, capsys):
    world = placement_world
    # The competing update is already an ancestor of the candidate. An ordinary
    # fast-forward push would succeed, so only the exact base lease protects it.
    advanced = git(world.clone, 'rev-parse', f'{world.head}~2')
    assert git(world.clone, 'rev-parse', f'{advanced}^') == world.base
    assert git(world.clone, 'remote', 'get-url', '--push', 'origin') == str(world.origin)
    attempts = []
    real_run = land.subprocess.run

    def race(cmd, *args, **kwargs):
        if cmd[:4] != ['git', '-C', str(world.clone), 'push']:
            return real_run(cmd, *args, **kwargs)
        expected = advanced if attempts else world.base
        assert f'--force-with-lease=refs/heads/dev:{expected}' in cmd
        if not attempts:
            # Mutate the temporary bare origin after the final parity recheck.
            git(world.origin, 'update-ref', 'refs/heads/dev', advanced, world.base)
        result = real_run(cmd, *args, **kwargs)
        attempts.append(result.returncode)
        return result

    monkeypatch.setattr(land.subprocess, 'run', race)
    assert run_branch(world, no_pr=True) == 2
    assert 'concurrently' in capsys.readouterr().err
    assert len(attempts) == 1 and attempts[0] != 0
    assert git(world.clone, 'rev-parse', 'origin/dev') == advanced
    # The candidate HEAD has not changed. Its earlier receipt still belongs
    # to the old base, so the next attempt must stop before another push.
    assert run_branch(world, no_pr=True) == 2
    assert 'placement parity missing or invalid' in capsys.readouterr().err
    assert len(attempts) == 1 and git(world.origin, 'rev-parse', 'dev') == advanced
    for builds in (world.local, world.remote):
        assert link(builds) == 'a' * 40 and link(builds, 'v4-placement-inputs') == 'b' * 40

    record_placement_job(world, advanced, 43)
    assert run_branch(world, no_pr=True) == 0
    assert len(attempts) == 2 and attempts[1] == 0
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    for builds in (world.local, world.remote):
        assert link(builds) == world.head and link(builds, 'v4-placement-inputs') == 'b' * 40


@pytest.mark.parametrize('failure', ['moved', 'missing', 'timeout', 'ambiguous'])
def test_placement_pr_checks_remote_dev_before_merge(placement_world, monkeypatch, failure, capsys):
    world = placement_world
    real_git = land.git
    stage = land.stage
    staged = []

    def stage_then_race(*args):
        stage(*args)
        staged.append(True)
        if failure == 'moved':
            git(world.origin, 'update-ref', 'refs/heads/dev', world.head)

    def probe(*args, **kwargs):
        if args[0] == 'ls-remote':
            assert kwargs['timeout'] == 60
            assert staged and args[1:] == ('--exit-code', '--refs', 'origin', 'refs/heads/dev')
            if failure == 'missing':
                raise land.Refused('ref missing')
            if failure == 'timeout':
                raise subprocess.TimeoutExpired('git', 1)
            if failure == 'ambiguous':
                return f'{world.base}\trefs/heads/dev\n{world.head}\trefs/heads/dev'
        return real_git(*args, **kwargs)

    monkeypatch.setattr(land, 'stage', stage_then_race)
    monkeypatch.setattr(land, 'git', probe)
    assert run(world) == 2
    assert 'remote dev' in capsys.readouterr().err
    assert staged and not world.merged and git(world.clone, 'rev-parse', 'origin/dev') == world.base
    assert link(world.local) == link(world.remote) == 'a' * 40


@pytest.mark.parametrize('contents', [None, b'{invalid'])
def test_unrelated_landing_never_reads_local_parity_manifest(world, monkeypatch, contents):
    # Import the module afresh to catch reads during land-pr startup as well.
    original = Path.read_bytes
    manifest = ROOT / land.parity.MANIFEST

    def broken(path):
        if path == manifest:
            if contents is None:
                raise FileNotFoundError(path)
            return contents
        return original(path)

    monkeypatch.setattr(Path, 'read_bytes', broken)
    spec = importlib.util.spec_from_file_location('fresh_parity', land.parity.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises((FileNotFoundError, json.JSONDecodeError)):
        module.archive_spec()
    monkeypatch.setattr(land, 'parity', module)
    assert run(world) == 0


def test_placement_landing_uses_only_candidate_manifest(placement_world, monkeypatch):
    world = placement_world
    monkeypatch.setattr(land.parity, 'archive_spec', lambda: pytest.fail('read coordinator manifest'))
    assert run(world, dry_run=True) == 0
    real_git = land.git

    def invalid_candidate(*args):
        if args == ('show', f'{world.head}:{land.parity.MANIFEST}'):
            return '{invalid'
        return real_git(*args)

    monkeypatch.setattr(land, 'git', invalid_candidate)
    assert run(world) == 2
    assert not world.merged and git(world.origin, 'rev-parse', 'dev') == world.base


def test_placement_lost_acknowledgements_recover_without_republishing(placement_world, capsys):
    world = placement_world
    v4 = publish(world.local / 'v4-placement-inputs', world.head, world.head)
    options = dict(no_pr=True, v4_publication=world.head, v4_inputs_sha256=v4)

    class DropAfterSuccess(FakeRemote):
        interrupt = 'install'
        copies = []

        def copy(self, source, destination):
            self.copies.append(source.parent.name)
            super().copy(source, destination)

        def run(self, argv, stdin):
            reply = super().run(argv, stdin)
            if argv[2] == self.interrupt:
                assert reply.returncode == 0 and json.loads(reply.stdout)['ok'] is True
                self.interrupt = None
                return subprocess.CompletedProcess(argv, 255, reply.stdout, 'connection lost')
            return reply

    remote = DropAfterSuccess()
    world.hosts[1].transport = remote
    assert run_branch(world, **options) == 2
    assert 'install failed (exit 255)' in capsys.readouterr().err
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert sha256(world.remote / 'placement-inputs' / world.head / 'INPUTS.json') == world.candidate
    assert remote.copies == ['placement-inputs']
    for builds in (world.local, world.remote):
        assert link(builds) == 'a' * 40 and link(builds, 'v4-placement-inputs') == 'b' * 40
        assert not list(builds.glob('*/.*tmp-*'))

    # Ready bytes cannot stand in for the reviewed parity receipt on retry.
    (world.evidence / 'rust.txt').write_text('stale')
    assert run_branch(world, **options) == 2
    assert 'placement parity missing or invalid' in capsys.readouterr().err
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert remote.copies == ['placement-inputs']

    record_placement_job(world, world.base, 43)
    remote.interrupt = 'flip'
    assert run_branch(world, **options) == 3
    err = capsys.readouterr().err
    assert 'flip failed (exit 255)' in err and '--resume-promotion' in err
    assert f'--v4-publication {world.head} --v4-inputs-sha256 {v4}' in err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local, 'v4-placement-inputs') == world.head
    assert link(world.remote, 'v4-placement-inputs') == 'b' * 40

    # A resume must verify both installed publications before changing links.
    staged = world.remote / 'v4-placement-inputs' / world.head / 'INPUTS.json'
    original = staged.read_bytes()
    staged.write_bytes(original + b' ')
    assert run_branch(world, resume_promotion=True, **options) == 2
    assert 'INPUTS.json sha256' in capsys.readouterr().err
    assert link(world.remote, 'v4-placement-inputs') == 'b' * 40
    staged.write_bytes(original)
    for _ in range(2):
        assert run_branch(world, resume_promotion=True, **options) == 0
        assert git(world.origin, 'rev-parse', 'dev') == world.head
        for builds in (world.local, world.remote):
            for store, digest in [('placement-inputs', world.candidate), ('v4-placement-inputs', v4)]:
                assert link(builds, store) == world.head
                assert sha256(builds / store / 'current/INPUTS.json') == digest
    assert remote.copies == ['placement-inputs', 'v4-placement-inputs']


def test_placement_copy_timeout_preserves_original_failure(world, capsys):
    class TimeoutRemote(FakeRemote):
        def copy(self, source, destination):
            super().copy(source, destination)
            raise subprocess.TimeoutExpired('rsync', 7200)

        def run(self, argv, stdin):
            reply = super().run(argv, stdin)
            if argv[2] == 'discard':
                raise subprocess.TimeoutExpired('ssh', 1800)
            return reply

    world.hosts[1].transport = TimeoutRemote()
    assert run(world) == 2
    err = capsys.readouterr().err
    assert 'rsync' in err and 'discard transport failed' in err
    assert not world.merged and not list(world.remote.glob('*/.*tmp-*'))
    assert link(world.local) == link(world.remote) == 'a' * 40


@pytest.mark.parametrize('output', ['', 'truncated', 'null', '{}', '{"ok":"false"}'])
def test_placement_transport_requires_unambiguous_status(world, monkeypatch, output):
    remote = world.hosts[1]
    monkeypatch.setattr(remote.transport, 'run', lambda *args: subprocess.CompletedProcess([], 0, output, ''))
    with pytest.raises(land.Refused, match='maxq: install returned invalid'):
        remote.op('install', 'staging', 'final')
