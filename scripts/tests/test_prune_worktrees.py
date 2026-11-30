import importlib.machinery
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'dev' / 'prune-worktrees'
sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))
import worktree_safety  # noqa: E402


def git(path, *args):
    return subprocess.run(['git', '-C', str(path), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def trees(tmp_path):
    root = tmp_path / 'main'
    root.mkdir()
    git(root, 'init', '-b', 'dev')
    git(root, 'config', 'user.email', 'test@example.invalid')
    git(root, 'config', 'user.name', 'Test')
    (root / 'source').write_text('base\n')
    git(root, 'add', 'source')
    git(root, 'commit', '-m', 'Base')
    remote = tmp_path / 'origin.git'
    subprocess.run(['git', 'init', '--bare', str(remote)], check=True, capture_output=True)
    git(root, 'remote', 'add', 'origin', str(remote))
    git(root, 'push', 'origin', 'dev')
    paths = {}
    for name in ('merged', 'unmerged', 'dirty', 'live', 'pid', 'deleted', 'target', 'locked', 'never-pushed'):
        path = tmp_path / name
        git(root, 'worktree', 'add', '-b', 'work/' + name, str(path))
        paths[name] = path
        if name in ('unmerged', 'deleted', 'never-pushed'):
            (path / 'source').write_text(name)
            git(path, 'add', 'source')
            git(path, 'commit', '-m', name)
        if name != 'never-pushed':
            git(root, 'push', '-u', 'origin', 'work/' + name)
    git(root, 'push', 'origin', '--delete', 'work/deleted')
    (paths['dirty'] / 'unknown').write_text('preserve me')
    (paths['target'] / 'target-debug').mkdir()
    (paths['target'] / 'target-debug/artifact').write_text('output')
    git(root, 'worktree', 'lock', str(paths['locked']))
    detached = tmp_path / 'detached'
    git(root, 'worktree', 'add', '--detach', str(detached))
    paths['detached'] = detached
    for path in paths.values():
        for item in path.rglob('*'):
            if item.is_file():
                os.utime(item, (time.time() - 3600, time.time() - 3600))
    recent = tmp_path / 'recent'
    git(root, 'worktree', 'add', '-b', 'work/recent', str(recent))
    paths['recent'] = recent
    home = tmp_path / 'home'
    pid_dir = home / 'Developer/cuteafd/peerswarm.state/caches/builds/pid'
    pid_dir.mkdir(parents=True)
    (pid_dir / 'worker.pid').write_text(str(os.getpid()))
    orphan = home / 'Developer/cuteafd-orphan'
    orphan.mkdir(parents=True)
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], cwd=paths['live'])
    try:
        yield root, paths, home, orphan
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def run(trees, *args):
    root, _, home, _ = trees
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=root,
                          env={**os.environ, 'HOME': str(home)}, capture_output=True, text=True)


def test_dry_run_keeps_dirty_live_unmerged_and_reports_orphans(trees):
    result = run(trees)
    assert result.returncode == 0, result.stderr
    removing, keeping = result.stdout.split('keep (review)')
    for name in ('merged', 'deleted', 'target', 'detached'):
        assert str(trees[1][name]) in removing
    for name in ('dirty', 'live', 'pid', 'unmerged', 'locked', 'never-pushed', 'recent'):
        assert str(trees[1][name]) in keeping
        assert str(trees[1][name]) not in removing
    assert str(trees[3]) in keeping
    assert all(path.exists() for path in trees[1].values())


def test_apply_uses_git_removal_and_preserves_review_and_orphan_dirs(trees):
    result = run(trees, '--apply')
    assert result.returncode == 0, result.stderr
    for name in ('merged', 'deleted', 'target', 'detached'):
        assert not trees[1][name].exists()
    for name in ('dirty', 'live', 'pid', 'unmerged', 'locked', 'never-pushed', 'recent'):
        assert trees[1][name].exists()
    assert trees[0].exists() and trees[3].exists()


def _git_sub(path, *args):
    return subprocess.run(
        ['git', '-c', 'protocol.file.allow=always', '-C', str(path), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'GIT_AUTHOR_NAME': 'Test',
            'GIT_AUTHOR_EMAIL': 'test@example.invalid',
            'GIT_COMMITTER_NAME': 'Test',
            'GIT_COMMITTER_EMAIL': 'test@example.invalid',
        },
    ).stdout.strip()


def _age_tree(root):
    old = time.time() - 7200
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                os.utime(fpath, (old, old))


@pytest.fixture
def sub_world(tmp_path):
    # Create bare remotes for nested submodule, direct submodule, and superproject.
    nested_remote = tmp_path / 'nested-origin.git'
    sub_remote = tmp_path / 'sub-origin.git'
    main_remote = tmp_path / 'main-origin.git'
    for bare in (nested_remote, sub_remote, main_remote):
        subprocess.run(['git', 'init', '--bare', '-b', 'main', str(bare)], check=True, capture_output=True)

    # Seed nested submodule.
    nested_seed = tmp_path / 'nested-seed'
    nested_seed.mkdir()
    _git_sub(nested_seed, 'init', '-b', 'main')
    (nested_seed / '.gitignore').write_text('*.ign\n')
    (nested_seed / 'nested.txt').write_text('nested-base\n')
    _git_sub(nested_seed, 'add', '.gitignore', 'nested.txt')
    _git_sub(nested_seed, 'commit', '-m', 'nested base')
    _git_sub(nested_seed, 'remote', 'add', 'origin', str(nested_remote))
    _git_sub(nested_seed, 'push', 'origin', 'main')

    # Seed direct submodule with nested submodule inside it.
    sub_seed = tmp_path / 'sub-seed'
    sub_seed.mkdir()
    _git_sub(sub_seed, 'init', '-b', 'main')
    (sub_seed / '.gitignore').write_text('*.ign\n')
    (sub_seed / 'sub.txt').write_text('sub-base\n')
    _git_sub(sub_seed, 'submodule', 'add', str(nested_remote), 'nested')
    _git_sub(sub_seed, 'add', '.gitignore', 'sub.txt', '.gitmodules', 'nested')
    _git_sub(sub_seed, 'commit', '-m', 'sub base')
    _git_sub(sub_seed, 'remote', 'add', 'origin', str(sub_remote))
    _git_sub(sub_seed, 'push', 'origin', 'main')

    # Seed superproject on branch dev with sub (which contains nested).
    main_repo = tmp_path / 'main'
    main_repo.mkdir()
    _git_sub(main_repo, 'init', '-b', 'dev')
    (main_repo / '.gitignore').write_text('*.ign\n')
    (main_repo / 'root.txt').write_text('root-base\n')
    _git_sub(main_repo, 'submodule', 'add', str(sub_remote), 'sub')
    _git_sub(main_repo, 'submodule', 'update', '--init', '--recursive')
    _git_sub(main_repo, 'add', '.gitignore', 'root.txt', '.gitmodules', 'sub')
    _git_sub(main_repo, 'commit', '-m', 'root base')
    _git_sub(main_repo, 'remote', 'add', 'origin', str(main_remote))
    _git_sub(main_repo, 'push', 'origin', 'dev')

    home = tmp_path / 'home'
    home.mkdir()

    def make_wt(name, *, init_submodules=True):
        wt = tmp_path / f'wt-{name}'
        _git_sub(main_repo, 'worktree', 'add', '-b', f'work/{name}', str(wt))
        _git_sub(main_repo, 'push', '-u', 'origin', f'work/{name}')
        if init_submodules:
            _git_sub(wt, 'submodule', 'update', '--init', '--recursive')
        _age_tree(wt)
        return wt, wt / 'sub', wt / 'sub' / 'nested'

    return main_repo, home, make_wt, tmp_path


def test_apply_removes_truly_clean_worktree_with_nested_submodules(sub_world):
    main_repo, home, make_wt, _ = sub_world
    wt, sub, nested = make_wt('clean-sub')
    assert (nested / 'nested.txt').exists()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not wt.exists()
    assert not sub.exists()


@pytest.mark.parametrize('layer', ['sub', 'nested'])
@pytest.mark.parametrize('hazard', [
    'modified',
    'staged',
    'untracked',
    'ignored',
    'stashed',
    'local-head-commit',
    'local-branch-commit',
    'local-tag-commit',
])
def test_apply_refuses_and_preserves_submodule_and_nested_submodule_hazards(sub_world, layer, hazard):
    main_repo, home, make_wt, _ = sub_world
    wt, sub, nested = make_wt(f'{layer}-{hazard}')
    target = sub if layer == 'sub' else nested
    tracked = target / ('sub.txt' if layer == 'sub' else 'nested.txt')

    if hazard == 'modified':
        tracked.write_text('unsaved edit\n')
    elif hazard == 'staged':
        (target / 'staged.txt').write_text('staged work\n')
        _git_sub(target, 'add', 'staged.txt')
    elif hazard == 'untracked':
        (target / 'untracked.txt').write_text('untracked work\n')
    elif hazard == 'ignored':
        (target / 'secret.ign').write_text('ignored work\n')
    elif hazard == 'stashed':
        tracked.write_text('stashed edit\n')
        _git_sub(target, 'stash', 'push', '-m', 'wip')
    elif hazard == 'local-head-commit':
        tracked.write_text('local detached commit\n')
        _git_sub(target, 'add', tracked.name)
        _git_sub(target, 'commit', '-m', 'local-only head')
    elif hazard == 'local-branch-commit':
        base_oid = _git_sub(target, 'rev-parse', 'HEAD')
        _git_sub(target, 'checkout', '-b', 'wip-unpushed')
        tracked.write_text('local branch commit\n')
        _git_sub(target, 'add', tracked.name)
        _git_sub(target, 'commit', '-m', 'local-only branch')
        _git_sub(target, 'checkout', '--detach', base_oid)
    elif hazard == 'local-tag-commit':
        base_oid = _git_sub(target, 'rev-parse', 'HEAD')
        tracked.write_text('local tag commit\n')
        _git_sub(target, 'add', tracked.name)
        _git_sub(target, 'commit', '-m', 'local-only tag')
        _git_sub(target, 'tag', 'local-save')
        _git_sub(target, 'checkout', '--detach', base_oid)

    # Age every file past 30 minutes so refusal MUST come from submodule safety, not mtime.
    _age_tree(wt)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert wt.exists(), f'{layer}/{hazard} worktree was unexpectedly removed!\n{result.stdout}\n{result.stderr}'
    assert target.exists()
    _, keeping = result.stdout.split('keep (review)')
    assert str(wt) in keeping
    assert 'file modified within 30 minutes' not in keeping
    if hazard == 'stashed':
        assert _git_sub(target, 'stash', 'list') != ''
    elif hazard == 'ignored':
        assert (target / 'secret.ign').read_text() == 'ignored work\n'
    elif hazard == 'untracked':
        assert (target / 'untracked.txt').read_text() == 'untracked work\n'
    elif hazard == 'local-branch-commit':
        assert _git_sub(target, 'rev-parse', '--verify', 'refs/heads/wip-unpushed')
    elif hazard == 'local-tag-commit':
        assert _git_sub(target, 'rev-parse', '--verify', 'refs/tags/local-save')


def test_apply_refuses_nonempty_uninitialized_submodule_dir(sub_world):
    main_repo, home, make_wt, _ = sub_world
    wt, sub, _ = make_wt('uninit-nonempty', init_submodules=False)
    sub.mkdir(exist_ok=True)
    (sub / 'stray.txt').write_text('do not lose me\n')
    _age_tree(wt)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (sub / 'stray.txt').read_text() == 'do not lose me\n'
    _, keeping = result.stdout.split('keep (review)')
    assert 'non-empty uninitialized directory' in keeping


def test_worktree_safety_confinement_symlink_and_mount_checks(sub_world):
    main_repo, _, make_wt, tmp_path = sub_world

    # 1. Submodule gitdir escaping confinement (same commit so top-level status is clean).
    wt_escape, sub_escape, _ = make_wt('escape')
    sub_head = _git_sub(sub_escape, 'rev-parse', 'HEAD')
    rogue = tmp_path / 'rogue-clone'
    subprocess.run(
        ['git', '-c', 'protocol.file.allow=always', 'clone', '-q', str(tmp_path / 'sub-origin.git'), str(rogue)],
        check=True, capture_output=True,
    )
    _git_sub(rogue, 'checkout', '-q', '--detach', sub_head)
    (sub_escape / '.git').write_text(f'gitdir: {rogue / ".git"}\n')
    hazards = worktree_safety.worktree_hazards(wt_escape, main_root=main_repo, allow_top_level_target_dirs=True)
    assert hazards and 'escapes confinement' in hazards[0]

    # 2. Submodule .git symlink is refused.
    wt_sym, sub_sym, _ = make_wt('sym-git')
    (sub_sym / '.git').unlink()
    (sub_sym / '.git').symlink_to(rogue / '.git')
    sym_hazards = worktree_safety.worktree_hazards(wt_sym, main_root=main_repo, allow_top_level_target_dirs=True)
    assert sym_hazards and '.git is a symlink' in sym_hazards[0]

    # 3. Active mount detection, malformed mountinfo fail-closed, and missing mountinfo fail-closed.
    mountinfo = tmp_path / 'mountinfo'
    mountinfo.write_text(
        f'22 1 0:20 / / rw - ext4 /dev/sda1 rw\n'
        f'99 22 0:45 / {wt_escape}/sub rw - tmpfs tmpfs rw\n'
    )
    mounts = worktree_safety.active_mounts_under(wt_escape, mountinfo_path=mountinfo)
    assert mounts and 'active mount' in mounts[0]
    malformed = tmp_path / 'mountinfo-bad'
    malformed.write_text('22 1 0:20 / / rw - ext4 /dev/sda1 rw\ncorrupt-row-without-separator\n')
    bad_mounts = worktree_safety.active_mounts_under(wt_escape, mountinfo_path=malformed)
    assert bad_mounts and 'malformed mountinfo row 2' in bad_mounts[0]
    missing = worktree_safety.active_mounts_under(wt_escape, mountinfo_path=tmp_path / 'no-such-mountinfo')
    assert missing and 'cannot read mount table' in missing[0]


def test_external_retention_rejects_stale_candidate_remotes_and_preserves_exact_tags(sub_world):
    main_repo, home, make_wt, tmp_path = sub_world

    # Publish an annotated tag v1.0 to the surviving sub-origin remote & main/sub.
    _git_sub(main_repo / 'sub', 'tag', '-a', 'v1.0', '-m', 'release v1.0')
    _git_sub(main_repo / 'sub', 'push', 'origin', 'refs/tags/v1.0')

    # (a) Stale candidate-only refs/remotes/origin/main pointing at an unpushed local branch commit
    # (with HEAD back at the clean pinned commit so top-level git status is 100% clean) MUST be refused.
    wt_stale, sub_stale, _ = make_wt('stale-remote')
    base_oid = _git_sub(sub_stale, 'rev-parse', 'HEAD')
    _git_sub(sub_stale, 'checkout', '-b', 'wip-forged')
    (sub_stale / 'sub.txt').write_text('unpushed commit forged into local remote ref\n')
    _git_sub(sub_stale, 'add', 'sub.txt')
    _git_sub(sub_stale, 'commit', '-m', 'local-only forged remote')
    forged_oid = _git_sub(sub_stale, 'rev-parse', 'HEAD')
    _git_sub(sub_stale, 'update-ref', 'refs/remotes/origin/main', forged_oid)
    _git_sub(sub_stale, 'checkout', '--detach', base_oid)
    assert _git_sub(wt_stale, 'status', '--porcelain=v1') == ''
    _age_tree(wt_stale)

    # (b) Local-only annotated tag pointing at an ALREADY-PUSHED commit MUST be refused.
    wt_local_tag, sub_local_tag, _ = make_wt('local-annot-tag')
    _git_sub(sub_local_tag, 'tag', '-a', 'local-note', '-m', 'keep this local annotation')
    _age_tree(wt_local_tag)

    # (c) Re-annotated tag with same name as upstream v1.0 but different tag object OID MUST be refused.
    wt_retag, sub_retag, _ = make_wt('retagged-v1')
    _git_sub(sub_retag, 'tag', '-f', '-a', 'v1.0', '-m', 'local modified annotation')
    _age_tree(wt_retag)

    # (d) Clean worktree carrying the exact externally-retained commit + exact annotated tag v1.0 MUST pass.
    wt_ok, sub_ok, _ = make_wt('retained-ok')
    assert _git_sub(sub_ok, 'rev-parse', 'refs/tags/v1.0') == _git_sub(main_repo / 'sub', 'rev-parse', 'refs/tags/v1.0')
    _age_tree(wt_ok)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not wt_ok.exists()
    assert wt_stale.exists() and _git_sub(sub_stale, 'rev-parse', 'refs/heads/wip-forged') == forged_oid
    assert wt_local_tag.exists() and _git_sub(sub_local_tag, 'rev-parse', '--verify', 'refs/tags/local-note')
    assert wt_retag.exists()
    _, keeping = result.stdout.split('keep (review)')
    assert str(wt_stale) in keeping and 'unretained local commit' in keeping
    assert str(wt_local_tag) in keeping and 'unretained local tag refs/tags/local-note' in keeping
    assert str(wt_retag) in keeping and 'unretained local tag refs/tags/v1.0' in keeping


@pytest.mark.parametrize('scope', ['top-level', 'sub', 'nested'])
@pytest.mark.parametrize('flag', ['--assume-unchanged', '--skip-worktree'])
def test_apply_refuses_assume_unchanged_and_skip_worktree_flags(sub_world, scope, flag):
    main_repo, home, make_wt, _ = sub_world
    wt, sub, nested = make_wt(f'idx-{scope}-{flag.lstrip("-")}')
    target_repo = {'top-level': wt, 'sub': sub, 'nested': nested}[scope]
    tracked_name = {'top-level': 'root.txt', 'sub': 'sub.txt', 'nested': 'nested.txt'}[scope]
    (target_repo / tracked_name).write_text('hidden tracked edit\n')
    _git_sub(target_repo, 'update-index', flag, tracked_name)
    # Confirm porcelain status alone is blind to this hidden tracked edit.
    assert _git_sub(target_repo, 'status', '--porcelain=v1') == ''
    _age_tree(wt)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert wt.exists(), f'{scope} {flag} hidden edit was destroyed!'
    assert (target_repo / tracked_name).read_text() == 'hidden tracked edit\n'
    _, keeping = result.stdout.split('keep (review)')
    assert str(wt) in keeping
    expected_token = 'assume-unchanged' if flag == '--assume-unchanged' else 'skip-worktree'
    assert expected_token in keeping


def test_apply_does_not_globally_prune_missing_worktree_admin_metadata(sub_world):
    main_repo, home, make_wt, _ = sub_world
    wt_missing, _, _ = make_wt('missing-admin')
    wt_clean, _, _ = make_wt('clean-prunable')
    admin_dir = Path(_git_sub(wt_missing, 'rev-parse', '--absolute-git-dir'))
    assert admin_dir.is_dir()
    # Delete the working directory while leaving its registered git admin metadata intact.
    shutil.rmtree(wt_missing)
    assert not wt_missing.exists() and admin_dir.is_dir()

    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--apply'],
        cwd=main_repo,
        env={**os.environ, 'HOME': str(home)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not wt_clean.exists()
    assert admin_dir.is_dir(), 'unrelated missing worktree admin metadata was unexpectedly pruned!'
    _, keeping = result.stdout.split('keep (review)')
    assert str(wt_missing) in keeping and 'missing directory' in keeping


def test_recheck_candidate_refuses_branch_identity_and_eligibility_changes(sub_world):
    main_repo, _, make_wt, _ = sub_world
    loader = importlib.machinery.SourceFileLoader('prune_worktrees_mod', str(SCRIPT))
    spec = importlib.util.spec_from_loader('prune_worktrees_mod', loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    wt, _, _ = make_wt('recheck-race')
    main_git_dir = Path(_git_sub(main_repo, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    head = _git_sub(wt, 'rev-parse', 'HEAD')
    resolved, dir_id, wt_git_dir = mod.capture_identity(wt, main_repo.resolve(strict=True), main_git_dir)
    snapshot = mod.CandidateSnapshot(
        raw_path=wt,
        resolved_path=resolved,
        dir_identity=dir_id,
        git_dir=wt_git_dir,
        branch='work/recheck-race',
        head=head,
        task='recheck-race',
        eligible_via='merged',
    )
    assert mod.recheck_candidate(main_repo, snapshot) is None

    # 1. Changing branch at the EXACT same SHA must be refused.
    _git_sub(wt, 'checkout', '-b', 'work/switched-same-sha')
    reason = mod.recheck_candidate(main_repo, snapshot)
    assert reason is not None and 'branch changed during scan' in reason
    _git_sub(wt, 'checkout', 'work/recheck-race')

    # 2. Directory identity mismatch must be refused.
    bad_id = mod.CandidateSnapshot(**{**snapshot.__dict__, 'dir_identity': (dir_id[0], dir_id[1] + 1)})
    reason = mod.recheck_candidate(main_repo, bad_id)
    assert reason is not None and 'directory identity changed' in reason

    # 3. Deleted-upstream eligibility revoked (branch re-pushed on origin) must be refused.
    wt_del, _, _ = make_wt('recheck-deleted', init_submodules=False)
    (wt_del / 'root.txt').write_text('unmerged change\n')
    _git_sub(wt_del, 'add', 'root.txt')
    _git_sub(wt_del, 'commit', '-m', 'unmerged')
    _git_sub(main_repo, 'push', '-u', 'origin', 'work/recheck-deleted')
    _git_sub(main_repo, 'push', 'origin', '--delete', 'work/recheck-deleted')
    _age_tree(wt_del)
    del_head = _git_sub(wt_del, 'rev-parse', 'HEAD')
    del_res, del_id, del_git_dir = mod.capture_identity(wt_del, main_repo.resolve(strict=True), main_git_dir)
    del_snap = mod.CandidateSnapshot(
        raw_path=wt_del,
        resolved_path=del_res,
        dir_identity=del_id,
        git_dir=del_git_dir,
        branch='work/recheck-deleted',
        head=del_head,
        task='recheck-deleted',
        eligible_via='deleted-upstream',
    )
    assert mod.recheck_candidate(main_repo, del_snap) is None
    _git_sub(main_repo, 'push', 'origin', 'work/recheck-deleted')
    reason = mod.recheck_candidate(main_repo, del_snap)
    assert reason is not None and 'no longer eligible' in reason


def test_external_retention_verifies_object_store_alternates_chain_and_tag_object_readability(sub_world):
    main_repo, _, make_wt, tmp_path = sub_world

    # 1. External repo whose objects/info/alternates points back INSIDE the candidate removal scope MUST be refused.
    wt, sub, _ = make_wt('alt-points-into-candidate')
    sub_git_dir = Path(_git_sub(sub, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    wt_git_dir = Path(_git_sub(wt, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    removal_scope = (wt.resolve(strict=True), wt_git_dir)

    # Create a bare external repo whose objects/info/alternates references candidate sub's objects dir.
    ext_bare = tmp_path / 'ext-depends-on-candidate.git'
    subprocess.run(['git', 'init', '--bare', '-b', 'main', str(ext_bare)], check=True, capture_output=True)
    alt_file = ext_bare / 'objects' / 'info' / 'alternates'
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    alt_file.write_text(f'{sub_git_dir / "objects"}\n')
    head_oid = _git_sub(sub, 'rev-parse', 'HEAD')
    _git_sub(ext_bare, 'update-ref', 'refs/heads/main', head_oid)

    # Repoint sub's origin to ext_bare and check with main_root=None (so only ext_bare could attest retention).
    _git_sub(sub, 'remote', 'set-url', 'origin', str(ext_bare))
    hazards = worktree_safety.unretained_ref_hazards(
        sub, sub_git_dir, external_sub_path=None, removal_scope=removal_scope,
    )
    assert hazards and 'unretained local commit' in hazards[0]

    # 2. External repo with a cycle in objects/info/alternates MUST fail closed.
    cyc_a = tmp_path / 'cyc-a.git'
    cyc_b = tmp_path / 'cyc-b.git'
    for bare in (cyc_a, cyc_b):
        subprocess.run(['git', 'init', '--bare', '-b', 'main', str(bare)], check=True, capture_output=True)
        (bare / 'objects' / 'info').mkdir(parents=True, exist_ok=True)
    (cyc_a / 'objects' / 'info' / 'alternates').write_text(f'{cyc_b / "objects"}\n')
    (cyc_b / 'objects' / 'info' / 'alternates').write_text(f'{cyc_a / "objects"}\n')
    assert worktree_safety._surviving_external_repo(cyc_a, sub_git_dir, removal_scope) is None

    # 3. External repo with a tag ref pointing to an unreadable/missing tag object MUST be refused.
    wt_tag, sub_tag, _ = make_wt('unreadable-ext-tag')
    sub_tag_git_dir = Path(_git_sub(sub_tag, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    wt_tag_git_dir = Path(_git_sub(wt_tag, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    _git_sub(sub_tag, 'tag', '-a', 'v-corrupt', '-m', 'annotated tag')
    tag_obj_oid = _git_sub(sub_tag, 'rev-parse', 'refs/tags/v-corrupt')

    # External bare repo has a loose ref for v-corrupt whose tag object was NOT copied!
    ext_tag_bare = tmp_path / 'ext-missing-tag-obj.git'
    subprocess.run(['git', 'clone', '--bare', '-q', str(tmp_path / 'sub-origin.git'), str(ext_tag_bare)], check=True)
    tag_ref_file = ext_tag_bare / 'refs' / 'tags' / 'v-corrupt'
    tag_ref_file.parent.mkdir(parents=True, exist_ok=True)
    tag_ref_file.write_text(f'{tag_obj_oid}\n')
    assert 'refs/tags/v-corrupt' not in worktree_safety._repo_exact_tags(ext_tag_bare)
    _git_sub(sub_tag, 'remote', 'set-url', 'origin', str(ext_tag_bare))

    # main/sub retains HEAD, so only v-corrupt is checked against ext_tag_bare and MUST fail as unreadable.
    tag_hazards = worktree_safety.unretained_ref_hazards(
        sub_tag, sub_tag_git_dir, external_sub_path=main_repo / 'sub',
        removal_scope=(wt_tag.resolve(strict=True), wt_tag_git_dir),
    )
    assert tag_hazards and 'unretained local tag refs/tags/v-corrupt' in tag_hazards[0]


def test_ambient_git_env_overrides_and_intermediate_symlink_hops_fail_closed(sub_world, monkeypatch):
    import shutil
    import zlib
    main_repo, _, _, tmp_path = sub_world

    wt = tmp_path / 'wt-r218'
    _git_sub(main_repo, 'worktree', 'add', '-b', 'work/r218', str(wt))
    _git_sub(wt, 'submodule', 'update', '--init', '--recursive')
    sub = wt / 'sub'
    sub_git_dir = Path(_git_sub(sub, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    wt_git_dir = Path(_git_sub(wt, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    removal_scope = (wt.resolve(strict=True), wt_git_dir)

    # 1. Ambient Git repository/object-store env overrides MUST fail closed.
    for env_var in (
        'GIT_DIR',
        'GIT_WORK_TREE',
        'GIT_COMMON_DIR',
        'GIT_OBJECT_DIRECTORY',
        'GIT_ALTERNATE_OBJECT_DIRECTORIES',
    ):
        monkeypatch.setenv(env_var, str(tmp_path / 'ambient-override'))
        hazards = worktree_safety.worktree_hazards(wt, main_root=main_repo)
        assert hazards and env_var in hazards[0], (env_var, hazards)
        assert worktree_safety._surviving_external_repo(tmp_path / 'sub-origin.git', sub_git_dir, removal_scope) is None
        monkeypatch.delenv(env_var, raising=False)

    # 2. Intermediate symlink hop through the candidate worktree directory MUST fail closed,
    # even though final canonical `.resolve()` lands outside `removal_scope`!
    outside_objects = tmp_path / 'outside-real-objects'
    ext_hop_bare = tmp_path / 'ext-hop.git'
    subprocess.run(['git', 'clone', '--bare', '-q', str(tmp_path / 'sub-origin.git'), str(ext_hop_bare)], check=True)
    shutil.move(str(ext_hop_bare / 'objects'), str(outside_objects))
    hop_in_wt = wt / 'target-hop-link'
    hop_in_wt.symlink_to(outside_objects)
    (ext_hop_bare / 'objects').symlink_to(hop_in_wt)
    assert (ext_hop_bare / 'objects').resolve(strict=True) == outside_objects.resolve(strict=True)
    assert worktree_safety._surviving_external_repo(ext_hop_bare, sub_git_dir, removal_scope) is None

    # 3. Ambiguous quoted/whitespace-padded objects/info/alternates line MUST fail closed.
    ext_quoted = tmp_path / 'ext-quoted-alt.git'
    subprocess.run(['git', 'clone', '--bare', '-q', str(tmp_path / 'sub-origin.git'), str(ext_quoted)], check=True)
    alt_file = ext_quoted / 'objects' / 'info' / 'alternates'
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    alt_file.write_text(f'"{outside_objects}"\n')
    assert worktree_safety._surviving_external_repo(ext_quoted, sub_git_dir, removal_scope) is None
    alt_file.write_text(f'  {outside_objects}  \n')
    assert worktree_safety._surviving_external_repo(ext_quoted, sub_git_dir, removal_scope) is None

    # 4. Corrupted/truncated AND bit-flipped loose tag objects MUST fail full-payload verification.
    _git_sub(sub, 'tag', '-a', 'v-trunc', '-m', 'annotated tag integrity check')
    tag_oid = _git_sub(sub, 'rev-parse', 'refs/tags/v-trunc')
    ext_tag_bare = tmp_path / 'ext-corrupt-tag.git'
    subprocess.run(['git', 'clone', '--bare', '-q', str(tmp_path / 'sub-origin.git'), str(ext_tag_bare)], check=True)
    _git_sub(sub, 'remote', 'set-url', 'origin', str(ext_tag_bare))
    _git_sub(sub, 'push', 'origin', 'refs/tags/v-trunc')
    # Sanity check: intact tag passes exact-tag full-payload verification.
    assert worktree_safety._repo_exact_tags(ext_tag_bare, {'refs/tags/v-trunc'}) == {'refs/tags/v-trunc': tag_oid}

    # Locate the loose tag object (unpack if packed) and corrupt it.
    loose_obj = ext_tag_bare / 'objects' / tag_oid[:2] / tag_oid[2:]
    assert loose_obj.is_file(), f'expected loose tag object at {loose_obj}'
    orig_bytes = loose_obj.read_bytes()

    # 4a. Truncated loose tag object -> MUST fail closed.
    loose_obj.chmod(0o644)
    loose_obj.write_bytes(orig_bytes[: max(1, len(orig_bytes) // 2)])
    assert 'refs/tags/v-trunc' not in worktree_safety._repo_exact_tags(ext_tag_bare, {'refs/tags/v-trunc'})
    trunc_hazards = worktree_safety.unretained_ref_hazards(
        sub, sub_git_dir, external_sub_path=main_repo / 'sub', removal_scope=removal_scope,
    )
    assert trunc_hazards and 'unretained local tag refs/tags/v-trunc' in trunc_hazards[0]

    # 4b. Valid-zlib loose tag object with a 1-byte payload flip (same length, wrong SHA-1) -> MUST fail closed.
    raw_decompressed = zlib.decompress(orig_bytes)
    assert b'integrity check' in raw_decompressed
    tampered = raw_decompressed.replace(b'integrity check', b'integrity FAIL!', 1)
    assert len(tampered) == len(raw_decompressed)
    loose_obj.write_bytes(zlib.compress(tampered))
    assert 'refs/tags/v-trunc' not in worktree_safety._repo_exact_tags(ext_tag_bare, {'refs/tags/v-trunc'})
    flip_hazards = worktree_safety.unretained_ref_hazards(
        sub, sub_git_dir, external_sub_path=main_repo / 'sub', removal_scope=removal_scope,
    )
    assert flip_hazards and 'unretained local tag refs/tags/v-trunc' in flip_hazards[0]


def test_rebase_across_move_remove_scratch_worktree_guard(sub_world):
    main_repo, _, _, tmp_path = sub_world
    spec = importlib.util.spec_from_file_location('rebase_across_move', ROOT / 'scripts/build/rebase_across_move.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Refuses worktree outside rebase-across-move-* scratch dir.
    non_scratch = tmp_path / 'not-scratch'
    non_scratch.mkdir()
    outside_wt = non_scratch / 'wt'
    _git_sub(main_repo, 'worktree', 'add', '-b', 'work/outside', str(outside_wt))
    with pytest.raises(SystemExit, match='outside rebase-across-move-'):
        mod.remove_scratch_worktree(main_repo, non_scratch, outside_wt)
    assert outside_wt.exists()

    # 2. Refuses dirty/untracked file in a real scratch worktree.
    scratch_dirty = Path(tempfile.mkdtemp(prefix='rebase-across-move-', dir=tmp_path))
    wt_dirty = scratch_dirty / 'wt'
    _git_sub(main_repo, 'worktree', 'add', '-b', 'work/scratch-dirty', str(wt_dirty))
    (wt_dirty / 'unexpected.ign').write_text('keep me\n')
    with pytest.raises(SystemExit, match='dirty'):
        mod.remove_scratch_worktree(main_repo, scratch_dirty, wt_dirty)
    assert (wt_dirty / 'unexpected.ign').exists()

    # 3. Refuses scratch worktree with unexpected submodule local commit.
    scratch_sub = Path(tempfile.mkdtemp(prefix='rebase-across-move-', dir=tmp_path))
    wt_sub = scratch_sub / 'wt'
    _git_sub(main_repo, 'worktree', 'add', '-b', 'work/scratch-sub', str(wt_sub))
    _git_sub(wt_sub, 'submodule', 'update', '--init', '--recursive')
    (wt_sub / 'sub' / 'sub.txt').write_text('unexpected submodule commit\n')
    _git_sub(wt_sub / 'sub', 'add', 'sub.txt')
    _git_sub(wt_sub / 'sub', 'commit', '-m', 'unexpected local submodule work')
    with pytest.raises(SystemExit, match='refusing to remove scratch worktree'):
        mod.remove_scratch_worktree(main_repo, scratch_sub, wt_sub)
    assert wt_sub.exists() and (wt_sub / 'sub' / 'sub.txt').read_text() == 'unexpected submodule commit\n'

    # 4. Clean scratch worktree created by rebase-across-move is removed cleanly (without --force).
    scratch_clean = Path(tempfile.mkdtemp(prefix='rebase-across-move-', dir=tmp_path))
    wt_clean = scratch_clean / 'wt'
    _git_sub(main_repo, 'worktree', 'add', '-b', 'work/scratch-clean', str(wt_clean))
    mod.remove_scratch_worktree(main_repo, scratch_clean, wt_clean)
    assert not wt_clean.exists() and not scratch_clean.exists()
