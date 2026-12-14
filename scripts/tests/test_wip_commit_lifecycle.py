"""Tests for Item #829: commit-aware WIP build source, root, and slot lifecycle.

Covers all five motivating job failure modes (#16941, #16949, #17009, #17080, #17085):
- source-<arm> holding OLD commit under the same --task
- WIP root owned by a prior task of the same (owner, item_id) vs foreign owner/item
- running container / active build lock protection (never touching an active slot)
- wip.sh --from-slot existing destination handling (same owner+item vs busy vs foreign)
- superseded idle slot retirement and GC eligibility against cache_gc_multihost
- --dry-run visibility and read-only guarantees
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/lib'))

import wip_slot_lifecycle as lc  # noqa: E402
import cache_gc_host_agent as ha  # noqa: E402
import cache_gc_multihost as mh  # noqa: E402

_CARDS_SPEC = importlib.util.spec_from_file_location('wip_cards', ROOT / 'scripts/bench/wip-cards.py')
cards = importlib.util.module_from_spec(_CARDS_SPEC)
_CARDS_SPEC.loader.exec_module(cards)

SHA_A = '7310feac992c1111111111111111111111111111'
SHA_B = '166a2f86a212e25517cc61cdef1278b3e6a1f5c9'
SHA_C = '89631682273f9ff7a3f75ea3d152967236ce47fe'


def _init_git_repo(path: Path, *, message: str = 'init') -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'config', 'user.email', 'test@example.com'], check=True)
    subprocess.run(['git', '-C', str(path), 'config', 'user.name', 'Test'], check=True)
    (path / 'f.txt').write_text(message + '\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(path), 'add', 'f.txt'], check=True)
    subprocess.run(['git', '-C', str(path), 'commit', '-q', '-m', message], check=True)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def _commit_in_repo(path: Path, content: str) -> str:
    (path / 'f.txt').write_text(content + '\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(path), 'commit', '-q', '-am', content], check=True)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def _write_wip_root(
    builds_dir: Path,
    cache_root: Path,
    *,
    task: str,
    instance: str,
    slot: str,
    revision: str,
    owner: str | None = None,
    item_id: int | None = None,
    requested_instance: str | None = None,
    requested_slot: str | None = None,
    write_wip_slot_reg: bool = True,
    write_owner_marker: bool = True,
    write_meta_marker: bool = True,
) -> Path:
    root = builds_dir / f'wip-{instance}'
    ws = root / 'slots' / slot / 'coordinator' / 'workspace'
    ws.mkdir(parents=True, exist_ok=True)
    (ws / '.cuteafd-source-revision').write_text(revision + '\n', encoding='utf-8')
    if write_owner_marker:
        (root / '.wip-card-owner.json').write_text(json.dumps({'task': task, 'instance': instance}), encoding='utf-8')
    if write_meta_marker:
        meta: dict = {
            'schema': 1,
            'task': task,
            'instance': instance,
            'slot': slot,
            'revision': revision,
        }
        if owner:
            meta['owner'] = owner
        if item_id is not None:
            meta['item_id'] = item_id
        if requested_instance:
            meta['requested_instance'] = requested_instance
        if requested_slot:
            meta['requested_slot'] = requested_slot
        (root / '.wip-card-meta.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf-8')
    if write_wip_slot_reg:
        payload: dict = {'slot': slot, 'wip_instance': instance, 'revision': revision, 'task': task}
        if owner:
            payload['owner'] = owner
        if item_id is not None:
            payload['item_id'] = item_id
        if requested_instance:
            payload['requested_instance'] = requested_instance
        if requested_slot:
            payload['requested_slot'] = requested_slot
        inst_dir = cache_root / 'wip-slots' / instance
        inst_dir.mkdir(parents=True, exist_ok=True)
        (inst_dir / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
        (cache_root / 'wip-slots' / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
    return root


def _patch_build_arms_env(monkeypatch, tmp_path: Path, *, docker_containers=None):
    builds_dir = tmp_path / 'builds'
    monkeypatch.setattr(cards.cuteafd_paths, 'builds_root', lambda repo=None: builds_dir)
    monkeypatch.setattr(cards.cuteafd_paths, 'cache_root', lambda repo=None: tmp_path)
    monkeypatch.setattr(
        cards.cuteafd_paths, 'builds_anchor',
        lambda p, *a, **kw: (builds_dir, Path(p).relative_to(builds_dir)),
    )
    for name, value in (
        ('build_scopes', {}),
        ('build_lock_mode', 'cpu-export'),
        ('build_slot_capable', True),
        ('seed_option_capable', True),
        ('lan_seeds_known', ('kakapo', 'cassowary')),
        ('toolchain_hash', 'abc12345'),
    ):
        monkeypatch.setattr(cards, name, lambda *a, value=value, **kw: value)
    if docker_containers is not None:
        monkeypatch.setattr(lc, 'default_docker_inspector', lambda docker_bin='docker': list(docker_containers))
    else:
        monkeypatch.setattr(lc, 'default_docker_inspector', lambda docker_bin='docker': [])
    return builds_dir


def _coord_card() -> dict:
    return {
        'name': 'ergo-min',
        'config': 'unused',
        'sparks': [],
        'resolved_values': {'SPARK_COUNT': '0', 'COORDINATOR_GPUS': '1', 'MODEL_ID': 'x/y'},
    }


# ---------------------------------------------------------------------------
# 1. Deterministic commit-scoped naming
# ---------------------------------------------------------------------------


def test_commit_scoped_naming_is_idempotent_bounded_and_collision_free():
    inst = lc.commit_scoped_instance('cg819', SHA_B)
    assert inst == 'cg819-166a2f86'
    assert lc.commit_scoped_instance(inst, SHA_B) == inst
    assert lc.commit_scoped_instance('cg819', SHA_C) == 'cg819-89631682'

    slot = lc.commit_scoped_slot('claude-ergo-req-819', SHA_B)
    assert slot == 'claude-ergo-req-819-166a2f86'
    assert lc.commit_scoped_slot(slot, SHA_B) == slot

    # Long bases with shared prefix stay within max_len and never collide.
    long_a = 'a' * 37 + 'one1'
    long_b = 'a' * 37 + 'two2'
    assert len(long_a) == 41 and len(long_b) == 41
    der_a = lc.commit_scoped_instance(long_a, SHA_B)
    der_b = lc.commit_scoped_instance(long_b, SHA_B)
    assert len(der_a) <= 41 and len(der_b) <= 41
    assert der_a != der_b
    assert der_a.endswith('-166a2f86') and der_b.endswith('-166a2f86')

    long_slot_a = 's' * 60 + 'one1'
    long_slot_b = 's' * 60 + 'two2'
    ds_a = lc.commit_scoped_slot(long_slot_a, SHA_B)
    ds_b = lc.commit_scoped_slot(long_slot_b, SHA_B)
    assert len(ds_a) <= 64 and len(ds_b) <= 64 and ds_a != ds_b

    # Dirty commit never aliases clean commit.
    assert lc.commit_tag(SHA_B) != lc.commit_tag(SHA_B + ' dirty')
    assert lc.source_checkout_name('card', SHA_B) == 'source-card-166a2f86a212'


# ---------------------------------------------------------------------------
# 2. Failure modes #16941 & #17085: same task building commit A then commit B
# ---------------------------------------------------------------------------


def test_same_task_new_commit_picks_fresh_source_and_reuses_idle_root(monkeypatch, tmp_path, capsys):
    """#16941 / #17085: legacy source-card holds OLD, task builds NEW -> fresh source-card-<new12>,
    reuses idle task WIP root in place, and re-running NEW reuses source-card-<new12> idempotently."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    rev_a = _init_git_repo(repo, message='commit-a')
    rev_b = _commit_in_repo(repo, 'commit-b')

    # Pre-populate legacy source-card at rev_a AND existing task-owned WIP root at rev_a.
    task = 'claude-ergo-req-819-build'
    legacy_src = builds_dir / task / 'source-card'
    subprocess.run(['git', '-C', str(repo), 'clone', '-q', str(repo), str(legacy_src)], check=True)
    subprocess.run(['git', '-C', str(legacy_src), 'checkout', '-q', '--detach', rev_a], check=True)
    _write_wip_root(
        builds_dir, tmp_path, task=task, instance='cg819', slot='claude-ergo-req-819',
        revision=rev_a, owner='claude', item_id=819,
    )

    executed_cmds: list[list[str]] = []
    build_envs: list[dict] = []

    def fake_run_build(cmd, *, env=None, cwd=None, timeout=None):
        executed_cmds.append(list(cmd))
        if env is not None:
            build_envs.append(dict(env))
        if any('wip-source-checkout.sh' in str(c) for c in cmd):
            dest = Path(cmd[-1])
            subprocess.run(['git', '-C', str(repo), 'clone', '-q', str(repo), str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '-q', '--detach', rev_b], check=True)
            (dest / 'run.sh').write_text('#!/bin/sh\n', encoding='utf-8')
        elif any(str(c).endswith('wip.sh') for c in cmd):
            # Simulate wip.sh sealing rev_b into the target slot.
            ws = Path(env['WIP_ROOT']) / 'slots' / cmd[cmd.index('--slot') + 1] / 'coordinator' / 'workspace'
            ws.mkdir(parents=True, exist_ok=True)
            (ws / '.cuteafd-source-revision').write_text(rev_b + '\n', encoding='utf-8')
        return 0

    monkeypatch.setattr(cards, 'run_build', fake_run_build)
    state1 = tmp_path / 'state1'
    state1.mkdir()
    arms1 = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms({'card': rev_b}, arms1, [_coord_card()], state1, task, False, 'auto', owner='claude', item_id=819)

    expected_src = builds_dir / task / f'source-card-{rev_b[:12]}'
    assert arms1['card']['instance'] == 'cg819'
    assert arms1['card']['slot'] == 'claude-ergo-req-819'
    assert arms1['card']['source'] == str(expected_src)
    assert arms1['card']['source_mode'] == 'checkout-commit'
    assert arms1['card']['build_resolution']['action'] == 'rebuild-in-place'
    assert build_envs[-1]['WIP_INSTANCE'] == 'cg819'
    assert build_envs[-1]['CUTEAFD_WIP_TASK'] == task
    # Legacy source-card was never touched or deleted.
    assert subprocess.check_output(['git', '-C', str(legacy_src), 'rev-parse', 'HEAD'], text=True).strip() == rev_a
    # resolve_launchers picks the commit-derived source checkout!
    cards.resolve_launchers(arms1, [], {'card': rev_b}, repo, state1, task, dry=False)
    assert arms1['card']['repo'] == str(expected_src)
    assert arms1['card']['repo_commit'] == rev_b

    # Re-running the EXACT same commit B reuses source-card-<rev_b[:12]> idempotently without re-checking out!
    executed_cmds.clear()
    state2 = tmp_path / 'state2'
    state2.mkdir()
    arms2 = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms({'card': rev_b}, arms2, [_coord_card()], state2, task, False, 'auto', owner='claude', item_id=819)
    assert arms2['card']['source'] == str(expected_src)
    assert arms2['card']['source_mode'] == 'reuse-commit'
    assert arms2['card']['build_resolution']['action'] == 'reuse-same-commit'
    assert not any('wip-source-checkout.sh' in ' '.join(map(str, c)) for c in executed_cmds)

    # Dirty target commit checkout still fails closed.
    (expected_src / 'f.txt').write_text('dirty edit\n', encoding='utf-8')
    with pytest.raises(ValueError, match=r'dirty.*not ' + rev_b):
        cards.resolve_build_source(task, 'card', rev_b, dry=False)


# ---------------------------------------------------------------------------
# 3. Failure modes #16949 & #17080: different --task for same owner+item vs foreign
# ---------------------------------------------------------------------------


def test_new_task_same_owner_and_item_derives_commit_slot_and_retires_old_idle_slot(monkeypatch, tmp_path, capsys):
    """#16949 / #17080: prior task T1 owns wip-cg819 for (claude, #819). New task T2 for (claude, #819)
    never edits T1's marker, derives cg819-<shaB8>:claude-ergo-req-819-<shaB8>, and once sealed
    retires old idle cg819 so cache_gc_multihost no longer pins it as recent/active."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path,
        task='claude-ergo-req-819-build', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    # Unrelated sibling arm in the SAME item (#819) must NEVER be retired.
    _write_wip_root(
        builds_dir, tmp_path,
        task='claude-ergo-req-819-base', instance='cg819base', slot='claude-ergo-req-819-base',
        revision=SHA_A, owner='claude', item_id=819,
    )

    # Before commit B builds: cache_gc_multihost protects cg819 as BOTH recent and active (item 819).
    now_ts = (tmp_path / 'wip-slots/cg819/claude-ergo-req-819.json').stat().st_mtime + 60.0
    _smap, recent_before, active_before, _items = mh._load_wip_slots_state(
        tmp_path, cutoff=now_ts - 3600.0, active_refs=[], coordinator_pins=[],
        now_ts=now_ts, active_item_ids={819},
    )
    assert 'cg819' in recent_before and 'cg819' in active_before

    def fake_run_build(cmd, *, env=None, cwd=None, timeout=None):
        if env and any(str(c).endswith('wip.sh') for c in cmd):
            inst = env['WIP_INSTANCE']
            slot = cmd[cmd.index('--slot') + 1]
            # Simulate wip.sh recording wip-slots for the new derived slot.
            payload = {
                'slot': slot, 'wip_instance': inst, 'owner': 'claude', 'item_id': 819,
                'task': env['CUTEAFD_WIP_TASK'],
                'requested_instance': env['CUTEAFD_WIP_REQUESTED_INSTANCE'],
                'requested_slot': env['CUTEAFD_WIP_REQUESTED_SLOT'],
            }
            inst_dir = tmp_path / 'wip-slots' / inst
            inst_dir.mkdir(parents=True, exist_ok=True)
            (inst_dir / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
            (tmp_path / 'wip-slots' / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
        return 0

    monkeypatch.setattr(cards, 'run_build', fake_run_build)

    old_mtime_before = (builds_dir / 'wip-cg819/.wip-card-owner.json').stat().st_mtime_ns
    state = tmp_path / 'state-t2'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms(
        {'card': SHA_B}, arms, [_coord_card()], state, 'claude-ergo-req-819-build2',
        False, 'auto', owner='claude', item_id=819,
    )

    assert arms['card']['instance'] == 'cg819-166a2f86'
    assert arms['card']['slot'] == 'claude-ergo-req-819-166a2f86'
    assert arms['card']['requested_instance'] == 'cg819'
    assert arms['card']['requested_slot'] == 'claude-ergo-req-819'
    assert arms['card']['build_resolution']['action'] == 'commit-derived-fresh'
    assert arms['card']['build_resolution']['redirected'] is True

    # Old task's marker and root files were NEVER modified (and mtime was NOT bumped!).
    assert json.loads((builds_dir / 'wip-cg819/.wip-card-owner.json').read_text()) == {
        'task': 'claude-ergo-req-819-build', 'instance': 'cg819',
    }
    assert (builds_dir / 'wip-cg819/.wip-card-owner.json').stat().st_mtime_ns == old_mtime_before

    # New root carries T2's owner marker and rich meta marker.
    new_root = builds_dir / 'wip-cg819-166a2f86'
    assert json.loads((new_root / '.wip-card-owner.json').read_text()) == {
        'task': 'claude-ergo-req-819-build2', 'instance': 'cg819-166a2f86',
    }
    new_meta = json.loads((new_root / '.wip-card-meta.json').read_text())
    assert new_meta['owner'] == 'claude' and new_meta['item_id'] == 819
    assert new_meta['requested_instance'] == 'cg819' and new_meta['requested_slot'] == 'claude-ergo-req-819'

    # Old idle slot registration was retired -> NO LONGER pinned by cache_gc_multihost!
    assert not (tmp_path / 'wip-slots/cg819/claude-ergo-req-819.json').exists()
    assert not (tmp_path / 'wip-slots/claude-ergo-req-819.json').exists()
    # Sibling arm's registration is untouched!
    assert (tmp_path / 'wip-slots/cg819base/claude-ergo-req-819-base.json').is_file()

    _smap, recent_after, active_after, _items = mh._load_wip_slots_state(
        tmp_path, cutoff=now_ts - 3600.0, active_refs=[], coordinator_pins=[],
        now_ts=now_ts, active_item_ids={819},
    )
    assert 'cg819' not in recent_after and 'cg819' not in active_after
    assert 'cg819-166a2f86' in recent_after and 'cg819-166a2f86' in active_after
    assert 'cg819base' in recent_after and 'cg819base' in active_after

    # Re-running T2 at commit B idempotently reuses cg819-166a2f86!
    arms_retry = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms(
        {'card': SHA_B}, arms_retry, [_coord_card()], state, 'claude-ergo-req-819-build2',
        False, 'auto', owner='claude', item_id=819,
    )
    assert arms_retry['card']['instance'] == 'cg819-166a2f86'
    assert arms_retry['card']['build_resolution']['action'] == 'commit-derived-reuse'

    # Subsequent commit C under T2 derives cg819-89631682 AND retires commit B's idle slot!
    arms_c = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms(
        {'card': SHA_C}, arms_c, [_coord_card()], state, 'claude-ergo-req-819-build2',
        False, 'auto', owner='claude', item_id=819,
    )
    assert arms_c['card']['instance'] == 'cg819-89631682'
    assert not (tmp_path / 'wip-slots/cg819-166a2f86/claude-ergo-req-819-166a2f86.json').exists()
    assert (tmp_path / 'wip-slots/cg819-89631682/claude-ergo-req-819-89631682.json').is_file()


def test_failed_build_does_not_retire_old_slot(monkeypatch, tmp_path):
    """If the new commit build fails, the old working slot stays registered and protected."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path,
        task='t1', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    monkeypatch.setattr(cards, 'run_build', lambda cmd, **kw: 1 if any(str(c).endswith('wip.sh') for c in cmd) else 0)
    state = tmp_path / 'state'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    with pytest.raises(ValueError, match='build failed: card'):
        cards.build_arms({'card': SHA_B}, arms, [_coord_card()], state, 't2', False, 'auto', owner='claude', item_id=819)
    assert (tmp_path / 'wip-slots/cg819/claude-ergo-req-819.json').is_file()


@pytest.mark.parametrize(
    ('caller_owner', 'caller_item', 'existing_owner', 'existing_item'),
    [
        ('codex', 819, 'claude', 819),     # different owner, same item
        ('claude', 900, 'claude', 819),    # same owner, different item
        (None, 819, 'claude', 819),        # missing caller owner
        ('claude', None, 'claude', 819),   # missing caller item
        ('claude', 819, None, 819),        # legacy unattributed owner
        ('claude', 819, 'claude', None),   # legacy unattributed item
    ],
)
def test_foreign_task_root_always_fails_closed(
    monkeypatch, tmp_path, caller_owner, caller_item, existing_owner, existing_item,
):
    """A different task's WIP root is NEVER touched or redirected unless BOTH owner and item_id match."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path,
        task='task-alpha', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner=existing_owner, item_id=existing_item,
    )
    state = tmp_path / 'state'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    with pytest.raises(ValueError, match='WIP root wip-cg819 is owned by task task-alpha'):
        cards.build_arms(
            {'card': SHA_B}, arms, [_coord_card()], state, 'task-beta',
            False, 'auto', owner=caller_owner, item_id=caller_item,
        )
    # Existing marker and slot registration remain 100% untouched.
    assert json.loads((builds_dir / 'wip-cg819/.wip-card-owner.json').read_text())['task'] == 'task-alpha'
    assert (tmp_path / 'wip-slots/cg819/claude-ergo-req-819.json').is_file()


def test_same_task_name_with_conflicting_owner_fails_closed(monkeypatch, tmp_path):
    """Even reusing the exact same --task string from a different owner fails closed."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path,
        task='shared-task', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    state = tmp_path / 'state'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    with pytest.raises(ValueError, match='different owner/item'):
        cards.build_arms(
            {'card': SHA_B}, arms, [_coord_card()], state, 'shared-task',
            False, 'auto', owner='codex', item_id=819,
        )


def test_remote_same_owner_foreign_root_redirects_while_foreign_owner_fails(monkeypatch, tmp_path):
    """When a remote Spark holds a prior task's root for the same (owner, item_id), build_arms
    redirects cleanly; a remote foreign owner still fails closed."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cards, 'run_build', lambda cmd, **kw: 0)
    contacted: list[tuple[str, str]] = []

    def fake_run(cmd, *a, **kw):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        script = cmd[2] if host == 'raptor' else cmd[4]
        contacted.append((host, script))
        if host == 'ostrich' and "wip-cg819'" in script:
            raise subprocess.CalledProcessError(
                1, cmd, stderr='AssertionError: foreign WIP owner task=old-task owner=claude item_id=819\n',
            )
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(cards, 'run', fake_run)
    spark_card = {
        'name': 'ergo-min',
        'config': 'unused',
        'sparks': ['ostrich', 'emu'],
        'resolved_values': {'SPARK_COUNT': '2', 'COORDINATOR_GPUS': '1', 'MODEL_ID': 'x/y'},
    }
    state = tmp_path / 'state-remote'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms({'card': SHA_B}, arms, [spark_card], state, 'new-task', False, 'auto', owner='claude', item_id=819)
    assert arms['card']['instance'] == 'cg819-166a2f86'
    assert arms['card']['slot'] == 'claude-ergo-req-819-166a2f86'

    # Now simulate a DIFFERENT owner on ostrich -> must fail closed!
    def fake_run_foreign(cmd, *a, **kw):
        host = 'raptor' if cmd[0] != 'ssh' else cmd[3]
        if host == 'ostrich':
            raise subprocess.CalledProcessError(
                1, cmd, stderr='AssertionError: foreign WIP owner task=other-task owner=codex item_id=819\n',
            )
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(cards, 'run', fake_run_foreign)
    arms2 = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    with pytest.raises(ValueError, match='ostrich: WIP root wip-cg819 is owned by task other-task'):
        cards.build_arms({'card': SHA_B}, arms2, [spark_card], state, 'new-task', False, 'auto', owner='claude', item_id=819)


# ---------------------------------------------------------------------------
# 4. Running containers & active build locks (NEVER touch active slots!)
# ---------------------------------------------------------------------------


def test_running_container_using_old_slot_is_never_touched_or_retired(monkeypatch, tmp_path):
    """A running serving container mounting wip-run/cg819/... prevents in-place reuse AND prevents
    retirement, redirecting the new commit to cg819-<shaB8>."""
    serving_container = {
        'name': 'cuteafd-coordinator-cg819-ergo-r1',
        'status': 'running',
        'running': True,
        'paused': False,
        'restarting': False,
        'cmd': ['cuteafd', 'serve-ergo'],
        'mounts': [str(tmp_path / 'wip-run/cg819/claude-ergo-req-819/serve-r1@abc/bin')],
        'top_cmds': None,
    }
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path, docker_containers=[serving_container])
    _write_wip_root(
        builds_dir, tmp_path,
        task='task-819', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    monkeypatch.setattr(cards, 'run_build', lambda cmd, **kw: 0)
    state = tmp_path / 'state-busy'
    state.mkdir()
    arms = {'card': {'instance': 'cg819', 'slot': 'claude-ergo-req-819'}}
    cards.build_arms({'card': SHA_B}, arms, [_coord_card()], state, 'task-819', False, 'auto', owner='claude', item_id=819)

    assert arms['card']['instance'] == 'cg819-166a2f86'
    assert arms['card']['slot'] == 'claude-ergo-req-819-166a2f86'
    assert arms['card']['build_resolution']['action'] == 'commit-derived-busy'
    assert arms['card']['superseded_from']['status'] == 'in-use-kept'
    assert 'cuteafd-coordinator-cg819-ergo-r1' in arms['card']['superseded_from']['reason']
    # Old slot registration and files were NEVER touched or unlinked!
    assert (tmp_path / 'wip-slots/cg819/claude-ergo-req-819.json').is_file()
    assert arms['card']['superseded_slots'][0]['status'] == 'in-use-kept'


def test_idle_vs_busy_wip_dev_container_and_broad_mounts_and_build_lock(tmp_path):
    """Idle sleep-infinity WIP container + broad builds mount are NOT busy; active cargo process,
    held .build.lock, or docker inspection failure ARE busy (fail-closed)."""
    builds_dir = tmp_path / 'builds'
    root = _write_wip_root(
        builds_dir, tmp_path,
        task='t1', instance='cg819', slot='s819', revision=SHA_A, owner='claude', item_id=819,
    )

    idle_dev = {
        'name': 'cuteafd-coordinator-wip-cg819',
        'status': 'running', 'running': True, 'paused': False, 'restarting': False,
        'cmd': ['sleep', 'infinity'], 'mounts': [str(root)], 'top_cmds': ['sleep infinity'],
    }
    broad_other = {
        'name': 'placement-collector',
        'status': 'running', 'running': True, 'paused': False, 'restarting': False,
        'cmd': ['sleep', 'infinity'], 'mounts': [str(builds_dir)], 'top_cmds': None,
    }
    assert lc.detect_active_usage(
        root, tmp_path, 'cg819', check_docker=True, docker_inspector=lambda: [idle_dev, broad_other],
    ) is None

    busy_dev = {**idle_dev, 'top_cmds': ['sleep infinity', 'cargo build --release']}
    reason = lc.detect_active_usage(
        root, tmp_path, 'cg819', check_docker=True, docker_inspector=lambda: [busy_dev],
    )
    assert reason and 'cargo build --release' in reason

    # Active flock on .build.lock marks root busy even with no containers.
    lock_file = root / '.build.lock'
    with lock_file.open('w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock_reason = lc.detect_active_usage(
                root, tmp_path, 'cg819', check_docker=True, docker_inspector=lambda: [],
            )
            assert lock_reason and '.build.lock' in lock_reason
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)

    # Docker failure fails closed as busy.
    def failing_docker():
        raise RuntimeError('docker daemon offline')

    fail_reason = lc.detect_active_usage(
        root, tmp_path, 'cg819', check_docker=True, docker_inspector=failing_docker,
    )
    assert fail_reason and 'docker inspection unavailable' in fail_reason


# ---------------------------------------------------------------------------
# 5. Dry-run visibility & read-only guarantees
# ---------------------------------------------------------------------------


def test_wip_cards_dry_run_prints_resolved_names_without_mutating_disk(monkeypatch, tmp_path, capsys):
    """--dry-run shows exact resolved source, WIP root, instance, slot, and supersession status
    without writing markers, checking out git trees, or retiring old slots."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path,
        task='t-old', instance='cq802base', slot='claude-q802base',
        revision=SHA_A, owner='claude', item_id=802,
    )
    state = tmp_path / 'dry-state'
    state.mkdir()
    arms = {'base': {'instance': 'cq802base', 'slot': 'claude-q802base'}}
    cards.build_arms(
        {'base': SHA_B}, arms, [_coord_card()], state, 't-new',
        True, 'auto', owner='claude', item_id=802,
    )
    out = capsys.readouterr().out
    assert 'action=commit-derived-fresh' in out
    assert 'instance=cq802base-166a2f86' in out
    assert 'slot=claude-q802base-166a2f86' in out
    assert f'root={builds_dir / "wip-cq802base-166a2f86"}' in out
    assert f'source={builds_dir / "t-new" / ("source-base-" + SHA_B[:12])}' in out
    assert '# build supersede base: cq802base:claude-q802base (task=t-old, status=eligible-for-cleanup)' in out
    assert '--slot claude-q802base-166a2f86' in out
    # Strictly read-only on builds/ and wip-slots/!
    assert not (builds_dir / 'wip-cq802base-166a2f86').exists()
    assert not (builds_dir / 't-new').exists()
    assert (tmp_path / 'wip-slots/cq802base/claude-q802base.json').is_file()


def test_cleanup_plan_matches_both_requested_and_derived_arm(monkeypatch, tmp_path):
    """wip-cards --cleanup accepts the user's original --arm even when build_arms derived a commit-scoped name."""
    state = tmp_path / 'cleanup-state'
    state.mkdir()
    plan = {
        'task': 't2',
        'arms': {
            'card': {
                'instance': 'cg819-166a2f86',
                'slot': 'claude-ergo-req-819-166a2f86',
                'requested_instance': 'cg819',
                'requested_slot': 'claude-ergo-req-819',
            },
        },
        'jobs': [],
    }
    (state / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    cleaned = []
    monkeypatch.setattr(cards, 'cleanup', lambda arms, task, dry, seed=None: cleaned.append((arms, task, dry)))
    monkeypatch.setattr(
        sys, 'argv',
        ['wip-cards.py', '--task', 't2', '--state', str(state), '--arm', 'card=cg819:claude-ergo-req-819', '--cleanup', '--dry-run'],
    )
    assert cards.main() == 0
    assert len(cleaned) == 1
    assert cleaned[0][0]['card']['instance'] == 'cg819-166a2f86'
    assert cleaned[0][0]['card']['slot'] == 'claude-ergo-req-819-166a2f86'


# ---------------------------------------------------------------------------
# 6. Failure mode #17009: wip.sh --from-slot clone destination handling
# ---------------------------------------------------------------------------


def test_resolve_clone_slot_reclones_idle_same_owner_redirects_busy_and_refuses_foreign(tmp_path):
    """#17009: wip.sh --from-slot reuses idle same-(owner,item) destination in place, redirects when
    a running serving container uses that slot, ignores sibling-slot containers, and fails closed
    on foreign slots."""
    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip-claude804'
    (state_dir / 'slots' / 'claude804' / 'coordinator').mkdir(parents=True)

    # 1. Fresh destination -> fresh-clone, allow_existing=False
    res_fresh = lc.resolve_clone_slot(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820', from_slot='claude804',
        revision=SHA_A, owner='claude', item_id=820, check_docker=True, docker_inspector=lambda: [],
    )
    assert res_fresh['slot'] == 'claude-ingress820'
    assert res_fresh['action'] == 'fresh-clone' and res_fresh['allow_existing'] is False

    # Create existing cloned slot owned by (claude, 820) at SHA_A.
    ws = state_dir / 'slots' / 'claude-ingress820' / 'coordinator' / 'workspace'
    ws.mkdir(parents=True)
    (ws / '.cuteafd-source-revision').write_text(SHA_A + '\n', encoding='utf-8')
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-ingress820', requested_slot='claude-ingress820',
        from_slot='claude804', revision=SHA_A, owner='claude', item_id=820,
    )

    # 2. Same owner+item, new commit SHA_B, idle (even while sibling slot claude804 IS serving!) -> reclone-in-place!
    sibling_container = {
        'name': 'cuteafd-coordinator-claude804-serve',
        'status': 'running', 'running': True, 'paused': False, 'restarting': False,
        'cmd': ['cuteafd', 'serve-ergo'],
        'mounts': [str(cache_root / 'wip-run/claude804/claude804/serve-r1@xyz/bin')],
        'top_cmds': None,
    }
    res_idle = lc.resolve_clone_slot(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820', from_slot='claude804',
        revision=SHA_B, owner='claude', item_id=820, check_docker=True, docker_inspector=lambda: [sibling_container],
    )
    assert res_idle['slot'] == 'claude-ingress820'
    assert res_idle['action'] == 'reclone-in-place'
    assert res_idle['allow_existing'] is True and res_idle['redirected'] is False

    # 3. Same owner+item, running container mounts wip-run/claude804/claude-ingress820 -> commit-derived slot!
    busy_container = {
        'name': 'cuteafd-coordinator-ing820-r1',
        'status': 'running', 'running': True, 'paused': False, 'restarting': False,
        'cmd': ['cuteafd', 'serve-ergo'],
        'mounts': [str(cache_root / 'wip-run/claude804/claude-ingress820/serve-ing820@abc/bin')],
        'top_cmds': None,
    }
    res_busy = lc.resolve_clone_slot(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820', from_slot='claude804',
        revision=SHA_B, owner='claude', item_id=820, check_docker=True, docker_inspector=lambda: [busy_container],
    )
    assert res_busy['slot'] == 'claude-ingress820-166a2f86'
    assert res_busy['action'] == 'commit-derived-busy'
    assert res_busy['allow_existing'] is False and res_busy['redirected'] is True

    # 4. Foreign owner or foreign item -> FAILS CLOSED with 'destination already exists'!
    with pytest.raises(lc.ForeignOwnerError, match='destination already exists'):
        lc.resolve_clone_slot(
            state_dir, cache_root, instance='claude804', slot='claude-ingress820', from_slot='claude804',
            revision=SHA_B, owner='codex', item_id=820, check_docker=True, docker_inspector=lambda: [],
        )
    with pytest.raises(lc.ForeignOwnerError, match='destination already exists'):
        lc.resolve_clone_slot(
            state_dir, cache_root, instance='claude804', slot='claude-ingress820', from_slot='claude804',
            revision=SHA_B, owner='claude', item_id=804, check_docker=True, docker_inspector=lambda: [],
        )


def test_wip_sh_dry_run_from_slot_shows_resolution_and_invokes_no_external_tools(tmp_path):
    """Real `./wip.sh --from-slot ... --dry-run`: shows resolved clone slot name, never invokes
    docker/ssh/rsync/nvidia-smi, redirects on held build lock, and refuses foreign slots."""
    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip-claude804'
    ws = state_dir / 'slots' / 'claude-ingress820' / 'coordinator' / 'workspace'
    ws.mkdir(parents=True)
    (ws / '.cuteafd-source-revision').write_text(SHA_A + '\n', encoding='utf-8')
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-ingress820', requested_slot='claude-ingress820',
        from_slot='claude804', revision=SHA_A, owner='claude', item_id=820,
    )

    cfg = tmp_path / 'build.config'
    cfg.write_text(
        'FAMILY=ergo\nMODEL_ID=wrldsuksgo2mars/Ergo-EXL3-K4-MC\n'
        'COORDINATOR_GPUS=1\nRTX_GPUS=1\nSPARK_COUNT=0\n',
        encoding='utf-8',
    )
    stub_bin = tmp_path / 'stub-bin'
    stub_bin.mkdir()
    marker = tmp_path / 'invoked.log'
    for tool in ('docker', 'ssh', 'rsync', 'nvidia-smi', 'peerswarm'):
        p = stub_bin / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >> "{marker}"\nexit 99\n', encoding='utf-8')
        p.chmod(0o755)

    base_env = {
        **os.environ,
        'PATH': f'{stub_bin}:{os.environ["PATH"]}',
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_INSTANCE': 'claude804',
        'WIP_ROOT': str(state_dir),
        'CUTEAFD_WIP_ERGO_AOT': 'ON',
        'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
        'CUTEAFD_WIP_SPARK_TP_ROLES': '',
    }

    # 1. Same owner+item, idle -> dry-run passes and reports reclone-in-place!
    res_ok = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--from-slot', 'claude804',
         '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert 'slot: claude-ingress820 (role coordinator; clone from claude804 -> reclone-in-place)' in res_ok.stdout
    assert not marker.exists(), f'--dry-run invoked external tool: {marker.read_text()}'

    # 2. Held .build.lock -> dry-run redirects to commit-derived slot and prints the derived name!
    lock_file = state_dir / '.build.lock'
    with lock_file.open('w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            res_busy = subprocess.run(
                ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--from-slot', 'claude804',
                 '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
                env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
                capture_output=True, text=True, timeout=30,
            )
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    assert res_busy.returncode == 0, res_busy.stderr
    assert 'slot: claude-ingress820-' in res_busy.stdout
    assert 'commit-derived-busy (from claude-ingress820;' in res_busy.stdout
    assert not marker.exists()

    # 3. Foreign owner -> dry-run fails closed with destination already exists!
    res_foreign = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--from-slot', 'claude804',
         '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'codex', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_foreign.returncode != 0
    assert 'destination already exists' in res_foreign.stderr
    assert not marker.exists()


def test_release_record_wip_slot_records_optional_lifecycle_fields(tmp_path):
    """release_record_wip_slot writes owner/task/revision/cloned_from/requested_* when provided
    and omits them cleanly when unset."""
    cache_root = tmp_path / 'caches'
    wt = tmp_path / 'wt'
    _init_git_repo(wt, message='wt-init')
    common = ROOT / 'scripts/lib/release-common.sh'

    # With lifecycle metadata
    env = {
        **os.environ,
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_INSTANCE': 'cg819-166a2f86',
        'PEERSWARM_PEER': 'claude',
        'PEERSWARM_ITEM_ID': '819',
        'CUTEAFD_WIP_TASK': 'claude-ergo-req-819-build2',
        'CUTEAFD_WIP_REVISION': SHA_B,
        'CUTEAFD_WIP_CLONED_FROM': 'claude804',
        'CUTEAFD_WIP_REQUESTED_INSTANCE': 'cg819',
        'CUTEAFD_WIP_REQUESTED_SLOT': 'claude-ergo-req-819',
    }
    subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; repo_root="$2"; release_record_wip_slot "$3"',
         'test', str(common), str(wt), 'claude-ergo-req-819-166a2f86'],
        check=True, env=env, capture_output=True, text=True,
    )
    rec = json.loads((cache_root / 'wip-slots/cg819-166a2f86/claude-ergo-req-819-166a2f86.json').read_text())
    assert rec['owner'] == 'claude'
    assert rec['item_id'] == 819
    assert rec['task'] == 'claude-ergo-req-819-build2'
    assert rec['revision'] == SHA_B
    assert rec['cloned_from'] == 'claude804'
    assert rec['requested_instance'] == 'cg819'
    assert rec['requested_slot'] == 'claude-ergo-req-819'

    # Without optional env vars -> preserves legacy minimal schema.
    env_min = {
        'PATH': os.environ['PATH'],
        'HOME': os.environ['HOME'],
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_INSTANCE': 'plain',
    }
    subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; repo_root="$2"; release_record_wip_slot "$3"',
         'test', str(common), str(wt), 'slot-plain'],
        check=True, env=env_min, capture_output=True, text=True,
    )
    rec_min = json.loads((cache_root / 'wip-slots/plain/slot-plain.json').read_text())
    for key in ('owner', 'task', 'revision', 'cloned_from', 'requested_instance', 'requested_slot', 'item_id'):
        assert key not in rec_min


def test_owner_marker_script_writes_meta_and_reports_owner_hint_on_foreign_mismatch(monkeypatch, tmp_path):
    """owner_marker_script writes both .wip-card-owner.json (legacy schema) and .wip-card-meta.json,
    and emits parseable owner/item_id hints on foreign-task mismatch."""
    builds_dir = tmp_path / 'builds'
    builds_dir.mkdir()
    root = builds_dir / 'wip-cg819'
    monkeypatch.setattr(
        cards.cuteafd_paths, 'builds_anchor',
        lambda p, *a, **kw: (builds_dir, Path(p).relative_to(builds_dir)),
    )
    script_t1 = cards.owner_marker_script(
        root, 'task-1', 'cg819', 'claude-ergo-req-819', SHA_A, local=True,
        owner='claude', item_id=819, requested_instance='cg819', requested_slot='claude-ergo-req-819',
    )
    subprocess.run([sys.executable, '-c', script_t1], check=True, capture_output=True, text=True)
    assert json.loads((root / '.wip-card-owner.json').read_text()) == {'task': 'task-1', 'instance': 'cg819'}
    meta = json.loads((root / '.wip-card-meta.json').read_text())
    assert meta['owner'] == 'claude' and meta['item_id'] == 819 and meta['revision'] == SHA_A

    # Foreign task fails with exact task + owner + item_id hint parseable by both helpers.
    script_t2 = cards.owner_marker_script(
        root, 'task-2', 'cg819', 'claude-ergo-req-819', SHA_B, local=True,
        owner='claude', item_id=819,
    )
    res = subprocess.run([sys.executable, '-c', script_t2], capture_output=True, text=True)
    assert res.returncode != 0
    assert cards._parse_foreign_owner_hint(res.stderr) == ('task-1', 'claude', 819)
    err = cards.inline_check_error(
        subprocess.CalledProcessError(res.returncode, ['python3'], stderr=res.stderr),
        'raptor', 'owner marker', 'cg819',
    )
    assert 'WIP root wip-cg819 is owned by task task-1;' in str(err)


def test_superseded_idle_slot_becomes_reclaimable_in_cache_gc_host_agent(monkeypatch, tmp_path):
    """End-to-end GC verification: retiring a superseded idle slot drops it from recent/active
    wip-slots so cache_gc_host_agent classifies the aged old root as reclaimable while keeping
    the new commit's root protected."""
    cache_root = tmp_path / 'caches'
    builds_dir = cache_root / 'builds'
    old_root = _write_wip_root(
        builds_dir, cache_root,
        task='t1', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    new_root = _write_wip_root(
        builds_dir, cache_root,
        task='t2', instance='cg819-166a2f86', slot='claude-ergo-req-819-166a2f86',
        revision=SHA_B, owner='claude', item_id=819,
        requested_instance='cg819', requested_slot='claude-ergo-req-819',
    )
    # Age old_root files beyond 2h cutoff (while wip-slots/cg819 JSON is still < 24h!).
    now_ts = (new_root / '.wip-card-owner.json').stat().st_mtime + 10.0
    old_ts = now_ts - 4 * 3600.0
    for p in [*old_root.rglob('*'), old_root]:
        os.utime(p, (old_ts, old_ts))

    def _scan_reclaimable_rels(*, surviving_mounts=()):
        smap, recent, active, slot_items = mh._load_wip_slots_state(
            cache_root, cutoff=now_ts - 2 * 3600.0, active_refs=[], coordinator_pins=[],
            now_ts=now_ts, active_item_ids={819},
        )
        reclaimable, kept, _placements, _warnings = ha._plan_host_filesystem(
            cache_root,
            now=now_ts,
            cutoff=now_ts - 2 * 3600.0,
            keep_newest_placements=0,
            no_placement_prune=True,
            open_pr_commits=None,
            pins=[],
            surviving_mounts=list(surviving_mounts),
            reclaimable_wip_mounts={},
            busy_paths={},
            held_inodes=set(),
            recent_wip_instances=recent,
            active_wip_instances=active,
            wip_slots_map=smap,
            active_refs=[],
            active_sparkinfer_revs=set(),
            current_pmul_shas={},
            wip_slot_item_ids=slot_items,
            active_item_ids={819},
        )
        reclaim = {c.rel for c in reclaimable}
        kept_map = {c.rel: list(c.reasons) for c in kept}
        return reclaim, kept_map

    # Before retirement: old root is KEPT by recent_wip_slot + active_wip_slot!
    reclaim_before, kept_before = _scan_reclaimable_rels()
    assert 'builds/wip-cg819' not in reclaim_before
    assert any('recent_wip_slot:cg819' in r for r in kept_before['builds/wip-cg819'])
    assert any('active_wip_slot:cg819' in r for r in kept_before['builds/wip-cg819'])

    # Retire superseded idle slot!
    retired = lc.retire_superseded_slots(
        builds_dir, cache_root,
        active_instance='cg819-166a2f86', active_slot='claude-ergo-req-819-166a2f86',
        requested_instance='cg819', requested_slot='claude-ergo-req-819',
        owner='claude', item_id=819,
        check_docker=True, docker_inspector=lambda: [],
    )
    assert retired == [{
        'instance': 'cg819',
        'slot': 'claude-ergo-req-819',
        'root': str(old_root),
        'task': 't1',
        'status': 'retired-eligible-for-gc',
    }]

    # After retirement: old root is RECLAIMABLE while new root stays KEPT!
    reclaim_after, kept_after = _scan_reclaimable_rels()
    assert 'builds/wip-cg819' in reclaim_after
    assert 'builds/wip-cg819-166a2f86' in kept_after

    # Even after retirement, if a running container mounts wip-cg819, cache_gc_host_agent STILL protects it!
    reclaim_mounted, kept_mounted = _scan_reclaimable_rels(
        surviving_mounts=[(old_root, 'cuteafd-coordinator-live-cg819', True)],
    )
    assert 'builds/wip-cg819' not in reclaim_mounted
    assert 'builds/wip-cg819' in kept_mounted


def test_enrich_slot_registration_backfills_older_wip_sh_records(tmp_path):
    """If an older historical commit's wip.sh wrote minimal wip-slots JSON without owner/requested_*,
    enrich_slot_registration backfills them while preserving workdir/branch."""
    cache_root = tmp_path / 'caches'
    inst_dir = cache_root / 'wip-slots' / 'cg819-166a2f86'
    inst_dir.mkdir(parents=True)
    minimal = {
        'slot': 'claude-ergo-req-819-166a2f86',
        'wip_instance': 'cg819-166a2f86',
        'workdir': '/tmp/src',
        'branch': 'work/claude/ergo-819',
    }
    (inst_dir / 'claude-ergo-req-819-166a2f86.json').write_text(json.dumps(minimal), encoding='utf-8')
    (cache_root / 'wip-slots' / 'claude-ergo-req-819-166a2f86.json').write_text(json.dumps(minimal), encoding='utf-8')

    lc.enrich_slot_registration(
        cache_root,
        instance='cg819-166a2f86',
        slot='claude-ergo-req-819-166a2f86',
        owner='claude',
        item_id=819,
        task='t2',
        revision=SHA_B,
        requested_instance='cg819',
        requested_slot='claude-ergo-req-819',
    )
    enriched = json.loads((inst_dir / 'claude-ergo-req-819-166a2f86.json').read_text(encoding='utf-8'))
    assert enriched['workdir'] == '/tmp/src'
    assert enriched['branch'] == 'work/claude/ergo-819'
    assert enriched['owner'] == 'claude'
    assert enriched['item_id'] == 819
    assert enriched['requested_instance'] == 'cg819'
    assert enriched['requested_slot'] == 'claude-ergo-req-819'
