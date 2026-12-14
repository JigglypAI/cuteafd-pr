#!/usr/bin/env python3
"""Commit-aware immutable WIP build source, root, and slot lifecycle helpers.

Shared by scripts/bench/wip-cards.py and wip.sh so both enforce identical
fail-closed ownership, per-commit slot immutability, opt-in deterministic
commit-derived naming (--auto-name), and safe superseded-slot provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Mapping

NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\Z')
SLOT_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
SHA40_RE = re.compile(r'[0-9a-f]{40}\Z')

INSTANCE_MAX_LEN = 41
SLOT_MAX_LEN = 64
COMMIT_SUFFIX_LEN = 8
SOURCE_COMMIT_SUFFIX_LEN = 12


class WipLifecycleError(ValueError):
    """Base fail-closed error for WIP slot/root lifecycle checks."""


class ForeignOwnerError(WipLifecycleError):
    """Raised when an existing WIP root or slot belongs to another owner/item or is unattributed."""


class SlotCollisionError(WipLifecycleError):
    """Raised when an existing WIP root/slot cannot be overwritten without opt-in --auto-name (or at all)."""


def parse_positive_item_id(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip().lstrip('#')
    if text.isascii() and text.isdigit():
        val = int(text)
        if val > 0:
            return val
    return None


def normalize_owner(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    return raw.strip() or None


def normalize_revision(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return None if (not text or text == 'unknown') else text


def is_clean_revision(raw: Any) -> bool:
    norm = normalize_revision(raw)
    return bool(norm and not norm.endswith(' dirty'))


def commit_tag(revision: str, length: int = COMMIT_SUFFIX_LEN) -> str:
    """Short lowercase hex tag from a clean 40-char SHA, or sha256 fallback for dirty/non-SHA text."""
    text = str(revision or '').strip()
    lower = text.lower()
    if SHA40_RE.fullmatch(lower):
        return lower[:length]
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]


def commit_scoped_name(base: str, revision: str, *, max_len: int, suffix_len: int = COMMIT_SUFFIX_LEN) -> str:
    """Deterministically derive a commit-scoped instance or slot name within `max_len`."""
    if not NAME_RE.fullmatch(base):
        raise ValueError(f'invalid base name: {base!r}')
    suffix = '-' + commit_tag(revision, suffix_len)
    if base.endswith(suffix) and len(base) <= max_len:
        return base
    if len(base) + len(suffix) <= max_len:
        return base + suffix
    tail = f'-{hashlib.sha256(base.encode("utf-8")).hexdigest()[:4]}{suffix}'
    prefix_budget = max_len - len(tail)
    if prefix_budget < 1:
        raise ValueError(f'max_len {max_len} too small for commit-scoped name')
    prefix = base[:prefix_budget].rstrip('._-') or base[:prefix_budget]
    result = prefix + tail
    if len(result) > max_len or not NAME_RE.fullmatch(result):
        raise ValueError(f'derived name {result!r} violates constraints')
    return result


def commit_scoped_instance(instance: str, revision: str) -> str:
    return commit_scoped_name(instance, revision, max_len=INSTANCE_MAX_LEN)


def commit_scoped_slot(slot: str, revision: str) -> str:
    return commit_scoped_name(slot, revision, max_len=SLOT_MAX_LEN)


def source_checkout_name(arm_name: str, revision: str) -> str:
    if not NAME_RE.fullmatch(arm_name):
        raise ValueError(f'invalid arm name: {arm_name!r}')
    return f'source-{arm_name}-{commit_tag(revision, SOURCE_COMMIT_SUFFIX_LEN)}'


def resolve_owner_and_item(
    *, owner: str | None = None, item_id: Any = None, env: Mapping[str, str] | None = None,
) -> tuple[str | None, int | None]:
    """Resolve current actor `(owner, item_id)` strictly from explicit args or PeerSwarm env."""
    source_env = os.environ if env is None else env
    resolved_owner = normalize_owner(owner) or normalize_owner(source_env.get('PEERSWARM_PEER'))
    resolved_item = (
        parse_positive_item_id(item_id)
        or parse_positive_item_id(source_env.get('PEERSWARM_ITEM_ID'))
        or parse_positive_item_id(source_env.get('PEERSWARM_ITEM'))
    )
    return resolved_owner, resolved_item


def _inside_no_symlink(path: Path, base: Path) -> bool:
    try:
        rel = path.relative_to(base)
    except ValueError:
        return False
    if not rel.parts or '..' in rel.parts:
        return False
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    return True


def read_json_no_symlink(path: Path, *, base: Path | None = None) -> dict[str, Any] | None:
    if base is not None and not _inside_no_symlink(path, base):
        raise WipLifecycleError(f'refusing path outside {base} or through symlink: {path}')
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise WipLifecycleError(f'cannot stat {path}: {error}') from error
    if stat.S_ISLNK(st.st_mode):
        raise WipLifecycleError(f'refusing symlink metadata file: {path}')
    if not stat.S_ISREG(st.st_mode):
        raise WipLifecycleError(f'refusing non-regular metadata file: {path}')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise WipLifecycleError(f'unreadable or malformed metadata {path}: {error}') from error
    if not isinstance(data, dict):
        raise WipLifecycleError(f'metadata root must be a JSON object: {path}')
    return data


def write_json_atomic(
    path: Path, payload: Mapping[str, Any], *, base: Path | None = None,
    preserve_times_ns: tuple[int, int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if base is not None and not _inside_no_symlink(path, base):
        raise WipLifecycleError(f'refusing to write outside {base} or through symlink: {path}')
    if path.is_symlink():
        raise WipLifecycleError(f'refusing to overwrite symlink: {path}')
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        if preserve_times_ns is not None:
            os.utime(tmp_name, ns=preserve_times_ns)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _read_text_regular(path: Path, *, base: Path) -> str | None:
    if not _inside_no_symlink(path, base):
        return None
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            return None
        return path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeDecodeError):
        return None


def _reconcile_attribution(records: list[dict[str, Any] | None]) -> tuple[str | None, int | None, str | None, bool]:
    owners: set[str] = set()
    items: set[int] = set()
    tasks: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if o := normalize_owner(rec.get('owner')):
            owners.add(o)
        if (i := parse_positive_item_id(rec.get('item_id'))) is not None:
            items.add(i)
        if t := normalize_owner(rec.get('task')):
            tasks.add(t)
    return (
        next(iter(owners)) if len(owners) == 1 else None,
        next(iter(items)) if len(items) == 1 else None,
        next(iter(tasks)) if len(tasks) == 1 else None,
        len(owners) > 1 or len(items) > 1,
    )


def _wip_slot_record_paths(cache_root: Path, instance: str, slot: str) -> list[Path]:
    slots_dir = cache_root / 'wip-slots'
    primary = slots_dir / instance / f'{slot}.json' if instance else slots_dir / f'{slot}.json'
    legacy = slots_dir / f'{slot}.json'
    return [primary] if primary == legacy else [primary, legacy]


def read_ownership(
    root: Path, cache_root: Path, instance: str, slot: str, *, slot_only: bool = False,
) -> dict[str, Any]:
    """Inspect WIP root/slot ownership, seal presence, and sealed revision (read-only)."""
    info: dict[str, Any] = {
        'root_exists': False, 'root_nonempty': False, 'slot_exists': False, 'has_sealed_role': False,
        'marker_task': None, 'marker_instance': None, 'owner': None, 'item_id': None, 'slot_task': None,
        'sealed_revision': None, 'sealed_revisions_conflict': False, 'meta_revision': None,
        'sealed_build_key': None, 'sealed_role_build_keys': {}, 'meta_base_build_key': None,
        'cloned_from': None, 'conflict': False,
    }
    try:
        st = os.lstat(root)
    except FileNotFoundError:
        return info
    if stat.S_ISLNK(st.st_mode):
        raise WipLifecycleError(f'refusing symlink WIP root: {root}')
    if not stat.S_ISDIR(st.st_mode):
        raise WipLifecycleError(f'WIP root is not a directory: {root}')
    info['root_exists'] = True
    try:
        info['root_nonempty'] = any(root.iterdir())
    except OSError as error:
        raise WipLifecycleError(f'cannot list WIP root {root}: {error}') from error

    slot_path = root / 'slots' / slot
    try:
        sst = os.lstat(slot_path)
    except FileNotFoundError:
        sst = None
    if sst is not None:
        if stat.S_ISLNK(sst.st_mode):
            raise WipLifecycleError(f'refusing symlink slot path: {slot_path}')
        info['slot_exists'] = True
    if slot_only and not info['slot_exists']:
        return info

    if not slot_only:
        owner_marker = read_json_no_symlink(root / '.wip-card-owner.json', base=root)
        if owner_marker is not None:
            info['marker_task'] = normalize_owner(owner_marker.get('task'))
            info['marker_instance'] = normalize_owner(owner_marker.get('instance'))

    meta_marker = read_json_no_symlink(root / '.wip-card-meta.json', base=root)
    if slot_only and meta_marker is not None and meta_marker.get('slot') != slot:
        meta_marker = None
    slot_owner_meta = read_json_no_symlink(root / 'slot-owners' / f'{slot}.meta.json', base=root)
    wip_slot_rec = None
    slots_dir = cache_root / 'wip-slots'
    if slots_dir.is_dir() and not slots_dir.is_symlink():
        for rec_path in _wip_slot_record_paths(cache_root, instance, slot):
            rec = read_json_no_symlink(rec_path, base=slots_dir)
            if rec is not None and rec.get('wip_instance') == instance and rec.get('slot') == slot:
                wip_slot_rec = rec
                break

    owner, item_id, slot_task, conflict = _reconcile_attribution([meta_marker, slot_owner_meta, wip_slot_rec])
    info.update(owner=owner, item_id=item_id, slot_task=slot_task or info['marker_task'], conflict=conflict)
    for rec in (slot_owner_meta, meta_marker, wip_slot_rec):
        if isinstance(rec, dict) and not info['meta_revision']:
            info['meta_revision'] = normalize_revision(rec.get('revision'))
    if isinstance(slot_owner_meta, dict):
        info['meta_base_build_key'] = (
            normalize_owner(slot_owner_meta.get('base_build_key'))
            or normalize_owner(slot_owner_meta.get('build_key'))
        )

    sealed_revs: set[str] = set()
    role_build_keys: dict[str, str] = {}
    for role in ('coordinator', 'spark-expert'):
        role_dir = slot_path / role
        meta_path = role_dir / 'META.json'
        if meta_path.exists():
            info['has_sealed_role'] = True
            try:
                role_meta = read_json_no_symlink(meta_path, base=root)
            except WipLifecycleError:
                role_meta = None
            if isinstance(role_meta, dict):
                if role_meta.get('cloned_from') and not info['cloned_from']:
                    info['cloned_from'] = str(role_meta['cloned_from'])
                if bk := normalize_owner(role_meta.get('build_key')):
                    role_build_keys[role] = bk
        if rev := normalize_revision(_read_text_regular(role_dir / 'workspace' / '.cuteafd-source-revision', base=root)):
            sealed_revs.add(rev)
    info['sealed_role_build_keys'] = role_build_keys
    if 'coordinator' in role_build_keys:
        info['sealed_build_key'] = role_build_keys['coordinator']
    elif len(set(role_build_keys.values())) == 1:
        info['sealed_build_key'] = next(iter(role_build_keys.values()))
    if len(sealed_revs) > 1:
        info['sealed_revisions_conflict'] = True
    elif len(sealed_revs) == 1:
        info['sealed_revision'] = next(iter(sealed_revs))
    return info


def same_owner_and_item(existing: Mapping[str, Any], owner: str | None, item_id: int | None) -> bool:
    return bool(
        not existing.get('conflict') and owner and item_id is not None
        and existing.get('owner') == owner and existing.get('item_id') == item_id
    )


def _same_slot_owner(info: Mapping[str, Any], owner: str | None, item_id: int | None, task: str | None) -> bool:
    if info['conflict']:
        return False
    rec_owner = info['owner']
    rec_item = info['item_id']
    rec_task = info['slot_task']
    # Refuse whenever a recorded owner or item disagrees with the caller (including
    # an unattributed caller targeting a peer- or item-owned slot).
    if rec_owner is not None and rec_owner != owner:
        return False
    if rec_item is not None and rec_item != item_id:
        return False
    # Exact same (owner, item_id), or same owner when slot has no recorded item.
    if rec_owner is not None:
        return True
    # Legacy slot with no recorded owner but matching recorded item_id.
    if rec_item is not None:
        return True
    # Same explicit task attribution (wip-cards).
    if task and rec_task == task:
        return True
    if rec_task is not None:
        return False
    # No owner/item on either side (e.g. manual ./wip.sh without PeerSwarm env).
    return owner is None and item_id is None


def _owner_summary(info: Mapping[str, Any]) -> str:
    parts = [
        f"owner={info['owner']}" if info.get('owner') else '',
        f"item=#{info['item_id']}" if info.get('item_id') is not None else '',
        f"task={info['slot_task']}" if info.get('slot_task') else '',
    ]
    return ', '.join(p for p in parts if p) or 'unattributed/legacy (no owner metadata)'


def _build_res(
    instance: str, slot: str, req_instance: str, req_slot: str, root: Path, action: str,
    *, redirected: bool = False, auto_named: bool = False, reason: str | None = None,
    superseded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        'instance': instance, 'slot': slot, 'requested_instance': req_instance, 'requested_slot': req_slot,
        'root': root, 'action': action, 'redirected': redirected, 'auto_named': auto_named,
        'reason': reason, 'superseded': superseded,
    }


def _slot_res(
    slot: str, req_slot: str, action: str, *, redirected: bool = False, auto_named: bool = False,
    reason: str | None = None, existing_revision: str | None = None, target_revision: str | None = None,
) -> dict[str, Any]:
    return {
        'slot': slot, 'requested_slot': req_slot, 'action': action, 'redirected': redirected,
        'auto_named': auto_named, 'reason': reason, 'existing_revision': existing_revision,
        'target_revision': target_revision,
    }


def _derive_build_names(
    builds_dir: Path, cache_root: Path, task: str, instance: str, slot: str,
    revision: str, owner: str | None, item_id: int | None,
) -> tuple[str, str]:
    new_inst = commit_scoped_instance(instance, revision)
    new_slot = commit_scoped_slot(slot, revision)
    if new_inst == instance:
        return commit_scoped_instance(instance, f'{revision}:{task}'), commit_scoped_slot(slot, f'{revision}:{task}')
    probe = read_ownership(builds_dir / f'wip-{new_inst}', cache_root, new_inst, new_slot, slot_only=False)
    if (
        probe['root_exists'] and probe['marker_task'] is not None
        and probe['marker_task'] != task and same_owner_and_item(probe, owner, item_id)
    ):
        return commit_scoped_instance(instance, f'{revision}:{task}'), commit_scoped_slot(slot, f'{revision}:{task}')
    return new_inst, new_slot


def validate_derived_build_target(
    builds_dir: Path, cache_root: Path, task: str, new_inst: str, new_slot: str,
    revision: str, owner: str | None, item_id: int | None, existing_arm_instances: set[str],
) -> tuple[Path, str]:
    if new_inst in existing_arm_instances:
        raise WipLifecycleError(f'derived WIP instance {new_inst} collides with another arm in this run')
    new_root = builds_dir / f'wip-{new_inst}'
    info = read_ownership(new_root, cache_root, new_inst, new_slot, slot_only=False)
    if not info['root_exists'] or (info['marker_task'] is None and not info['root_nonempty']):
        return new_root, 'commit-derived-fresh'
    if info['marker_task'] != task or info['marker_instance'] != new_inst:
        foreign = info['marker_task'] or '(unowned)'
        raise ForeignOwnerError(
            f"raptor: WIP root wip-{new_inst} is owned by task {foreign} ({_owner_summary(info)}); "
            "use a fresh instance name (--instance or the kit's instance setting); "
            "do not edit or remove another task's marker"
        )
    if info['conflict'] or (owner and info['owner'] and info['owner'] != owner) or (
        item_id is not None and info['item_id'] is not None and info['item_id'] != item_id
    ):
        raise ForeignOwnerError(f'raptor: WIP root wip-{new_inst} has conflicting owner/item metadata; refusing to reuse')
    if info['sealed_revisions_conflict']:
        raise SlotCollisionError(f'raptor: derived WIP root wip-{new_inst} has conflicting sealed revisions across roles')
    if info['has_sealed_role']:
        if info['sealed_revision'] == revision:
            return new_root, 'commit-derived-reuse'
        raise SlotCollisionError(
            f"raptor: derived WIP root wip-{new_inst} is already sealed at {(info['sealed_revision'] or '<unknown>')[:12]}, "
            f'not {revision[:12]}; sealed slots are immutable per commit'
        )
    return new_root, 'commit-derived-reuse'


def _derive_or_fail_build(
    builds_dir: Path, cache_root: Path, task: str, instance: str, slot: str, root: Path,
    revision: str, existing_rev: str | None, superseded_task: str | None, reason: str,
    *, owner: str | None, item_id: int | None, auto_name: bool, other_instances: set[str],
) -> dict[str, Any]:
    new_inst, new_slot = _derive_build_names(builds_dir, cache_root, task, instance, slot, revision, owner, item_id)
    if not auto_name:
        raise SlotCollisionError(
            f'raptor: WIP root wip-{instance} ({slot}) already exists ({reason}); '
            f'sealed/existing slots are immutable per commit. '
            f'Pass --auto-name to derive {new_inst}:{new_slot}, or select that instance:slot explicitly'
        )
    if new_inst == instance:
        raise SlotCollisionError(
            f'raptor: WIP root wip-{instance} already exists ({reason}); cannot derive a distinct instance name'
        )
    new_root, derived_action = validate_derived_build_target(
        builds_dir, cache_root, task, new_inst, new_slot, revision, owner, item_id, other_instances,
    )
    return _build_res(
        new_inst, new_slot, instance, slot, new_root, derived_action,
        redirected=True, auto_named=True, reason=reason,
        superseded={'instance': instance, 'slot': slot, 'root': str(root), 'task': superseded_task, 'revision': existing_rev},
    )


def resolve_build_target(
    builds_dir: Path, cache_root: Path, task: str, instance: str, slot: str, revision: str,
    *, owner: str | None = None, item_id: int | None = None, auto_name: bool = False,
    existing_arm_instances: set[str] | None = None,
) -> dict[str, Any]:
    """Resolve immutable `(instance, slot, root)` target for `wip-cards.py --build`."""
    other_instances = set(existing_arm_instances or ())
    root = builds_dir / f'wip-{instance}'
    info = read_ownership(root, cache_root, instance, slot, slot_only=False)
    if not info['root_exists'] or (info['marker_task'] is None and not info['root_nonempty']):
        return _build_res(instance, slot, instance, slot, root, 'fresh')

    existing_rev = info['sealed_revision'] or info['meta_revision']

    # Same task & instance own this root.
    if info['marker_task'] == task and info['marker_instance'] == instance:
        if info['conflict'] or (owner and info['owner'] and info['owner'] != owner) or (
            item_id is not None and info['item_id'] is not None and info['item_id'] != item_id
        ):
            raise ForeignOwnerError(
                f"raptor: WIP root wip-{instance} is owned by task {info['marker_task']} "
                f"({_owner_summary(info)}; different owner/item); use a fresh instance name; "
                "do not edit or remove another task's marker"
            )
        if info['sealed_revisions_conflict']:
            raise SlotCollisionError(f'raptor: WIP root wip-{instance} has conflicting sealed revisions across roles; refusing to reuse')
        if info['has_sealed_role']:
            if info['sealed_revision'] == revision:
                return _build_res(instance, slot, instance, slot, root, 'reuse-same-commit')
            if info['sealed_revision'] is None:
                raise SlotCollisionError(
                    f'raptor: WIP root wip-{instance} holds a sealed slot without a readable '
                    f'.cuteafd-source-revision; refusing to overwrite for {revision[:12]}'
                )
            reason = f"sealed at {info['sealed_revision'][:12]}, not {revision[:12]}"
        else:
            # Unsealed WIP root (e.g. failed compile at an earlier commit): safe to reuse.
            return _build_res(instance, slot, instance, slot, root, 'reuse-unsealed')
        return _derive_or_fail_build(
            builds_dir, cache_root, task, instance, slot, root, revision, existing_rev, task, reason,
            owner=owner, item_id=item_id, auto_name=auto_name, other_instances=other_instances,
        )

    # Prior task or unmarked non-empty root belonging to the same `(owner, item_id)`.
    if same_owner_and_item(info, owner, item_id):
        if info['marker_task'] is None and not info['sealed_revisions_conflict'] and existing_rev == revision:
            return _build_res(instance, slot, instance, slot, root, 'adopt-or-refuse')
        prior_label = f"prior task {info['marker_task']}" if info['marker_task'] is not None else 'existing unmarked root'
        rev_note = f' at {existing_rev[:12]}' if existing_rev else ''
        return _derive_or_fail_build(
            builds_dir, cache_root, task, instance, slot, root, revision, existing_rev,
            info['marker_task'] or info['slot_task'], f'{prior_label}{rev_note} (same owner/item)',
            owner=owner, item_id=item_id, auto_name=auto_name, other_instances=other_instances,
        )

    # Foreign owner, different item, or unattributed legacy root -> ALWAYS fail closed.
    if info['marker_task'] is not None:
        raise ForeignOwnerError(
            f"raptor: WIP root wip-{instance} is owned by task {info['marker_task']} ({_owner_summary(info)}); "
            "use a fresh instance name (--instance or the kit's instance setting); do not edit or remove another task's marker"
        )
    has_foreign = bool(
        info['conflict']
        or (info['owner'] and info['owner'] != owner)
        or (info['item_id'] is not None and info['item_id'] != item_id)
    )
    if has_foreign or (existing_rev and existing_rev != revision):
        rev_note = f' at {existing_rev[:12]}' if existing_rev else ''
        raise ForeignOwnerError(
            f'raptor: WIP root wip-{instance} already exists{rev_note} ({_owner_summary(info)}); '
            'refusing to reuse or auto-rename a foreign or unattributed root'
        )
    return _build_res(instance, slot, instance, slot, root, 'adopt-or-refuse')


def resolve_slot_target(
    state_dir: Path, cache_root: Path, *, instance: str, slot: str, revision: str | None,
    from_slot: str | None = None, owner: str | None = None, item_id: int | None = None,
    task: str | None = None, auto_name: bool = False, recreate: bool = False,
    build_key: str | None = None, base_build_key: str | None = None, role: str | None = None,
) -> dict[str, Any]:
    """Resolve immutable slot target for `wip.sh` (identical in `--dry-run` and live mode)."""
    if not SLOT_RE.fullmatch(slot):
        raise ValueError(f'invalid WIP slot name: {slot!r}')
    if from_slot and not SLOT_RE.fullmatch(from_slot):
        raise ValueError(f'invalid source WIP slot name: {from_slot!r}')
    norm_rev = normalize_revision(revision)
    norm_build_key = normalize_owner(build_key)
    norm_base_build_key = normalize_owner(base_build_key)
    norm_role = normalize_owner(role)
    slot_path = state_dir / 'slots' / slot
    if not slot_path.exists() and not slot_path.is_symlink():
        return _slot_res(slot, slot, 'fresh-clone' if from_slot else 'fresh', target_revision=norm_rev)
    if slot_path.is_symlink():
        raise ForeignOwnerError(f'destination already exists (symlink): {slot_path}')

    info = read_ownership(state_dir, cache_root, instance, slot, slot_only=True)
    if not _same_slot_owner(info, owner, item_id, task):
        raise ForeignOwnerError(
            f'destination slot already exists: {slot_path} ({_owner_summary(info)}); '
            'refusing to reuse or auto-rename a foreign or unattributed/legacy slot'
        )

    existing_rev = info['sealed_revision'] or info['meta_revision']
    existing_desc = existing_rev[:12] if existing_rev else '<unknown>'
    target_desc = norm_rev[:12] if norm_rev else '<unknown>'

    if recreate and not from_slot:
        return _slot_res(slot, slot, 'recreate', existing_revision=existing_rev, target_revision=norm_rev)

    def _clean_build_key_diff(slot_info: Mapping[str, Any]) -> str | None:
        if not is_clean_revision(norm_rev):
            return None
        role_keys = slot_info.get('sealed_role_build_keys') or {}
        existing_bk = role_keys.get(norm_role) if (norm_role and norm_role in role_keys) else slot_info.get('sealed_build_key')
        if norm_build_key and existing_bk and existing_bk != norm_build_key:
            return f'build_key {existing_bk[:12]}, not {norm_build_key[:12]}'
        existing_base_bk = slot_info.get('meta_base_build_key')
        if norm_base_build_key and existing_base_bk and existing_base_bk != norm_base_build_key:
            return f'build options key {existing_base_bk[:12]}, not {norm_base_build_key[:12]}'
        return None

    derive_key = norm_rev
    if not from_slot:
        if info['sealed_revisions_conflict']:
            raise SlotCollisionError(f'destination slot {slot_path} has conflicting sealed revisions across roles; refusing to reuse')
        if info['has_sealed_role']:
            if norm_rev is None:
                raise SlotCollisionError(f'destination slot {slot_path} is sealed at {existing_desc}, but target checkout revision is unknown')
            if info['sealed_revision'] is None:
                raise SlotCollisionError(f'destination slot {slot_path} is sealed without a readable .cuteafd-source-revision; refusing to overwrite for {target_desc}')
            if info['sealed_revision'] == norm_rev:
                bk_diff = _clean_build_key_diff(info)
                if bk_diff is None:
                    return _slot_res(slot, slot, 'reuse-same-commit', existing_revision=info['sealed_revision'], target_revision=norm_rev)
                reason = f'sealed at {existing_desc} with different {bk_diff}'
                derive_key = f'{norm_rev}:{norm_build_key or norm_base_build_key}'
            else:
                reason = f'sealed at {existing_desc}, not {target_desc}'
        else:
            # Unsealed slot (e.g. failed compile at an earlier commit): safe to reuse for same owner.
            return _slot_res(slot, slot, 'reuse-unsealed', existing_revision=info['meta_revision'], target_revision=norm_rev)
    else:
        if norm_rev is None:
            raise SlotCollisionError(
                f'destination already exists: {slot_path} (at {existing_desc}); '
                '--from-slot only clones into a fresh slot and target checkout revision is unknown'
            )
        if existing_rev == norm_rev:
            raise SlotCollisionError(
                f'destination slot already holds this commit ({existing_desc}): {slot_path}; '
                '--from-slot only clones into a fresh slot. Drop --from-slot to reuse this slot, '
                'or choose a fresh --slot name'
            )
        reason = f'existing clone destination at {existing_desc}; target is {target_desc}'

    new_slot = commit_scoped_slot(slot, derive_key)
    if not auto_name:
        can_hint = new_slot != slot and new_slot != from_slot and not (from_slot and (state_dir / 'slots' / new_slot).exists())
        hint = f'Pass --auto-name to derive --slot {new_slot}, or pass --slot {new_slot} explicitly' if can_hint else 'Choose a fresh --slot name'
        raise SlotCollisionError(f'destination already exists: {slot_path} ({reason}); sealed/existing slots are immutable. {hint}')
    if new_slot == slot or (from_slot and new_slot == from_slot):
        raise SlotCollisionError(f'destination already exists: {slot_path} ({reason}); cannot derive a distinct commit-scoped slot name')

    new_slot_path = state_dir / 'slots' / new_slot
    if new_slot_path.is_symlink():
        raise ForeignOwnerError(f'destination already exists (symlink): {new_slot_path}')
    if new_slot_path.exists():
        if from_slot:
            new_info = read_ownership(state_dir, cache_root, instance, new_slot, slot_only=True)
            new_rev = new_info['sealed_revision'] or new_info['meta_revision']
            if new_rev == norm_rev:
                raise SlotCollisionError(
                    f'derived clone destination already exists and already holds this commit ({target_desc}): {new_slot_path}; '
                    f'--from-slot only clones into a fresh slot. Drop --from-slot to reuse this slot (pass --slot {new_slot}), '
                    'or choose a fresh --slot name'
                )
            raise SlotCollisionError(
                f'derived clone destination already exists: {new_slot_path}; '
                '--from-slot only clones into a fresh slot; choose a fresh --slot or omit --from-slot'
            )
        new_info = read_ownership(state_dir, cache_root, instance, new_slot, slot_only=True)
        if not _same_slot_owner(new_info, owner, item_id, task):
            raise ForeignOwnerError(f'derived slot already exists: {new_slot_path} ({_owner_summary(new_info)})')
        if new_info['sealed_revisions_conflict']:
            raise SlotCollisionError(f'derived slot {new_slot_path} has conflicting sealed revisions')
        if new_info['has_sealed_role']:
            if new_info['sealed_revision'] != norm_rev:
                raise SlotCollisionError(
                    f"derived slot {new_slot_path} is sealed at {(new_info['sealed_revision'] or '<unknown>')[:12]}, not {target_desc}"
                )
            if bk_diff := _clean_build_key_diff(new_info):
                raise SlotCollisionError(
                    f'derived slot {new_slot_path} is sealed at {target_desc} with different {bk_diff}'
                )
        return _slot_res(
            new_slot, slot, 'commit-derived-reuse', redirected=True, auto_named=True,
            reason=reason, existing_revision=existing_rev, target_revision=norm_rev,
        )

    return _slot_res(
        new_slot, slot, 'commit-derived-clone' if from_slot else 'commit-derived-fresh',
        redirected=True, auto_named=True, reason=reason, existing_revision=existing_rev, target_revision=norm_rev,
    )


def enrich_slot_registration(
    cache_root: Path, *, instance: str, slot: str, owner: str | None = None, item_id: int | None = None,
    task: str | None = None, revision: str | None = None, requested_instance: str | None = None,
    requested_slot: str | None = None,
) -> None:
    """Backfill lifecycle metadata onto `wip-slots/<inst>/<slot>.json` when written by an older wip.sh."""
    slots_dir = cache_root / 'wip-slots'
    if slots_dir.is_symlink() or not slots_dir.is_dir():
        return
    extra = {
        k: v for k, v in (
            ('owner', normalize_owner(owner)), ('item_id', parse_positive_item_id(item_id)),
            ('task', normalize_owner(task)), ('revision', normalize_revision(revision)),
            ('requested_instance', requested_instance or None), ('requested_slot', requested_slot or None),
        ) if v is not None
    }
    if not extra:
        return
    for path in _wip_slot_record_paths(cache_root, instance, slot):
        if not _inside_no_symlink(path, slots_dir) or not path.is_file():
            continue
        try:
            rec = read_json_no_symlink(path, base=slots_dir)
        except WipLifecycleError:
            continue
        if not rec or rec.get('wip_instance') != instance or rec.get('slot') != slot:
            continue
        updated = {**rec, **extra}
        if updated != rec:
            write_json_atomic(path, updated, base=slots_dir)


def _mark_registration_superseded(
    cache_root: Path, old_instance: str, old_slot: str, superseded_by: Mapping[str, Any],
) -> bool:
    """Annotate `superseded_by` on `wip-slots` JSON without unlinking it or bumping its mtime.

    GC safety invariant (Review #3004 Nit 9): keeping the registration intact with its original
    `(atime_ns, mtime_ns)` preserves (1) the 24h `WIP_SLOT_MIN_RECENT_SECS` grace window from
    original build time, (2) active-item protection (`item_id in active_item_ids`) while any job
    for that item is queued/running (protecting dynamic-name scripts like `cq751$t`), and
    (3) `slots_map[inst]` token linkage. Once no active job references the item/slot and >24h
    passes, `cache_gc_multihost` + `cache_gc_host_agent` naturally reclaim the superseded root.
    """
    slots_dir = cache_root / 'wip-slots'
    if slots_dir.is_symlink() or not slots_dir.is_dir():
        return False
    marked = False
    for path in _wip_slot_record_paths(cache_root, old_instance, old_slot):
        if not _inside_no_symlink(path, slots_dir) or not path.is_file():
            continue
        try:
            st = os.lstat(path)
            rec = read_json_no_symlink(path, base=slots_dir)
        except (OSError, WipLifecycleError):
            continue
        if not rec or rec.get('wip_instance') != old_instance or rec.get('slot') != old_slot:
            continue
        updated = {**rec, 'superseded_by': dict(superseded_by)}
        if updated != rec:
            write_json_atomic(path, updated, base=slots_dir, preserve_times_ns=(st.st_atime_ns, st.st_mtime_ns))
        marked = True
    return marked


def mark_superseded_slots(
    builds_dir: Path, cache_root: Path, *, active_instance: str, active_slot: str,
    requested_instance: str, requested_slot: str, owner: str | None, item_id: int | None,
    active_revision: str | None = None, explicit_superseded: Mapping[str, Any] | None = None,
    slot_only: bool = False, state_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Annotate superseded slots of the exact same `(owner, item_id, base)` lineage without stripping GC safety."""
    if not owner or item_id is None:
        return []
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    if explicit_superseded:
        old_inst, old_slot = str(explicit_superseded.get('instance') or ''), str(explicit_superseded.get('slot') or '')
        if old_slot and (old_inst, old_slot) != (active_instance, active_slot):
            candidates[(old_inst, old_slot)] = {'instance': old_inst, 'slot': old_slot, 'task': explicit_superseded.get('task')}

    slots_dir = cache_root / 'wip-slots'
    if not slots_dir.is_symlink() and slots_dir.is_dir():
        for entry in sorted(slots_dir.iterdir()):
            if entry.is_symlink():
                continue
            files = sorted(entry.glob('*.json')) if entry.is_dir() else ([entry] if entry.suffix == '.json' else [])
            for rec_path in files:
                if rec_path.is_symlink() or not rec_path.is_file():
                    continue
                try:
                    rec = read_json_no_symlink(rec_path, base=slots_dir)
                except WipLifecycleError:
                    continue
                if not rec:
                    continue
                rec_inst, rec_slot = str(rec.get('wip_instance') or ''), str(rec.get('slot') or '')
                if not rec_slot or (rec_inst, rec_slot) == (active_instance, active_slot):
                    continue
                if rec.get('owner') != owner or parse_positive_item_id(rec.get('item_id')) != item_id:
                    continue
                if str(rec.get('requested_instance') or rec_inst) != requested_instance or str(rec.get('requested_slot') or rec_slot) != requested_slot:
                    continue
                candidates.setdefault((rec_inst, rec_slot), {'instance': rec_inst, 'slot': rec_slot, 'task': rec.get('task')})

    superseded_by: dict[str, Any] = {'wip_instance': active_instance, 'slot': active_slot}
    if norm_rev := normalize_revision(active_revision):
        superseded_by['revision'] = norm_rev

    results: list[dict[str, Any]] = []
    for (old_inst, old_slot), meta in sorted(candidates.items()):
        old_root = (
            state_dir if (slot_only and state_dir is not None and old_inst == active_instance)
            else builds_dir / (f'wip-{old_inst}' if old_inst else 'wip')
        )
        try:
            ownership = read_ownership(old_root, cache_root, old_inst, old_slot, slot_only=slot_only)
        except WipLifecycleError as error:
            results.append({'instance': old_inst, 'slot': old_slot, 'root': str(old_root), 'status': 'skipped-unreadable', 'reason': str(error)})
            continue
        if not same_owner_and_item(ownership, owner, item_id):
            results.append({'instance': old_inst, 'slot': old_slot, 'root': str(old_root), 'status': 'skipped-foreign'})
            continue
        marked = _mark_registration_superseded(cache_root, old_inst, old_slot, superseded_by)
        results.append({
            'instance': old_inst, 'slot': old_slot, 'root': str(old_root), 'task': meta.get('task'),
            'status': 'marked-superseded-gc-protected' if marked else 'no-registration',
        })
    return results


def record_slot_owner(
    state_dir: Path, *, instance: str, slot: str, requested_slot: str | None = None,
    from_slot: str | None = None, revision: str | None = None, owner: str | None = None,
    item_id: Any = None, task: str | None = None, base_build_key: str | None = None,
) -> Path:
    if not SLOT_RE.fullmatch(slot):
        raise ValueError(f'invalid WIP slot name: {slot!r}')
    payload: dict[str, Any] = {'schema': 1, 'wip_instance': instance, 'slot': slot}
    for k, v in (
        ('requested_slot', requested_slot or None), ('cloned_from', from_slot or None),
        ('revision', normalize_revision(revision)), ('owner', normalize_owner(owner)),
        ('item_id', parse_positive_item_id(item_id)), ('task', normalize_owner(task)),
        ('base_build_key', normalize_owner(base_build_key)),
    ):
        if v is not None:
            payload[k] = v
    target = state_dir / 'slot-owners' / f'{slot}.meta.json'
    write_json_atomic(target, payload, base=state_dir)
    return target


def write_slot_result(
    path: Path, *, slot: str, requested_slot: str, instance: str, state_dir: Path,
    revision: str | None, action: str, auto_named: bool, redirected: bool,
    from_slot: str | None = None, role: str | None = None, owner: str | None = None,
    item_id: Any = None, task: str | None = None, dry_run: bool = False,
    sealed: bool = False, base: Path | None = None,
) -> Path:
    payload: dict[str, Any] = {
        'schema': 1, 'slot': slot, 'requested_slot': requested_slot, 'instance': instance,
        'state_dir': str(state_dir), 'revision': normalize_revision(revision), 'action': action,
        'auto_named': bool(auto_named), 'redirected': bool(redirected),
        'dry_run': bool(dry_run), 'sealed': bool(sealed),
    }
    for k, v in (
        ('from_slot', from_slot or None), ('role', role or None),
        ('owner', normalize_owner(owner)), ('item_id', parse_positive_item_id(item_id)),
        ('task', normalize_owner(task)),
    ):
        if v is not None:
            payload[k] = v
    write_json_atomic(path, payload, base=base)
    return path


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_res = sub.add_parser('resolve-slot')
    for flag in ('--state-dir', '--cache-root'):
        p_res.add_argument(flag, type=Path, required=True)
    p_res.add_argument('--slot', required=True)
    for flag in ('--instance', '--from-slot', '--revision', '--owner', '--item-id', '--task', '--build-key', '--base-build-key', '--role'):
        p_res.add_argument(flag, default='')
    p_res.add_argument('--auto-name', action='store_true')
    p_res.add_argument('--recreate', action='store_true')

    p_rec = sub.add_parser('record-slot-owner')
    p_rec.add_argument('--state-dir', type=Path, required=True)
    p_rec.add_argument('--slot', required=True)
    for flag in ('--instance', '--requested-slot', '--from-slot', '--revision', '--owner', '--item-id', '--task', '--base-build-key'):
        p_rec.add_argument(flag, default='')

    p_out = sub.add_parser('write-slot-result')
    for flag in ('--output', '--state-dir'):
        p_out.add_argument(flag, type=Path, required=True)
    for flag in ('--slot', '--requested-slot', '--action'):
        p_out.add_argument(flag, required=True)
    for flag in ('--instance', '--from-slot', '--role', '--revision', '--owner', '--item-id', '--task'):
        p_out.add_argument(flag, default='')
    for flag in ('--auto-named', '--redirected', '--dry-run', '--sealed'):
        p_out.add_argument(flag, action='store_true')

    p_mark = sub.add_parser('mark-superseded-slots')
    for flag in ('--state-dir', '--cache-root'):
        p_mark.add_argument(flag, type=Path, required=True)
    for flag in ('--slot', '--requested-slot'):
        p_mark.add_argument(flag, required=True)
    for flag in ('--instance', '--revision', '--owner', '--item-id'):
        p_mark.add_argument(flag, default='')

    args = parser.parse_args(argv)
    try:
        if args.command == 'resolve-slot':
            print(json.dumps(resolve_slot_target(
                args.state_dir, args.cache_root, instance=args.instance, slot=args.slot,
                from_slot=args.from_slot or None, revision=args.revision or None,
                owner=normalize_owner(args.owner), item_id=parse_positive_item_id(args.item_id),
                task=normalize_owner(args.task), auto_name=args.auto_name,
                recreate=args.recreate, build_key=args.build_key or None,
                base_build_key=args.base_build_key or None, role=args.role or None,
            ), sort_keys=True))
        elif args.command == 'record-slot-owner':
            record_slot_owner(
                args.state_dir, instance=args.instance, slot=args.slot,
                requested_slot=args.requested_slot or None, from_slot=args.from_slot or None,
                revision=args.revision or None, owner=args.owner or None,
                item_id=args.item_id or None, task=args.task or None,
                base_build_key=args.base_build_key or None,
            )
        elif args.command == 'write-slot-result':
            write_slot_result(
                args.output, slot=args.slot, requested_slot=args.requested_slot,
                instance=args.instance, state_dir=args.state_dir, revision=args.revision or None,
                action=args.action, auto_named=args.auto_named, redirected=args.redirected,
                from_slot=args.from_slot or None, role=args.role or None,
                owner=args.owner or None, item_id=args.item_id or None, task=args.task or None,
                dry_run=args.dry_run, sealed=args.sealed,
            )
        elif args.command == 'mark-superseded-slots':
            print(json.dumps(mark_superseded_slots(
                args.cache_root / 'builds', args.cache_root, active_instance=args.instance,
                active_slot=args.slot, requested_instance=args.instance, requested_slot=args.requested_slot,
                owner=normalize_owner(args.owner), item_id=parse_positive_item_id(args.item_id),
                active_revision=args.revision or None, slot_only=True, state_dir=args.state_dir,
            ), sort_keys=True))
    except (WipLifecycleError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli())
