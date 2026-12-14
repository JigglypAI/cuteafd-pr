#!/usr/bin/env python3
"""Commit-aware WIP build source, root, and slot lifecycle helpers.

Shared by scripts/bench/wip-cards.py and wip.sh so both enforce identical
fail-closed ownership, running-container/lock safety, deterministic commit-
derived naming, and superseded-slot GC eligibility.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Callable, Mapping

NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\Z')
SLOT_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
SHA40_RE = re.compile(r'[0-9a-f]{40}\Z')
SLEEP_INF_RE = re.compile(r'^(?:/usr/bin/|/bin/)?sleep\s+infinity$')

INSTANCE_MAX_LEN = 41
SLOT_MAX_LEN = 64
COMMIT_SUFFIX_LEN = 8
SOURCE_COMMIT_SUFFIX_LEN = 12


class WipLifecycleError(ValueError):
    """Base fail-closed error for WIP slot/root lifecycle checks."""


class ForeignOwnerError(WipLifecycleError):
    """Raised when an existing WIP root or slot belongs to another task/owner."""


class BusySlotError(WipLifecycleError):
    """Raised when a target WIP root or slot is in active use and cannot be safely redirected."""


def parse_positive_item_id(raw: Any) -> int | None:
    """Strictly parse a positive PeerSwarm item_id, or return None."""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip().lstrip('#')
    if text.isascii() and text.isdigit():
        val = int(text)
        if val > 0:
            return val
    return None


def normalize_owner(raw: Any) -> str | None:
    """Normalize a non-empty peer/owner identifier, or return None."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return text or None


def normalize_revision(raw: Any) -> str | None:
    """Normalize a git commit revision string (preserving dirty markers)."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text == 'unknown':
        return None
    return text


def commit_tag(revision: str, length: int = COMMIT_SUFFIX_LEN) -> str:
    """Short lowercase hex tag derived from a full 40-char commit SHA (or digest fallback).

    Clean 40-char SHAs use their leading `length` hex chars so names stay
    immediately recognizable. Dirty or non-SHA strings hash the full text so
    they never alias a clean commit.
    """
    text = str(revision or '').strip()
    lower = text.lower()
    if SHA40_RE.fullmatch(lower):
        return lower[:length]
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]


def commit_scoped_name(
    base: str,
    revision: str,
    *,
    max_len: int,
    suffix_len: int = COMMIT_SUFFIX_LEN,
) -> str:
    """Deterministically derive a commit-scoped instance or slot name within `max_len`.

    Idempotent when `base` already ends with `-<tag>` within `max_len`. When
    appending `-<tag>` would exceed `max_len`, mixes a 4-char hash of the full
    `base` before `-<tag>` so distinct long bases with a shared prefix cannot
    collide.
    """
    if not NAME_RE.fullmatch(base):
        raise ValueError(f'invalid base name: {base!r}')
    tag = commit_tag(revision, suffix_len)
    suffix = '-' + tag
    if base.endswith(suffix) and len(base) <= max_len:
        return base
    if len(base) + len(suffix) <= max_len:
        return base + suffix
    base_hash = hashlib.sha256(base.encode('utf-8')).hexdigest()[:4]
    tail = f'-{base_hash}{suffix}'
    prefix_budget = max_len - len(tail)
    if prefix_budget < 1:
        raise ValueError(f'max_len {max_len} too small for commit-scoped name')
    prefix = base[:prefix_budget].rstrip('._-') or base[:prefix_budget]
    result = prefix + tail
    if len(result) > max_len or not NAME_RE.fullmatch(result):
        raise ValueError(f'derived name {result!r} violates constraints')
    return result


def commit_scoped_instance(instance: str, revision: str) -> str:
    """Derive a commit-scoped WIP instance name (max 41 chars)."""
    return commit_scoped_name(instance, revision, max_len=INSTANCE_MAX_LEN)


def commit_scoped_slot(slot: str, revision: str) -> str:
    """Derive a commit-scoped WIP slot name (max 64 chars)."""
    return commit_scoped_name(slot, revision, max_len=SLOT_MAX_LEN)


def source_checkout_name(arm_name: str, revision: str) -> str:
    """Commit-derived source worktree directory name under `<builds>/<task>/`."""
    if not NAME_RE.fullmatch(arm_name):
        raise ValueError(f'invalid arm name: {arm_name!r}')
    return f'source-{arm_name}-{commit_tag(revision, SOURCE_COMMIT_SUFFIX_LEN)}'


def _norm_abs_keys(raw: str) -> set[str]:
    cleaned = str(raw or '').strip()
    if not cleaned or not os.path.isabs(cleaned):
        return set()
    keys = {os.path.normpath(cleaned)}
    try:
        keys.add(os.path.realpath(cleaned))
    except OSError:
        pass
    return keys


def _read_state_dirs(ps_root: Path) -> tuple[Path, Path] | None:
    cfg = ps_root / 'peerswarm.toml'
    if not cfg.is_file():
        return None
    try:
        data = tomllib.loads(cfg.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = data.get('project') if isinstance(data, dict) else None
    state_rel = str((project or {}).get('state_dir') or 'peerswarm.state')
    raw_state = Path(os.path.normpath(str(ps_root / state_rel)))
    return raw_state, (ps_root / state_rel).resolve()


def _is_inside_peers_dir(start: Path, state_dir: Path) -> bool:
    peers_dir = state_dir / 'peers'
    return start != peers_dir and start.is_relative_to(peers_dir)


def resolve_worktree_item_id(workdir: Path) -> int | None:
    """Fail-closed read-only lookup of a managed worktree's PeerSwarm item_id."""
    try:
        raw_workdir = str(workdir).strip()
        wd_keys = _norm_abs_keys(raw_workdir)
        if not wd_keys:
            return None
        starts: list[Path] = []
        for raw in (os.path.realpath(raw_workdir), os.path.normpath(raw_workdir)):
            p = Path(raw)
            if p not in starts:
                starts.append(p)
        best: tuple[Path | None, Path] | None = None
        best_depth = -1
        for start in starts:
            for probe in (start, *start.parents):
                if probe == start:
                    sp = _read_state_dirs(probe)
                    if sp is not None and (sp[1] / 'work' / 'peerswarm.db').is_file():
                        break
                    continue
                resolved_probe = probe.resolve()
                cand_state = None
                cand_root = None
                if (resolved_probe / 'work' / 'peerswarm.db').is_file() and (
                    _is_inside_peers_dir(start, probe) or _is_inside_peers_dir(start, resolved_probe)
                ):
                    cand_state = resolved_probe
                    for anc in (probe, *probe.parents):
                        sp = _read_state_dirs(anc)
                        if sp is not None and sp[1] == resolved_probe:
                            cand_root = anc.resolve()
                            break
                else:
                    sp = _read_state_dirs(probe)
                    if sp is not None and (
                        _is_inside_peers_dir(start, sp[0]) or _is_inside_peers_dir(start, sp[1])
                    ):
                        cand_root, cand_state = probe.resolve(), sp[1]
                if cand_state is not None:
                    depth = len(cand_state.parts)
                    if depth > best_depth:
                        best = (cand_root, cand_state)
                        best_depth = depth
                    break
        if best is None:
            return None
        ps_root, state_dir = best
        excluded = set(_norm_abs_keys(str(state_dir)))
        if ps_root is not None:
            excluded.update(_norm_abs_keys(str(ps_root)))
        elif state_dir.parent != state_dir:
            excluded.update(_norm_abs_keys(str(state_dir.parent)))
        if wd_keys & excluded:
            return None
        if not any(_is_inside_peers_dir(Path(k), state_dir) for k in wd_keys):
            return None
        db_path = state_dir / 'work' / 'peerswarm.db'
        if not db_path.is_file():
            return None
        uri = f'{db_path.resolve().as_uri()}?mode=ro'
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            rows = conn.execute('SELECT path, item_id FROM worktrees').fetchall()
        finally:
            conn.close()
        raw_map: dict[str, set[int | None]] = {}
        for wt_path, wt_item in rows:
            keys = _norm_abs_keys(str(wt_path or ''))
            parsed = parse_positive_item_id(wt_item)
            for k in keys:
                raw_map.setdefault(k, set()).add(parsed)
        matched: set[int | None] = set()
        for k in wd_keys:
            if k in raw_map:
                matched.update(raw_map[k])
        if len(matched) == 1:
            return next(iter(matched))
    except Exception:
        return None
    return None


def resolve_owner_and_item(
    repo: Path,
    *,
    owner: str | None = None,
    item_id: Any = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, int | None]:
    """Resolve current actor `(owner, item_id)` without guessing."""
    source_env = os.environ if env is None else env
    resolved_owner = normalize_owner(owner) or normalize_owner(source_env.get('PEERSWARM_PEER'))
    resolved_item = (
        parse_positive_item_id(item_id)
        or parse_positive_item_id(source_env.get('PEERSWARM_ITEM_ID'))
        or parse_positive_item_id(source_env.get('PEERSWARM_ITEM'))
    )
    if resolved_item is None and repo is not None:
        resolved_item = resolve_worktree_item_id(Path(repo))
    return resolved_owner, resolved_item


def _inside_no_symlink(path: Path, base: Path) -> bool:
    """True only when `path` lies lexically under `base` with no symlink component below `base`."""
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
    """Read a JSON object from a regular file (never following symlinks); None if absent."""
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


def write_json_atomic(path: Path, payload: Mapping[str, Any], *, base: Path | None = None) -> None:
    """Atomically write a JSON object to `path` after verifying no symlink traversal."""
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
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _read_text_regular(path: Path, *, base: Path) -> str | None:
    if not _inside_no_symlink(path, base):
        return None
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    try:
        return path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeDecodeError):
        return None


def _reconcile_attribution(records: list[dict[str, Any] | None]) -> tuple[str | None, int | None, str | None, bool]:
    """Reconcile `(owner, item_id, task, conflict)` across multiple metadata dicts (fail-closed)."""
    owners: set[str] = set()
    items: set[int] = set()
    tasks: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        o = normalize_owner(rec.get('owner'))
        if o:
            owners.add(o)
        i = parse_positive_item_id(rec.get('item_id'))
        if i is not None:
            items.add(i)
        t = normalize_owner(rec.get('task'))
        if t:
            tasks.add(t)
    conflict = len(owners) > 1 or len(items) > 1
    owner = next(iter(owners)) if len(owners) == 1 else None
    item_id = next(iter(items)) if len(items) == 1 else None
    task = next(iter(tasks)) if len(tasks) == 1 else None
    return owner, item_id, task, conflict


def _wip_slot_record_path(cache_root: Path, instance: str, slot: str) -> Path:
    if instance:
        return cache_root / 'wip-slots' / instance / f'{slot}.json'
    return cache_root / 'wip-slots' / f'{slot}.json'


def read_root_ownership(root: Path, cache_root: Path, instance: str, slot: str) -> dict[str, Any]:
    """Inspect a WIP root's ownership, slot attribution, and sealed revision (read-only)."""
    info: dict[str, Any] = {
        'root_exists': False,
        'root_nonempty': False,
        'marker_task': None,
        'marker_instance': None,
        'owner': None,
        'item_id': None,
        'slot_task': None,
        'sealed_revision': None,
        'meta_revision': None,
        'cloned_from': None,
        'conflict': False,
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

    owner_marker = read_json_no_symlink(root / '.wip-card-owner.json', base=root)
    if owner_marker is not None:
        info['marker_task'] = normalize_owner(owner_marker.get('task'))
        info['marker_instance'] = normalize_owner(owner_marker.get('instance'))

    meta_marker = read_json_no_symlink(root / '.wip-card-meta.json', base=root)
    slot_owner_meta = read_json_no_symlink(root / 'slot-owners' / f'{slot}.meta.json', base=root)
    wip_slot_rec = None
    slot_rec_path = _wip_slot_record_path(cache_root, instance, slot)
    if (cache_root / 'wip-slots').is_dir() and not (cache_root / 'wip-slots').is_symlink():
        wip_slot_rec = read_json_no_symlink(slot_rec_path, base=cache_root / 'wip-slots')
        if wip_slot_rec is not None and (
            wip_slot_rec.get('wip_instance') != instance or wip_slot_rec.get('slot') != slot
        ):
            wip_slot_rec = None

    owner, item_id, slot_task, conflict = _reconcile_attribution([meta_marker, slot_owner_meta, wip_slot_rec])
    info['owner'] = owner
    info['item_id'] = item_id
    info['slot_task'] = slot_task or info['marker_task']
    info['conflict'] = conflict

    for rec in (slot_owner_meta, meta_marker, wip_slot_rec):
        if isinstance(rec, dict) and not info['meta_revision']:
            info['meta_revision'] = normalize_revision(rec.get('revision'))

    sealed_rev = _read_text_regular(root / 'slots' / slot / 'coordinator' / 'workspace' / '.cuteafd-source-revision', base=root)
    if not sealed_rev:
        sealed_rev = _read_text_regular(root / 'slots' / slot / 'spark-expert' / 'workspace' / '.cuteafd-source-revision', base=root)
    info['sealed_revision'] = normalize_revision(sealed_rev)

    for role in ('coordinator', 'spark-expert'):
        meta_path = root / 'slots' / slot / role / 'META.json'
        if meta_path.exists():
            try:
                role_meta = read_json_no_symlink(meta_path, base=root)
            except WipLifecycleError:
                role_meta = None
            if isinstance(role_meta, dict) and role_meta.get('cloned_from'):
                info['cloned_from'] = str(role_meta['cloned_from'])
                break
    return info


def read_slot_ownership(state_dir: Path, cache_root: Path, instance: str, slot: str) -> dict[str, Any]:
    """Inspect per-slot ownership (safe inside shared multi-slot instances like wip-claude804)."""
    info: dict[str, Any] = {
        'slot_exists': False,
        'owner': None,
        'item_id': None,
        'slot_task': None,
        'sealed_revision': None,
        'meta_revision': None,
        'cloned_from': None,
        'conflict': False,
    }
    slot_path = state_dir / 'slots' / slot
    try:
        st = os.lstat(slot_path)
    except FileNotFoundError:
        return info
    if stat.S_ISLNK(st.st_mode):
        raise WipLifecycleError(f'refusing symlink slot path: {slot_path}')
    info['slot_exists'] = True

    slot_owner_meta = read_json_no_symlink(state_dir / 'slot-owners' / f'{slot}.meta.json', base=state_dir)
    wip_slot_rec = None
    slot_rec_path = _wip_slot_record_path(cache_root, instance, slot)
    if (cache_root / 'wip-slots').is_dir() and not (cache_root / 'wip-slots').is_symlink():
        wip_slot_rec = read_json_no_symlink(slot_rec_path, base=cache_root / 'wip-slots')
        if wip_slot_rec is not None and (
            wip_slot_rec.get('wip_instance') != instance or wip_slot_rec.get('slot') != slot
        ):
            wip_slot_rec = None

    # Only fall back to instance-level .wip-card-meta.json if it explicitly names this exact slot.
    meta_marker = read_json_no_symlink(state_dir / '.wip-card-meta.json', base=state_dir)
    if meta_marker is not None and meta_marker.get('slot') != slot:
        meta_marker = None

    owner, item_id, slot_task, conflict = _reconcile_attribution([slot_owner_meta, wip_slot_rec, meta_marker])
    info['owner'] = owner
    info['item_id'] = item_id
    info['slot_task'] = slot_task
    info['conflict'] = conflict

    for rec in (slot_owner_meta, wip_slot_rec, meta_marker):
        if isinstance(rec, dict) and not info['meta_revision']:
            info['meta_revision'] = normalize_revision(rec.get('revision'))

    sealed_rev = _read_text_regular(slot_path / 'coordinator' / 'workspace' / '.cuteafd-source-revision', base=state_dir)
    if not sealed_rev:
        sealed_rev = _read_text_regular(slot_path / 'spark-expert' / 'workspace' / '.cuteafd-source-revision', base=state_dir)
    info['sealed_revision'] = normalize_revision(sealed_rev)

    for role in ('coordinator', 'spark-expert'):
        meta_path = slot_path / role / 'META.json'
        if meta_path.exists():
            try:
                role_meta = read_json_no_symlink(meta_path, base=state_dir)
            except WipLifecycleError:
                role_meta = None
            if isinstance(role_meta, dict) and role_meta.get('cloned_from'):
                info['cloned_from'] = str(role_meta['cloned_from'])
                break
    return info


def same_owner_and_item(existing: Mapping[str, Any], owner: str | None, item_id: int | None) -> bool:
    """True ONLY when both existing metadata and current run carry identical non-empty `(owner, item_id)`."""
    if existing.get('conflict'):
        return False
    if not owner or item_id is None:
        return False
    return existing.get('owner') == owner and existing.get('item_id') == item_id


def probe_build_locks(builds_dir: Path, wip_root: Path, instance: str) -> str | None:
    """Read-only non-blocking flock probe on wip.sh's `.build.lock` and instance lock."""
    candidates: list[tuple[Path, str]] = [
        (wip_root / '.build.lock', f'{wip_root.name}/.build.lock'),
    ]
    inst_lock_name = f'.cuteafd-coordinator-wip-{instance}.lock' if instance else '.cuteafd-coordinator-wip.lock'
    candidates.append((builds_dir / inst_lock_name, f'builds/{inst_lock_name}'))

    for lock_path, label in candidates:
        try:
            st = os.lstat(lock_path)
        except FileNotFoundError:
            continue
        except OSError as error:
            return f'unreadable build lock {label}: {error}'
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            continue
        try:
            fd = os.open(lock_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        except OSError as error:
            return f'cannot open build lock {label}: {error}'
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return f'active build lock ({label})'
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)
    return None


def probe_wip_pid_files(wip_root: Path) -> str | None:
    """Check whether `<wip_root>/run/*.pid` references any live process."""
    run_dir = wip_root / 'run'
    if run_dir.is_symlink() or not run_dir.is_dir():
        return None
    try:
        entries = sorted(run_dir.glob('*.pid'))
    except OSError:
        return f'unreadable pid directory {run_dir}'
    for pid_file in entries:
        if pid_file.is_symlink() or not pid_file.is_file():
            continue
        try:
            raw = pid_file.read_text(encoding='utf-8').strip()
        except OSError:
            continue
        if not raw.isascii() or not raw.isdigit():
            continue
        pid = int(raw)
        if pid <= 0:
            continue
        try:
            os.kill(pid, 0)
            return f'active WIP pid {pid} ({pid_file.name})'
        except PermissionError:
            return f'active WIP pid {pid} ({pid_file.name})'
        except ProcessLookupError:
            continue
    return None


def _norm_path(path: Path | str) -> Path:
    text = str(path)
    try:
        return Path(os.path.realpath(text))
    except OSError:
        return Path(os.path.normpath(text))


def _broad_mount_roots(cache_root: Path) -> set[Path]:
    real_cache = _norm_path(cache_root)
    legacy_cache = _norm_path(Path.home() / '.cache/cuteafd')
    roots: set[Path] = {
        real_cache,
        *real_cache.parents,
        real_cache / 'builds',
        real_cache / 'wip-run',
        legacy_cache,
        *legacy_cache.parents,
        legacy_cache / 'builds',
        legacy_cache / 'wip-run',
    }
    return roots


def _mount_matches_watched(mount_source: str, watched: list[Path], broad_roots: set[Path]) -> bool:
    if not mount_source:
        return False
    m = _norm_path(mount_source)
    for w in watched:
        if m == w or m.is_relative_to(w):
            return True
        if m not in broad_roots and w.is_relative_to(m):
            return True
    return False


def _wip_dev_container_names(instance: str) -> set[str]:
    suffix = f'-{instance}' if instance else ''
    return {
        f'cuteafd-coordinator-wip{suffix}',
        f'cuteafd-spark-expert-wip{suffix}',
    }


def default_docker_inspector(docker_bin: str = 'docker') -> list[dict[str, Any]]:
    """Read-only inspection of active (running/paused/restarting) local Docker containers."""
    ps = subprocess.run(
        [docker_bin, 'ps', '-q', '--filter', 'status=running', '--filter', 'status=paused', '--filter', 'status=restarting'],
        capture_output=True, text=True, timeout=15,
    )
    if ps.returncode != 0:
        detail = (ps.stderr or ps.stdout).strip() or f'exit {ps.returncode}'
        raise RuntimeError(f'docker ps failed: {detail}')
    ids = [line.strip() for line in ps.stdout.splitlines() if line.strip()]
    if not ids:
        return []
    insp = subprocess.run(
        [docker_bin, 'inspect', *ids],
        capture_output=True, text=True, timeout=20,
    )
    if insp.returncode != 0:
        detail = (insp.stderr or insp.stdout).strip() or f'exit {insp.returncode}'
        raise RuntimeError(f'docker inspect failed: {detail}')
    raw_list = json.loads(insp.stdout)
    containers: list[dict[str, Any]] = []
    for item in raw_list:
        name = str(item.get('Name') or '').lstrip('/')
        state = item.get('State') or {}
        config = item.get('Config') or {}
        mounts = [str(m.get('Source') or '') for m in (item.get('Mounts') or []) if m.get('Source')]
        cmd = list(config.get('Cmd') or [])
        top_cmds: list[str] | None = None
        if name.startswith(('cuteafd-coordinator-wip', 'cuteafd-spark-expert-wip')):
            cid = str(item.get('Id') or name)
            top = subprocess.run(
                [docker_bin, 'top', cid, '-eo', 'pid,args'],
                capture_output=True, text=True, timeout=10,
            )
            if top.returncode == 0:
                lines = [ln.strip() for ln in top.stdout.splitlines()[1:] if ln.strip()]
                top_cmds = [ln.split(None, 1)[1].strip() if len(ln.split(None, 1)) > 1 else '' for ln in lines]
            else:
                top_cmds = None
        containers.append({
            'name': name,
            'status': str(state.get('Status') or '').lower(),
            'running': bool(state.get('Running')),
            'paused': bool(state.get('Paused')),
            'restarting': bool(state.get('Restarting')),
            'cmd': cmd,
            'mounts': mounts,
            'top_cmds': top_cmds,
        })
    return containers


def detect_active_usage(
    wip_root: Path,
    cache_root: Path,
    instance: str,
    *,
    slot: str | None = None,
    slot_only: bool = False,
    check_locks: bool = True,
    check_docker: bool = True,
    docker_inspector: Callable[[], list[dict[str, Any]]] | None = None,
) -> str | None:
    """Return a non-empty reason if any active lock, PID, or running container uses the root/slot."""
    builds_dir = cache_root / 'builds'
    if check_locks:
        lock_reason = probe_build_locks(builds_dir, wip_root, instance)
        if lock_reason:
            return lock_reason
    if not slot_only:
        pid_reason = probe_wip_pid_files(wip_root)
        if pid_reason:
            return pid_reason
    if not check_docker:
        return None
    inspector = docker_inspector or default_docker_inspector
    try:
        containers = inspector()
    except Exception as error:
        return f'docker inspection unavailable ({error})'

    broad_roots = _broad_mount_roots(cache_root)
    legacy_run = _norm_path(Path.home() / '.cache/cuteafd/wip-run')
    cur_run = _norm_path(cache_root / 'wip-run')
    watched: list[Path] = []
    if slot_only and slot:
        watched.append(_norm_path(wip_root / 'slots' / slot))
        if instance:
            watched.append(cur_run / instance / slot)
            watched.append(legacy_run / instance / slot)
        else:
            watched.append(cur_run / slot)
            watched.append(legacy_run / slot)
    else:
        watched.append(_norm_path(wip_root))
        if instance:
            watched.append(cur_run / instance)
            watched.append(legacy_run / instance)
        elif slot:
            watched.append(cur_run / slot)
            watched.append(legacy_run / slot)

    dev_names = _wip_dev_container_names(instance)
    for c in containers:
        if not (c.get('running') or c.get('paused') or c.get('restarting') or c.get('status') in ('running', 'paused', 'restarting')):
            continue
        cname = str(c.get('name') or '')
        if cname in dev_names:
            if slot_only:
                # Persistent WIP dev container is stopped/checked by wip.sh itself; only non-idle
                # active builds matter when checking the whole instance, whereas serving containers
                # mounting wip-run/<inst>/<slot> block slot_only reuse.
                continue
            if c.get('paused') or c.get('restarting'):
                return f'running WIP container {cname} ({c.get("status")})'
            cmd_str = ' '.join(str(x) for x in (c.get('cmd') or ())).strip()
            if not SLEEP_INF_RE.fullmatch(cmd_str):
                return f'running WIP container {cname} (cmd: {cmd_str or "<empty>"})'
            top_cmds = c.get('top_cmds')
            if top_cmds is None:
                return f'running WIP container {cname} (process list unavailable)'
            busy_cmds = [tc for tc in top_cmds if tc and not SLEEP_INF_RE.fullmatch(tc)]
            if busy_cmds:
                return f'running WIP container {cname} (active process: {busy_cmds[0]})'
            continue
        for mount_src in (c.get('mounts') or ()):
            if _mount_matches_watched(str(mount_src), watched, broad_roots):
                return f'running container {cname} mounts {mount_src}'
    return None


def _validate_derived_build_target(
    builds_dir: Path,
    cache_root: Path,
    task: str,
    new_inst: str,
    new_slot: str,
    owner: str | None,
    item_id: int | None,
    existing_arm_instances: set[str],
    *,
    check_docker: bool,
    docker_inspector: Callable[[], list[dict[str, Any]]] | None,
) -> tuple[Path, str]:
    """Validate that a commit-derived `(new_inst, new_slot)` does not collide with another arm/task or active container."""
    if new_inst in existing_arm_instances:
        raise WipLifecycleError(f'derived WIP instance {new_inst} collides with another arm in this run')
    new_root = builds_dir / f'wip-{new_inst}'
    new_info = read_root_ownership(new_root, cache_root, new_inst, new_slot)
    if new_info['root_exists'] and (new_info['marker_task'] is not None or new_info['root_nonempty']):
        if new_info['marker_task'] != task or new_info['marker_instance'] != new_inst:
            foreign = new_info['marker_task'] or '(unowned)'
            raise ForeignOwnerError(
                f"raptor: WIP root wip-{new_inst} is owned by task {foreign}; use a fresh instance name "
                "(--instance or the kit's instance setting); do not edit or remove another task's marker"
            )
        if new_info['conflict'] or (owner and new_info['owner'] and new_info['owner'] != owner) or (
            item_id is not None and new_info['item_id'] is not None and new_info['item_id'] != item_id
        ):
            raise ForeignOwnerError(
                f'raptor: WIP root wip-{new_inst} has conflicting owner/item metadata; refusing to reuse'
            )
        new_busy = detect_active_usage(
            new_root, cache_root, new_inst,
            check_locks=True, check_docker=check_docker, docker_inspector=docker_inspector,
        )
        if new_busy:
            raise BusySlotError(f'raptor: derived WIP root wip-{new_inst} is busy ({new_busy})')
        return new_root, 'commit-derived-reuse'
    return new_root, 'commit-derived-fresh'


def resolve_build_target(
    builds_dir: Path,
    cache_root: Path,
    task: str,
    instance: str,
    slot: str,
    revision: str,
    *,
    owner: str | None = None,
    item_id: int | None = None,
    existing_arm_instances: set[str] | None = None,
    check_docker: bool = True,
    docker_inspector: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Resolve the `(instance, slot, root)` target for a `wip-cards.py --build` arm.

    Rules (strictly fail-closed):
      1. Fresh/empty root -> use requested `(instance, slot)`.
      2. Root owned by the SAME `task` (and non-conflicting owner/item):
         - If idle -> reuse `wip-<instance>` (`reuse-same-commit` / `rebuild-in-place` / `reuse-task-root`).
         - If busy (running container or active build lock) -> NEVER touch it; derive commit-scoped
           `(instance-<sha8>, slot-<sha8>)`.
      3. Root owned by a DIFFERENT task:
         - NEVER edit or remove another task's owner marker.
         - If proven SAME `(owner, item_id)` -> derive commit-scoped `(instance-<sha8>, slot-<sha8>)`,
           and record the old root as superseded (`eligible-for-cleanup` if idle, `in-use-kept` if busy).
         - Otherwise (different owner, different item, or unattributed) -> FAIL CLOSED with `ForeignOwnerError`.
      4. Unmarked non-empty root owned by proven SAME `(owner, item_id)` at a different commit ->
         derive commit-scoped `(instance-<sha8>, slot-<sha8>)` and record supersession; otherwise defer
         to `owner_marker_script`'s strict adoption/refusal check.
    """
    other_instances = set(existing_arm_instances or ())
    root = builds_dir / f'wip-{instance}'
    info = read_root_ownership(root, cache_root, instance, slot)

    if not info['root_exists'] or (info['marker_task'] is None and not info['root_nonempty']):
        return {
            'instance': instance,
            'slot': slot,
            'requested_instance': instance,
            'requested_slot': slot,
            'root': root,
            'action': 'fresh',
            'redirected': False,
            'reason': None,
            'superseded': None,
        }

    # Case 2: Same task owns this root.
    if info['marker_task'] == task and info['marker_instance'] == instance:
        if info['conflict'] or (owner and info['owner'] and info['owner'] != owner) or (
            item_id is not None and info['item_id'] is not None and info['item_id'] != item_id
        ):
            raise ForeignOwnerError(
                f"raptor: WIP root wip-{instance} is owned by task {info['marker_task']} "
                "(different owner/item); use a fresh instance name; do not edit or remove another task's marker"
            )
        busy = detect_active_usage(
            root, cache_root, instance,
            check_locks=True, check_docker=check_docker, docker_inspector=docker_inspector,
        )
        if not busy:
            existing_rev = info['sealed_revision'] or info['meta_revision']
            if existing_rev and existing_rev == revision:
                action = 'reuse-same-commit'
            elif existing_rev:
                action = 'rebuild-in-place'
            else:
                action = 'reuse-task-root'
            return {
                'instance': instance,
                'slot': slot,
                'requested_instance': instance,
                'requested_slot': slot,
                'root': root,
                'action': action,
                'redirected': False,
                'reason': None,
                'superseded': None,
            }
        # Busy (running container or active build lock) -> never touch `root`, derive fresh commit-scoped target.
        new_inst = commit_scoped_instance(instance, revision)
        new_slot = commit_scoped_slot(slot, revision)
        if new_inst == instance:
            raise BusySlotError(
                f'raptor: WIP root wip-{instance} is in use ({busy}); refusing to touch an active container or build'
            )
        new_root, derived_action = _validate_derived_build_target(
            builds_dir, cache_root, task, new_inst, new_slot, owner, item_id, other_instances,
            check_docker=check_docker, docker_inspector=docker_inspector,
        )
        return {
            'instance': new_inst,
            'slot': new_slot,
            'requested_instance': instance,
            'requested_slot': slot,
            'root': new_root,
            'action': 'commit-derived-busy' if derived_action == 'commit-derived-fresh' else derived_action,
            'redirected': True,
            'reason': busy,
            'superseded': {
                'instance': instance,
                'slot': slot,
                'root': str(root),
                'task': task,
                'status': 'in-use-kept',
                'reason': busy,
            },
        }

    # Case 3: Owned by a different task.
    if info['marker_task'] is not None:
        foreign_task = info['marker_task']
        if not same_owner_and_item(info, owner, item_id):
            raise ForeignOwnerError(
                f"raptor: WIP root wip-{instance} is owned by task {foreign_task}; use a fresh instance name "
                "(--instance or the kit's instance setting); do not edit or remove another task's marker"
            )
        new_inst = commit_scoped_instance(instance, revision)
        new_slot = commit_scoped_slot(slot, revision)
        if new_inst == instance:
            new_inst = commit_scoped_instance(instance, f'{revision}:{task}')
            new_slot = commit_scoped_slot(slot, f'{revision}:{task}')
        else:
            # If a prior task of the same owner+item already claimed `<instance>-<sha8>`,
            # disambiguate deterministically with `(revision, task)` instead of touching it.
            probe_root = builds_dir / f'wip-{new_inst}'
            probe_info = read_root_ownership(probe_root, cache_root, new_inst, new_slot)
            if (
                probe_info['root_exists']
                and probe_info['marker_task'] is not None
                and probe_info['marker_task'] != task
                and same_owner_and_item(probe_info, owner, item_id)
            ):
                new_inst = commit_scoped_instance(instance, f'{revision}:{task}')
                new_slot = commit_scoped_slot(slot, f'{revision}:{task}')
        new_root, derived_action = _validate_derived_build_target(
            builds_dir, cache_root, task, new_inst, new_slot, owner, item_id, other_instances,
            check_docker=check_docker, docker_inspector=docker_inspector,
        )
        old_busy = detect_active_usage(
            root, cache_root, instance,
            check_locks=True, check_docker=check_docker, docker_inspector=docker_inspector,
        )
        superseded: dict[str, Any] = {
            'instance': instance,
            'slot': slot,
            'root': str(root),
            'task': foreign_task,
            'status': 'in-use-kept' if old_busy else 'eligible-for-cleanup',
        }
        if old_busy:
            superseded['reason'] = old_busy
        return {
            'instance': new_inst,
            'slot': new_slot,
            'requested_instance': instance,
            'requested_slot': slot,
            'root': new_root,
            'action': derived_action,
            'redirected': True,
            'reason': f'prior task {foreign_task} (same owner/item)',
            'superseded': superseded,
        }

    # Case 4: Unmarked non-empty root on disk.
    existing_rev = info['sealed_revision'] or info['meta_revision']
    if same_owner_and_item(info, owner, item_id) and existing_rev and existing_rev != revision:
        new_inst = commit_scoped_instance(instance, revision)
        new_slot = commit_scoped_slot(slot, revision)
        if new_inst == instance:
            new_inst = commit_scoped_instance(instance, f'{revision}:{task}')
            new_slot = commit_scoped_slot(slot, f'{revision}:{task}')
        else:
            # If a prior task of the same owner+item already claimed `<instance>-<sha8>`,
            # disambiguate deterministically with `(revision, task)` instead of touching it.
            probe_root = builds_dir / f'wip-{new_inst}'
            probe_info = read_root_ownership(probe_root, cache_root, new_inst, new_slot)
            if (
                probe_info['root_exists']
                and probe_info['marker_task'] is not None
                and probe_info['marker_task'] != task
                and same_owner_and_item(probe_info, owner, item_id)
            ):
                new_inst = commit_scoped_instance(instance, f'{revision}:{task}')
                new_slot = commit_scoped_slot(slot, f'{revision}:{task}')
        new_root, derived_action = _validate_derived_build_target(
            builds_dir, cache_root, task, new_inst, new_slot, owner, item_id, other_instances,
            check_docker=check_docker, docker_inspector=docker_inspector,
        )
        old_busy = detect_active_usage(
            root, cache_root, instance,
            check_locks=True, check_docker=check_docker, docker_inspector=docker_inspector,
        )
        superseded = {
            'instance': instance,
            'slot': slot,
            'root': str(root),
            'task': info['slot_task'],
            'status': 'in-use-kept' if old_busy else 'eligible-for-cleanup',
        }
        if old_busy:
            superseded['reason'] = old_busy
        return {
            'instance': new_inst,
            'slot': new_slot,
            'requested_instance': instance,
            'requested_slot': slot,
            'root': new_root,
            'action': derived_action,
            'redirected': True,
            'reason': f'existing unowned root at {existing_rev[:12]} (same owner/item)',
            'superseded': superseded,
        }

    # Otherwise leave unchanged so claim_root / owner_marker_script enforces its strict adoption/refusal check.
    return {
        'instance': instance,
        'slot': slot,
        'requested_instance': instance,
        'requested_slot': slot,
        'root': root,
        'action': 'adopt-or-refuse',
        'redirected': False,
        'reason': None,
        'superseded': None,
    }


def enrich_slot_registration(
    cache_root: Path,
    *,
    instance: str,
    slot: str,
    owner: str | None = None,
    item_id: int | None = None,
    task: str | None = None,
    revision: str | None = None,
    requested_instance: str | None = None,
    requested_slot: str | None = None,
) -> None:
    """Ensure `wip-slots/<inst>/<slot>.json` carries lifecycle metadata even when an older wip.sh wrote it."""
    slots_dir = cache_root / 'wip-slots'
    if slots_dir.is_symlink() or not slots_dir.is_dir():
        return
    extra: dict[str, Any] = {}
    norm_owner = normalize_owner(owner)
    if norm_owner:
        extra['owner'] = norm_owner
    parsed_item = parse_positive_item_id(item_id)
    if parsed_item is not None:
        extra['item_id'] = parsed_item
    norm_task = normalize_owner(task)
    if norm_task:
        extra['task'] = norm_task
    norm_rev = normalize_revision(revision)
    if norm_rev:
        extra['revision'] = norm_rev
    if requested_instance:
        extra['requested_instance'] = requested_instance
    if requested_slot:
        extra['requested_slot'] = requested_slot
    if not extra:
        return
    targets = [_wip_slot_record_path(cache_root, instance, slot)]
    legacy = slots_dir / f'{slot}.json'
    if legacy not in targets:
        targets.append(legacy)
    for path in targets:
        if not _inside_no_symlink(path, slots_dir) or not path.is_file():
            continue
        try:
            rec = read_json_no_symlink(path, base=slots_dir)
        except WipLifecycleError:
            continue
        if not rec or rec.get('wip_instance') != instance or rec.get('slot') != slot:
            continue
        updated = dict(rec)
        changed = False
        for k, v in extra.items():
            if updated.get(k) != v:
                updated[k] = v
                changed = True
        if changed:
            write_json_atomic(path, updated, base=slots_dir)


def _unlink_slot_registration(cache_root: Path, instance: str, slot: str) -> bool:
    """Safely unlink `wip-slots/<instance>/<slot>.json` (and matching top-level legacy file)."""
    slots_dir = cache_root / 'wip-slots'
    if slots_dir.is_symlink() or not slots_dir.is_dir():
        return False
    removed = False
    per_inst = _wip_slot_record_path(cache_root, instance, slot)
    if instance and _inside_no_symlink(per_inst, slots_dir) and per_inst.is_file():
        rec = read_json_no_symlink(per_inst, base=slots_dir)
        if rec is not None and rec.get('wip_instance') == instance and rec.get('slot') == slot:
            per_inst.unlink()
            removed = True
            inst_dir = slots_dir / instance
            if _inside_no_symlink(inst_dir, slots_dir) and inst_dir.is_dir():
                try:
                    if not any(inst_dir.iterdir()):
                        inst_dir.rmdir()
                except OSError:
                    pass
    legacy = slots_dir / f'{slot}.json'
    if _inside_no_symlink(legacy, slots_dir) and legacy.is_file():
        rec = read_json_no_symlink(legacy, base=slots_dir)
        if rec is not None and rec.get('wip_instance') == instance and rec.get('slot') == slot:
            legacy.unlink()
            removed = True
    return removed


def retire_superseded_slots(
    builds_dir: Path,
    cache_root: Path,
    *,
    active_instance: str,
    active_slot: str,
    requested_instance: str,
    requested_slot: str,
    owner: str | None,
    item_id: int | None,
    explicit_superseded: Mapping[str, Any] | None = None,
    slot_only: bool = False,
    state_dir: Path | None = None,
    check_docker: bool = True,
    docker_inspector: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Mark superseded idle slots of the same `(owner, item_id, base)` eligible for GC cleanup.

    Retires ONLY slots proven to belong to the exact same `(owner, item_id)` AND
    same `(requested_instance, requested_slot)` lineage, after re-verifying that
    no running container or active build lock uses them. Never touches files
    inside the old WIP root (so GC grace timestamps are never reset) and never
    touches another owner's, item's, or arm's slots.
    """
    if not owner or item_id is None:
        return []

    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    if explicit_superseded:
        old_inst = str(explicit_superseded.get('instance') or '')
        old_slot = str(explicit_superseded.get('slot') or '')
        if old_slot and (old_inst, old_slot) != (active_instance, active_slot):
            candidates[(old_inst, old_slot)] = {
                'instance': old_inst,
                'slot': old_slot,
                'task': explicit_superseded.get('task'),
            }

    slots_dir = cache_root / 'wip-slots'
    if not slots_dir.is_symlink() and slots_dir.is_dir():
        try:
            entries = sorted(slots_dir.iterdir())
        except OSError:
            entries = []
        for entry in entries:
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
                rec_inst = str(rec.get('wip_instance') or '')
                rec_slot = str(rec.get('slot') or '')
                if not rec_slot or (rec_inst, rec_slot) == (active_instance, active_slot):
                    continue
                if rec.get('owner') != owner or parse_positive_item_id(rec.get('item_id')) != item_id:
                    continue
                rec_base_inst = str(rec.get('requested_instance') or rec_inst)
                rec_base_slot = str(rec.get('requested_slot') or rec_slot)
                if rec_base_inst != requested_instance or rec_base_slot != requested_slot:
                    continue
                candidates.setdefault((rec_inst, rec_slot), {
                    'instance': rec_inst,
                    'slot': rec_slot,
                    'task': rec.get('task'),
                })

    results: list[dict[str, Any]] = []
    for (old_inst, old_slot), meta in sorted(candidates.items()):
        if slot_only and state_dir is not None and old_inst == active_instance:
            old_root = state_dir
        else:
            old_root = builds_dir / (f'wip-{old_inst}' if old_inst else 'wip')
        try:
            if slot_only:
                ownership = read_slot_ownership(old_root, cache_root, old_inst, old_slot)
            else:
                ownership = read_root_ownership(old_root, cache_root, old_inst, old_slot)
        except WipLifecycleError as error:
            results.append({
                'instance': old_inst,
                'slot': old_slot,
                'root': str(old_root),
                'status': 'skipped-unreadable',
                'reason': str(error),
            })
            continue
        if not same_owner_and_item(ownership, owner, item_id):
            results.append({
                'instance': old_inst,
                'slot': old_slot,
                'root': str(old_root),
                'status': 'skipped-foreign',
            })
            continue
        busy = detect_active_usage(
            old_root, cache_root, old_inst,
            slot=old_slot if slot_only else None,
            slot_only=slot_only,
            check_locks=not slot_only,
            check_docker=check_docker,
            docker_inspector=docker_inspector,
        )
        if busy:
            results.append({
                'instance': old_inst,
                'slot': old_slot,
                'root': str(old_root),
                'task': meta.get('task'),
                'status': 'in-use-kept',
                'reason': busy,
            })
            continue
        unlinked = _unlink_slot_registration(cache_root, old_inst, old_slot)
        results.append({
            'instance': old_inst,
            'slot': old_slot,
            'root': str(old_root),
            'task': meta.get('task'),
            'status': 'retired-eligible-for-gc' if unlinked else 'already-unregistered',
        })
    return results


def resolve_clone_slot(
    state_dir: Path,
    cache_root: Path,
    *,
    instance: str,
    slot: str,
    from_slot: str,
    revision: str,
    owner: str | None = None,
    item_id: int | None = None,
    task: str | None = None,
    check_locks: bool = False,
    check_docker: bool = True,
    docker_inspector: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Resolve destination slot for `wip.sh --from-slot FROM_SLOT --slot SLOT`.

    - Absent destination -> `fresh-clone` (`allow_existing=False`).
    - Existing destination owned by a different owner/item (or unattributed) ->
      FAIL CLOSED with `ForeignOwnerError('destination already exists: ...')`.
    - Existing destination owned by SAME `(owner, item_id)` (or same `task`):
      - Idle -> reuse in place (`reclone-in-place` / `reuse-same-commit`, `allow_existing=True`).
      - Busy (running container uses `<slot>`) -> NEVER touch `<slot>`; derive
        commit-scoped `<slot>-<rev[:8]>`.
    """
    if not SLOT_RE.fullmatch(slot):
        raise ValueError(f'invalid WIP slot name: {slot!r}')
    if not SLOT_RE.fullmatch(from_slot):
        raise ValueError(f'invalid source WIP slot name: {from_slot!r}')
    slot_path = state_dir / 'slots' / slot
    if not slot_path.exists() and not slot_path.is_symlink():
        return {
            'slot': slot,
            'requested_slot': slot,
            'action': 'fresh-clone',
            'allow_existing': False,
            'redirected': False,
            'reason': None,
            'superseded': None,
        }
    if slot_path.is_symlink():
        raise ForeignOwnerError(f'destination already exists (symlink): {slot_path}')

    info = read_slot_ownership(state_dir, cache_root, instance, slot)
    same_oi = same_owner_and_item(info, owner, item_id)
    same_task = bool(
        not info['conflict']
        and task
        and info['slot_task'] == task
        and (not owner or not info['owner'] or info['owner'] == owner)
        and (item_id is None or info['item_id'] is None or info['item_id'] == item_id)
    )
    if not (same_oi or same_task):
        owner_desc = ', '.join(
            part for part in (
                f"owner={info['owner']}" if info['owner'] else '',
                f"item=#{info['item_id']}" if info['item_id'] is not None else '',
                f"task={info['slot_task']}" if info['slot_task'] else '',
            ) if part
        ) or 'unattributed'
        raise ForeignOwnerError(f'destination already exists: {slot_path} ({owner_desc})')

    busy = detect_active_usage(
        state_dir, cache_root, instance,
        slot=slot, slot_only=True,
        check_locks=check_locks, check_docker=check_docker,
        docker_inspector=docker_inspector,
    )
    if not busy:
        existing_rev = info['sealed_revision'] or info['meta_revision']
        action = 'reuse-same-commit' if (existing_rev and existing_rev == revision) else 'reclone-in-place'
        return {
            'slot': slot,
            'requested_slot': slot,
            'action': action,
            'allow_existing': True,
            'redirected': False,
            'reason': None,
            'superseded': None,
        }

    # Busy: never touch `slot`; derive a fresh commit-scoped slot name.
    new_slot = commit_scoped_slot(slot, revision)
    if new_slot == slot or new_slot == from_slot:
        raise BusySlotError(f'destination slot {slot} is in use ({busy}); cannot derive a distinct commit slot')
    new_slot_path = state_dir / 'slots' / new_slot
    if new_slot_path.exists() or new_slot_path.is_symlink():
        if new_slot_path.is_symlink():
            raise ForeignOwnerError(f'destination already exists (symlink): {new_slot_path}')
        new_info = read_slot_ownership(state_dir, cache_root, instance, new_slot)
        new_same_oi = same_owner_and_item(new_info, owner, item_id)
        new_same_task = bool(
            not new_info['conflict']
            and task
            and new_info['slot_task'] == task
            and (not owner or not new_info['owner'] or new_info['owner'] == owner)
            and (item_id is None or new_info['item_id'] is None or new_info['item_id'] == item_id)
        )
        if not (new_same_oi or new_same_task):
            raise ForeignOwnerError(f'destination already exists: {new_slot_path}')
        new_busy = detect_active_usage(
            state_dir, cache_root, instance,
            slot=new_slot, slot_only=True,
            check_locks=check_locks, check_docker=check_docker,
            docker_inspector=docker_inspector,
        )
        if new_busy:
            raise BusySlotError(f'derived clone slot {new_slot} is also in use ({new_busy})')
        return {
            'slot': new_slot,
            'requested_slot': slot,
            'action': 'commit-derived-reuse',
            'allow_existing': True,
            'redirected': True,
            'reason': busy,
            'superseded': {
                'instance': instance,
                'slot': slot,
                'status': 'in-use-kept',
                'reason': busy,
            },
        }
    return {
        'slot': new_slot,
        'requested_slot': slot,
        'action': 'commit-derived-busy',
        'allow_existing': False,
        'redirected': True,
        'reason': busy,
        'superseded': {
            'instance': instance,
            'slot': slot,
            'status': 'in-use-kept',
            'reason': busy,
        },
    }


def record_slot_owner(
    state_dir: Path,
    *,
    instance: str,
    slot: str,
    requested_slot: str | None = None,
    from_slot: str | None = None,
    revision: str | None = None,
    owner: str | None = None,
    item_id: Any = None,
    task: str | None = None,
) -> Path:
    """Atomically write `<state_dir>/slot-owners/<slot>.meta.json`."""
    if not SLOT_RE.fullmatch(slot):
        raise ValueError(f'invalid WIP slot name: {slot!r}')
    payload: dict[str, Any] = {
        'schema': 1,
        'wip_instance': instance,
        'slot': slot,
    }
    if requested_slot:
        payload['requested_slot'] = requested_slot
    if from_slot:
        payload['cloned_from'] = from_slot
    norm_rev = normalize_revision(revision)
    if norm_rev:
        payload['revision'] = norm_rev
    norm_owner = normalize_owner(owner)
    if norm_owner:
        payload['owner'] = norm_owner
    parsed_item = parse_positive_item_id(item_id)
    if parsed_item is not None:
        payload['item_id'] = parsed_item
    norm_task = normalize_owner(task)
    if norm_task:
        payload['task'] = norm_task
    target = state_dir / 'slot-owners' / f'{slot}.meta.json'
    write_json_atomic(target, payload, base=state_dir)
    return target


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_clone = sub.add_parser('resolve-clone-slot')
    p_clone.add_argument('--state-dir', type=Path, required=True)
    p_clone.add_argument('--cache-root', type=Path, required=True)
    p_clone.add_argument('--instance', default='')
    p_clone.add_argument('--slot', required=True)
    p_clone.add_argument('--from-slot', required=True)
    p_clone.add_argument('--revision', required=True)
    p_clone.add_argument('--owner', default='')
    p_clone.add_argument('--item-id', default='')
    p_clone.add_argument('--task', default='')
    p_clone.add_argument('--check-locks', action='store_true')
    p_clone.add_argument('--no-docker', action='store_true')

    p_rec = sub.add_parser('record-slot-owner')
    p_rec.add_argument('--state-dir', type=Path, required=True)
    p_rec.add_argument('--instance', default='')
    p_rec.add_argument('--slot', required=True)
    p_rec.add_argument('--requested-slot', default='')
    p_rec.add_argument('--from-slot', default='')
    p_rec.add_argument('--revision', default='')
    p_rec.add_argument('--owner', default='')
    p_rec.add_argument('--item-id', default='')
    p_rec.add_argument('--task', default='')

    p_ret = sub.add_parser('retire-clone-slots')
    p_ret.add_argument('--state-dir', type=Path, required=True)
    p_ret.add_argument('--cache-root', type=Path, required=True)
    p_ret.add_argument('--instance', default='')
    p_ret.add_argument('--slot', required=True)
    p_ret.add_argument('--requested-slot', required=True)
    p_ret.add_argument('--owner', default='')
    p_ret.add_argument('--item-id', default='')
    p_ret.add_argument('--no-docker', action='store_true')

    args = parser.parse_args(argv)
    try:
        if args.command == 'resolve-clone-slot':
            res = resolve_clone_slot(
                args.state_dir,
                args.cache_root,
                instance=args.instance,
                slot=args.slot,
                from_slot=args.from_slot,
                revision=args.revision,
                owner=normalize_owner(args.owner),
                item_id=parse_positive_item_id(args.item_id),
                task=normalize_owner(args.task),
                check_locks=args.check_locks,
                check_docker=not args.no_docker,
            )
            print(json.dumps(res, sort_keys=True))
            return 0
        if args.command == 'record-slot-owner':
            record_slot_owner(
                args.state_dir,
                instance=args.instance,
                slot=args.slot,
                requested_slot=args.requested_slot or None,
                from_slot=args.from_slot or None,
                revision=args.revision or None,
                owner=args.owner or None,
                item_id=args.item_id or None,
                task=args.task or None,
            )
            return 0
        if args.command == 'retire-clone-slots':
            res = retire_superseded_slots(
                args.cache_root / 'builds',
                args.cache_root,
                active_instance=args.instance,
                active_slot=args.slot,
                requested_instance=args.instance,
                requested_slot=args.requested_slot,
                owner=normalize_owner(args.owner),
                item_id=parse_positive_item_id(args.item_id),
                slot_only=True,
                state_dir=args.state_dir,
                check_docker=not args.no_docker,
            )
            print(json.dumps(res, sort_keys=True))
            return 0
    except WipLifecycleError as error:
        print(str(error), file=sys.stderr)
        return 2
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli())
