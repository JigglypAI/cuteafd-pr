"""Fail-closed worktree and recursive submodule safety checks.

Shared by `scripts/dev/prune-worktrees` and `scripts/build/rebase_across_move.py`.
All read-only git inspections run with `GIT_OPTIONAL_LOCKS=0` and fail closed
on any git, stat, mount-table, or confinement error.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

IN_PROGRESS_MARKERS = (
    'MERGE_HEAD',
    'REBASE_HEAD',
    'CHERRY_PICK_HEAD',
    'REVERT_HEAD',
    'BISECT_LOG',
    'rebase-merge',
    'rebase-apply',
)

_OCTAL_ESCAPE = re.compile(r'\\([0-7]{3})')


class SafetyCheckError(RuntimeError):
    """Raised when a read-only safety check fails and must fail closed."""


def git_readonly(root: Path, *args: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    env = {**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}
    try:
        result = subprocess.run(
            ['git', '-C', str(root), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SafetyCheckError(f'git {args[0]} failed in {root}: {error}') from None
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-200:]
        raise SafetyCheckError(f'git {args[0]} failed in {root} (exit {result.returncode}): {detail}')
    return result


def _unescape_mount_path(raw: str) -> str:
    return _OCTAL_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), raw)


def active_mounts_under(target: Path, mountinfo_path: Path = Path('/proc/self/mountinfo')) -> list[str]:
    """Return mountpoints at or under `target` (fail-closed if mount table is unreadable)."""
    try:
        resolved_target = target.resolve(strict=True)
    except OSError as error:
        return [f'cannot resolve path for mount check: {error}']

    content = None
    is_mountinfo = True
    try:
        content = mountinfo_path.read_text(encoding='utf-8', errors='surrogateescape')
    except OSError:
        if mountinfo_path == Path('/proc/self/mountinfo'):
            is_mountinfo = False
            try:
                content = Path('/proc/mounts').read_text(encoding='utf-8', errors='surrogateescape')
            except OSError as error:
                return [f'cannot read mount table: {error}']
        else:
            return [f'cannot read mount table {mountinfo_path}']

    hazards = []
    for line in content.splitlines():
        parts = line.split(' ')
        if is_mountinfo:
            if len(parts) < 5:
                continue
            raw_mp = parts[4]
        else:
            if len(parts) < 2:
                continue
            raw_mp = parts[1]
        mp = Path(_unescape_mount_path(raw_mp))
        try:
            mp_resolved = mp.resolve(strict=False)
        except OSError:
            continue
        if mp_resolved.is_relative_to(resolved_target):
            hazards.append(f'active mount at {mp_resolved}')
    return hazards


def _is_allowed_target_artifact(state: str, rel_path: str) -> bool:
    """Only untracked/ignored files under a `target*` directory are allowed at top-level."""
    if state not in ('??', '!!'):
        return False
    if rel_path.endswith('/'):
        parts = Path(rel_path.rstrip('/')).parts
        return bool(parts) and any(part.startswith('target') for part in parts)
    parts = Path(rel_path).parts
    return len(parts) >= 2 and any(part.startswith('target') for part in parts[:-1])


def status_hazards(repo_root: Path, *, allow_top_level_target_dirs: bool = False) -> list[str]:
    """Check modified, staged, untracked, and ignored files via porcelain v1 -z."""
    result = git_readonly(
        repo_root,
        'status', '--porcelain=v1', '-z',
        '--untracked-files=all', '--ignored=matching', '--ignore-submodules=none',
    )
    fields = result.stdout.split('\0')
    index = 0
    while index < len(fields):
        item = fields[index]
        index += 1
        if not item:
            continue
        if len(item) < 4 or item[2] != ' ':
            return ['unparseable git status output']
        state, path = item[:2], item[3:]
        if state[0] in ('R', 'C') or state[1] in ('R', 'C'):
            index += 1  # consume source path in porcelain -z rename/copy record
        if allow_top_level_target_dirs and _is_allowed_target_artifact(state, path):
            continue
        return [f'dirty ({state.strip() or state}: {path})']
    return []


def stash_hazards(repo_root: Path) -> list[str]:
    result = git_readonly(repo_root, 'stash', 'list')
    if result.stdout.strip():
        return ['has stash entries']
    return []


def in_progress_hazards(git_dir: Path) -> list[str]:
    for marker in IN_PROGRESS_MARKERS:
        if (git_dir / marker).exists():
            return [f'in-progress git operation ({marker})']
    return []


def _repo_paths(repo_root: Path) -> tuple[Path, Path, Path]:
    out = git_readonly(repo_root, 'rev-parse', '--show-toplevel', '--absolute-git-dir', '--git-common-dir').stdout
    lines = out.splitlines()
    if len(lines) != 3:
        raise SafetyCheckError(f'unexpected rev-parse output in {repo_root}: {out!r}')
    toplevel = Path(lines[0]).resolve(strict=True)
    git_dir = Path(lines[1]).resolve(strict=True)
    common_raw = Path(lines[2])
    common_dir = (common_raw if common_raw.is_absolute() else (repo_root / common_raw)).resolve(strict=True)
    return toplevel, git_dir, common_dir


def discover_submodule_paths(repo_root: Path) -> list[str]:
    """Discover submodule paths from index gitlinks (mode 160000) and `.gitmodules`."""
    found: set[str] = set()
    staged = git_readonly(repo_root, 'ls-files', '--stage', '-z').stdout
    for entry in staged.split('\0'):
        if not entry:
            continue
        if '\t' not in entry:
            raise SafetyCheckError(f'malformed ls-files --stage entry in {repo_root}: {entry!r}')
        meta, rel_path = entry.split('\t', 1)
        parts = meta.split()
        if len(parts) != 3:
            raise SafetyCheckError(f'malformed ls-files --stage metadata in {repo_root}: {meta!r}')
        if parts[0] == '160000':
            found.add(rel_path)

    gitmodules = repo_root / '.gitmodules'
    if gitmodules.is_symlink():
        raise SafetyCheckError(f'.gitmodules in {repo_root} is a symlink')
    if gitmodules.exists():
        cfg = git_readonly(
            repo_root,
            'config', '-z', '--file', str(gitmodules), '--get-regexp', r'^submodule\..*\.path$',
            check=False,
        )
        if cfg.returncode == 0:
            for item in cfg.stdout.split('\0'):
                if not item:
                    continue
                if '\n' not in item:
                    raise SafetyCheckError(f'malformed .gitmodules entry in {repo_root}: {item!r}')
                _, value = item.split('\n', 1)
                found.add(value)
        elif cfg.returncode == 1 and not cfg.stderr.strip():
            pass
        else:
            detail = (cfg.stderr or cfg.stdout).strip()[-200:]
            raise SafetyCheckError(f'could not parse .gitmodules in {repo_root}: {detail}')
    return sorted(found)


def _validate_contained_rel_path(parent_root: Path, rel_path: str) -> Path:
    if not rel_path or '\0' in rel_path:
        raise SafetyCheckError(f'invalid submodule path {rel_path!r}')
    rel = Path(rel_path)
    if rel.is_absolute() or '..' in rel.parts:
        raise SafetyCheckError(f'submodule path escapes repo: {rel_path!r}')
    parent_resolved = parent_root.resolve(strict=True)
    cursor = parent_resolved
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise SafetyCheckError(f'submodule path traverses symlink: {rel_path}')
    if cursor.exists():
        resolved = cursor.resolve(strict=True)
        if not resolved.is_relative_to(parent_resolved) or resolved == parent_resolved:
            raise SafetyCheckError(f'submodule path resolves outside parent: {rel_path}')
    return cursor


def _verify_submodule_confinement(
    parent_root: Path,
    parent_git_dir: Path,
    parent_common_dir: Path,
    sub_path: Path,
) -> tuple[Path, Path, Path]:
    sub_resolved = sub_path.resolve(strict=True)
    parent_resolved = parent_root.resolve(strict=True)
    toplevel, git_dir, common_dir = _repo_paths(sub_resolved)
    if toplevel != sub_resolved:
        raise SafetyCheckError(f'submodule toplevel mismatch ({toplevel} != {sub_resolved})')
    if not toplevel.is_relative_to(parent_resolved) or toplevel == parent_resolved:
        raise SafetyCheckError(f'submodule toplevel escapes parent ({toplevel})')
    if git_dir == parent_git_dir:
        raise SafetyCheckError(f'submodule shares parent git-dir ({git_dir})')
    allowed_git_roots = (
        sub_resolved,
        parent_git_dir / 'modules',
        parent_common_dir / 'modules',
    )
    if not any(git_dir.is_relative_to(root) for root in allowed_git_roots):
        raise SafetyCheckError(f'submodule git-dir escapes confinement ({git_dir})')
    return toplevel, git_dir, common_dir


def _main_submodule_tag_map(sub_git_dir: Path, external_sub_path: Path | None) -> dict[str, set[str]]:
    """Collect tag -> commit OIDs from a distinct main-checkout submodule (offline)."""
    retained: dict[str, set[str]] = {}
    if external_sub_path is None or not external_sub_path.is_dir() or external_sub_path.is_symlink():
        return retained
    try:
        _, ext_git_dir, _ = _repo_paths(external_sub_path)
        if ext_git_dir == sub_git_dir:
            return retained
        refs = git_readonly(
            external_sub_path,
            'for-each-ref', '--format=%(refname)\t%(objectname)\t%(*objectname)', 'refs/tags',
        ).stdout
        for line in refs.splitlines():
            parts = line.split('\t')
            if len(parts) == 3:
                refname, obj_oid, peeled_oid = parts
                commit_oid = peeled_oid or obj_oid
                retained.setdefault(refname, set()).add(commit_oid)
    except (SafetyCheckError, OSError):
        pass
    return retained


def _remote_tag_map(sub_path: Path) -> dict[str, set[str]]:
    """Collect tag -> OIDs from configured remotes (used only when local checks are insufficient)."""
    retained: dict[str, set[str]] = {}
    remotes = git_readonly(sub_path, 'remote').stdout.splitlines()
    for remote in remotes:
        remote = remote.strip()
        if not remote:
            continue
        ls = git_readonly(sub_path, 'ls-remote', '--tags', remote, check=False, timeout=15)
        if ls.returncode != 0:
            continue
        for line in ls.stdout.splitlines():
            if '\t' not in line:
                continue
            oid, refname = line.split('\t', 1)
            base_ref = refname[:-3] if refname.endswith('^{}') else refname
            retained.setdefault(base_ref, set()).add(oid)
    return retained


def unretained_ref_hazards(
    sub_path: Path,
    sub_git_dir: Path,
    *,
    external_sub_path: Path | None = None,
) -> list[str]:
    """Refuse if HEAD, any local branch tip, or any local-only tag tip is not externally retained."""
    # Ensure HEAD resolves to a valid commit (fail closed on unborn/corrupt HEAD).
    git_readonly(sub_path, 'rev-parse', '--verify', 'HEAD^{commit}')

    # Fast path: if all branches, tags, and HEAD are reachable from remotes, nothing can be lost.
    fast = git_readonly(sub_path, 'rev-list', '-n', '1', '--branches', '--tags', 'HEAD', '--not', '--remotes')
    if not fast.stdout.strip():
        return []

    # Any local branch or detached HEAD not reachable from remotes is unretained local work.
    branch_head = git_readonly(sub_path, 'rev-list', '-n', '1', '--branches', 'HEAD', '--not', '--remotes')
    if branch_head.stdout.strip():
        return [f'unpushed local branch/HEAD commit ({branch_head.stdout.strip()[:12]})']

    # Otherwise only tag tips are unreachable from remotes: find exact unreachable commits in one call.
    unreachable_commits = set(
        git_readonly(sub_path, 'rev-list', '--tags', '--not', '--remotes').stdout.splitlines()
    )
    if not unreachable_commits:
        return []

    tags_out = git_readonly(
        sub_path, 'for-each-ref', '--format=%(refname)\t%(objectname)\t%(*objectname)', 'refs/tags',
    ).stdout
    unreachable_tags: list[tuple[str, str]] = []
    for line in tags_out.splitlines():
        parts = line.split('\t')
        if len(parts) != 3:
            continue
        refname, obj_oid, peeled_oid = parts
        commit_oid = peeled_oid or obj_oid
        if commit_oid in unreachable_commits:
            unreachable_tags.append((refname, commit_oid))

    if not unreachable_tags:
        return []

    # Check offline external retention in main checkout's distinct submodule first.
    main_tags = _main_submodule_tag_map(sub_git_dir, external_sub_path)
    remaining = [(ref, oid) for ref, oid in unreachable_tags if oid not in main_tags.get(ref, set())]
    if not remaining:
        return []

    # Fall back to configured remotes only for tags not already proven retained locally.
    remote_tags = _remote_tag_map(sub_path)
    for refname, commit_oid in remaining:
        if commit_oid not in remote_tags.get(refname, set()):
            return [f'unretained local tag {refname} ({commit_oid[:12]})']
    return []


def _inspect_submodules_recursive(
    parent_root: Path,
    parent_git_dir: Path,
    parent_common_dir: Path,
    *,
    prefix: str,
    main_parent_root: Path | None,
    visited: set[tuple[int, int]],
) -> list[str]:
    hazards: list[str] = []
    for rel_path in discover_submodule_paths(parent_root):
        label = f'{prefix}/{rel_path}' if prefix else rel_path
        sub_path = _validate_contained_rel_path(parent_root, rel_path)
        if sub_path.is_symlink():
            return [f'submodule {label}: symlink']
        if not sub_path.exists():
            continue
        if not sub_path.is_dir():
            return [f'submodule {label}: not a directory']

        st = sub_path.stat()
        identity = (st.st_dev, st.st_ino)
        if identity in visited:
            return [f'submodule {label}: directory cycle detected']
        visited.add(identity)

        git_marker = sub_path / '.git'
        if git_marker.is_symlink():
            return [f'submodule {label}: .git is a symlink']
        if not git_marker.exists():
            try:
                if any(sub_path.iterdir()):
                    return [f'submodule {label}: non-empty uninitialized directory']
            except OSError as error:
                return [f'submodule {label}: cannot list directory ({error})']
            continue

        sub_toplevel, sub_git_dir, sub_common_dir = _verify_submodule_confinement(
            parent_root, parent_git_dir, parent_common_dir, sub_path,
        )
        ext_sub = (main_parent_root / rel_path) if main_parent_root is not None else None

        for check in (
            lambda: in_progress_hazards(sub_git_dir),
            lambda: status_hazards(sub_toplevel, allow_top_level_target_dirs=False),
            lambda: stash_hazards(sub_toplevel),
            lambda: unretained_ref_hazards(sub_toplevel, sub_git_dir, external_sub_path=ext_sub),
        ):
            found = check()
            if found:
                return [f'submodule {label}: {found[0]}']

        nested = _inspect_submodules_recursive(
            sub_toplevel,
            sub_git_dir,
            sub_common_dir,
            prefix=label,
            main_parent_root=ext_sub,
            visited=visited,
        )
        if nested:
            hazards.extend(nested)
            return hazards
    return hazards


def worktree_hazards(
    worktree_path: Path,
    *,
    main_root: Path | None = None,
    allow_top_level_target_dirs: bool = False,
) -> list[str]:
    """Return a non-empty list of safety hazards if removing `worktree_path` could lose data."""
    try:
        wt_resolved = worktree_path.resolve(strict=True)
        if worktree_path.is_symlink():
            return ['worktree path is a symlink']
        toplevel, git_dir, common_dir = _repo_paths(wt_resolved)
        if toplevel != wt_resolved:
            return [f'worktree toplevel mismatch ({toplevel} != {wt_resolved})']

        hazards = in_progress_hazards(git_dir)
        if hazards:
            return hazards

        hazards = status_hazards(wt_resolved, allow_top_level_target_dirs=allow_top_level_target_dirs)
        if hazards:
            return hazards

        st = wt_resolved.stat()
        visited = {(st.st_dev, st.st_ino)}
        return _inspect_submodules_recursive(
            wt_resolved,
            git_dir,
            common_dir,
            prefix='',
            main_parent_root=main_root,
            visited=visited,
        )
    except (SafetyCheckError, OSError) as error:
        return [f'safety check failed: {error}']
