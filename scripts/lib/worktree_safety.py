"""Fail-closed worktree and recursive submodule safety checks.

Shared by `scripts/dev/prune-worktrees` and `scripts/build/rebase_across_move.py`.
All read-only git inspections run with `GIT_OPTIONAL_LOCKS=0` and fail closed
on any git, stat, mount-table, index-flag, retention, or confinement error.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlparse

GIT_OVERRIDE_ENV_VARS = (
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_COMMON_DIR',
    'GIT_OBJECT_DIRECTORY',
    'GIT_ALTERNATE_OBJECT_DIRECTORIES',
)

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


def _ambient_git_env_overrides() -> list[str]:
    return [name for name in GIT_OVERRIDE_ENV_VARS if os.environ.get(name)]


def _clean_git_env() -> dict[str, str]:
    overrides = _ambient_git_env_overrides()
    if overrides:
        raise SafetyCheckError(f'ambiguous ambient git environment override(s): {", ".join(overrides)}')
    env = {k: v for k, v in os.environ.items() if k not in GIT_OVERRIDE_ENV_VARS}
    env['GIT_OPTIONAL_LOCKS'] = '0'
    return env


def git_readonly(root: Path, *args: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    env = _clean_git_env()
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
    """Return mountpoints at or under `target` (fail-closed on unreadable/malformed mount rows)."""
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
    for lineno, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(' ')
        if is_mountinfo:
            if len(parts) < 5 or not parts[4] or '-' not in parts:
                hazards.append(f'malformed mountinfo row {lineno}')
                continue
            raw_mp = parts[4]
        else:
            if len(parts) < 2 or not parts[1]:
                hazards.append(f'malformed mounts row {lineno}')
                continue
            raw_mp = parts[1]
        mp = Path(_unescape_mount_path(raw_mp))
        try:
            mp_resolved = mp.resolve(strict=False)
        except OSError as error:
            hazards.append(f'cannot resolve mountpoint {raw_mp!r} on row {lineno}: {error}')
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


def index_flag_hazards(repo_root: Path) -> list[str]:
    """Conservatively refuse assume-unchanged (lowercase) or skip-worktree ('S') index flags."""
    result = git_readonly(repo_root, 'ls-files', '-v', '-z')
    for item in result.stdout.split('\0'):
        if not item:
            continue
        if len(item) < 3 or item[1] != ' ':
            return ['unparseable git ls-files -v output']
        tag, path = item[0], item[2:]
        if tag == 'H':
            continue
        if tag == 'S':
            return [f'index skip-worktree flag set on {path}']
        if tag.islower():
            return [f'index assume-unchanged flag ({tag}) set on {path}']
        return [f'unexpected index flag ({tag}) on {path}']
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


def _inside_removal_scope(path: Path, removal_scope: tuple[Path, ...]) -> bool:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return True  # fail closed if path cannot be resolved
    return any(resolved.is_relative_to(scope) for scope in removal_scope)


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


def _local_remote_path(url: str, sub_path: Path) -> Path | None:
    """Resolve a local filesystem remote URL to a Path, or return None for network URLs."""
    if url.startswith('file://'):
        parsed = urlparse(url)
        if parsed.netloc not in ('', 'localhost'):
            return None
        return Path(unquote(parsed.path))
    if '://' in url:
        return None
    # SCP-like syntax `user@host:path` (ignore Windows drive letters, though this is Linux).
    if ':' in url and not url.startswith(('/', './', '../')):
        return None
    candidate = Path(url)
    return candidate if candidate.is_absolute() else (sub_path / candidate)


def _path_survives_removal(
    path: Path,
    removal_scope: tuple[Path, ...],
    *,
    anchor: Path | None = None,
    max_hops: int = 40,
) -> Path | None:
    """Resolve `path` component-by-component, refusing if ANY component or symlink hop touches `removal_scope`."""
    hops = 0

    def walk_path(raw: Path, base: Path | None) -> Path | None:
        nonlocal hops
        if raw.is_absolute():
            cur = Path(raw.anchor)
            parts = raw.parts[1:]
        else:
            if base is None:
                return None
            cur = base
            parts = raw.parts
        if _inside_removal_scope(cur, removal_scope):
            return None
        for part in parts:
            if part in ('', '.'):
                continue
            if part == '..':
                cur = cur.parent
                if _inside_removal_scope(cur, removal_scope):
                    return None
                continue
            nxt = cur / part
            if _inside_removal_scope(nxt, removal_scope):
                return None
            try:
                is_link = nxt.is_symlink()
            except OSError:
                return None
            if is_link:
                hops += 1
                if hops > max_hops:
                    return None
                try:
                    link_target = Path(os.readlink(nxt))
                except OSError:
                    return None
                resolved_target = walk_path(link_target, cur)
                if resolved_target is None:
                    return None
                cur = resolved_target
            else:
                if not nxt.exists():
                    return None
                cur = nxt
            if _inside_removal_scope(cur, removal_scope):
                return None
        try:
            final = cur.resolve(strict=True)
        except OSError:
            return None
        if final != cur or _inside_removal_scope(final, removal_scope):
            return None
        return final

    if anchor is not None and not anchor.is_absolute():
        return None
    resolved_anchor = anchor
    if resolved_anchor is not None:
        resolved_anchor = walk_path(resolved_anchor, None)
        if resolved_anchor is None:
            return None
    return walk_path(path, resolved_anchor)


def _verify_object_store_survives(ext_common_dir: Path, removal_scope: tuple[Path, ...]) -> bool:
    """Verify primary object dir and its entire recursive alternates chain survive outside `removal_scope`."""
    if _ambient_git_env_overrides():
        return False

    verified: set[Path] = set()

    def walk(obj_dir: Path, anchor: Path | None, stack: set[Path]) -> bool:
        resolved = _path_survives_removal(obj_dir, removal_scope, anchor=anchor)
        if resolved is None or not resolved.is_dir():
            return False
        if resolved in stack:
            return False  # alternate cycle -> fail closed
        if resolved in verified:
            return True

        next_stack = stack | {resolved}
        info_dir = resolved / 'info'
        if info_dir.exists() or info_dir.is_symlink():
            resolved_info = _path_survives_removal(info_dir, removal_scope)
            if resolved_info is None or not resolved_info.is_dir():
                return False
            alternates = info_dir / 'alternates'
            if alternates.is_symlink():
                return False
            if alternates.exists():
                resolved_alt = _path_survives_removal(alternates, removal_scope)
                if resolved_alt is None or not resolved_alt.is_file():
                    return False
                try:
                    raw_lines = resolved_alt.read_text(encoding='utf-8', errors='surrogateescape').splitlines()
                except OSError:
                    return False
                for raw in raw_lines:
                    if not raw or raw.startswith('#'):
                        continue
                    # Conservatively refuse quoted/escaped or whitespace-ambiguous alternate lines.
                    if raw != raw.strip() or raw.startswith('"') or '\\' in raw or any(ord(ch) < 32 for ch in raw):
                        return False
                    alt_path = Path(raw)
                    if not walk(alt_path, resolved, next_stack):
                        return False

        verified.add(resolved)
        return True

    return walk(ext_common_dir / 'objects', None, set())


def _surviving_external_repo(
    candidate_path: Path | None,
    sub_git_dir: Path,
    removal_scope: tuple[Path, ...],
) -> Path | None:
    """Return `candidate_path` resolved iff repo, git-dir, common-dir, and object-store chain survive outside `removal_scope`."""
    if _ambient_git_env_overrides():
        return None
    if candidate_path is None or not candidate_path.exists() or candidate_path.is_symlink():
        return None
    try:
        resolved = _path_survives_removal(candidate_path, removal_scope)
        if resolved is None:
            return None
        dot_git = resolved / '.git'
        if dot_git.exists() or dot_git.is_symlink():
            if _path_survives_removal(dot_git, removal_scope) is None:
                return None
        out = git_readonly(resolved, 'rev-parse', '--git-dir', '--git-common-dir').stdout.splitlines()
        if len(out) != 2:
            return None
        ext_git_dir = _path_survives_removal(Path(out[0]), removal_scope, anchor=resolved)
        ext_common_dir = _path_survives_removal(Path(out[1]), removal_scope, anchor=resolved)
        if (
            ext_git_dir is None
            or ext_common_dir is None
            or ext_git_dir == sub_git_dir
            or ext_common_dir == sub_git_dir
        ):
            return None
        if not _verify_object_store_survives(ext_common_dir, removal_scope):
            return None
        return resolved
    except (SafetyCheckError, OSError):
        return None


def _repo_retains_commit(ext_repo: Path, commit_oid: str) -> bool:
    """True iff `commit_oid` exists in `ext_repo` and is reachable from a live ref in `ext_repo`."""
    exists = git_readonly(ext_repo, 'cat-file', '-e', f'{commit_oid}^{{commit}}', check=False)
    if exists.returncode != 0:
        return False
    unreached = git_readonly(ext_repo, 'rev-list', '-n', '1', commit_oid, '--not', '--all', check=False)
    return unreached.returncode == 0 and not unreached.stdout.strip()


def _repo_readable_objects(ext_repo: Path, oids: set[str]) -> set[str]:
    """Return the subset of `oids` whose full object payloads read cleanly and match their exact object hash."""
    if not oids:
        return set()
    try:
        env = _clean_git_env()
    except SafetyCheckError:
        return set()
    ordered = sorted(oids)
    payload = ('\n'.join(ordered) + '\n').encode('ascii')
    try:
        result = subprocess.run(
            ['git', '-C', str(ext_repo), 'cat-file', '--batch'],
            input=payload,
            capture_output=True,
            env=env,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if result.returncode != 0:
        return set()

    data = result.stdout
    pos = 0
    readable: set[str] = set()
    for requested in ordered:
        nl = data.find(b'\n', pos)
        if nl < 0:
            return set()
        header = data[pos:nl].decode('ascii', errors='strict')
        pos = nl + 1
        parts = header.split(' ')
        if len(parts) == 2 and parts[1] == 'missing':
            continue
        if len(parts) != 3:
            return set()
        actual_oid, obj_type, size_str = parts
        if actual_oid != requested or obj_type not in ('tag', 'commit', 'tree', 'blob'):
            return set()
        try:
            size = int(size_str)
        except ValueError:
            return set()
        if size < 0 or pos + size + 1 > len(data):
            return set()
        body = data[pos:pos + size]
        if data[pos + size:pos + size + 1] != b'\n':
            return set()
        pos += size + 1
        raw_obj = f'{obj_type} {size}\0'.encode('ascii') + body
        if len(actual_oid) == 40:
            digest = hashlib.sha1(raw_obj).hexdigest()
        elif len(actual_oid) == 64:
            digest = hashlib.sha256(raw_obj).hexdigest()
        else:
            return set()
        if digest != actual_oid:
            return set()
        readable.add(actual_oid)
    if pos != len(data):
        return set()
    return readable


def _repo_exact_tags(ext_repo: Path, needed_refs: set[str] | None = None) -> dict[str, str]:
    """Return `{refs/tags/<name>: <exact_object_oid>}` with verified readable objects from a surviving local repo."""
    out = git_readonly(ext_repo, 'for-each-ref', '--format=%(refname)\t%(objectname)', 'refs/tags').stdout
    raw_tags: dict[str, str] = {}
    for line in out.splitlines():
        if '\t' in line:
            refname, obj_oid = line.split('\t', 1)
            if needed_refs is None or refname in needed_refs:
                raw_tags[refname] = obj_oid
    if not raw_tags:
        return {}
    readable = _repo_readable_objects(ext_repo, set(raw_tags.values()))
    return {refname: oid for refname, oid in raw_tags.items() if oid in readable}


def _remote_live_refs(
    sub_path: Path,
    sub_git_dir: Path,
    removal_scope: tuple[Path, ...],
) -> tuple[list[Path], list[tuple[set[str], dict[str, str]]]]:
    """Collect surviving local remote repos (outside removal_scope) and live network ls-remote maps."""
    local_repos: list[Path] = []
    network_maps: list[tuple[set[str], dict[str, str]]] = []
    remotes = [r.strip() for r in git_readonly(sub_path, 'remote').stdout.splitlines() if r.strip()]
    for remote in remotes:
        url_res = git_readonly(sub_path, 'remote', 'get-url', remote, check=False)
        if url_res.returncode != 0 or not url_res.stdout.strip():
            continue
        url = url_res.stdout.strip()
        local_path = _local_remote_path(url, sub_path)
        if local_path is not None:
            surviving = _surviving_external_repo(local_path, sub_git_dir, removal_scope)
            if surviving is not None:
                local_repos.append(surviving)
            continue
        ls = git_readonly(sub_path, 'ls-remote', '--heads', '--tags', remote, check=False, timeout=15)
        if ls.returncode != 0:
            continue
        commit_tips: set[str] = set()
        exact_tags: dict[str, str] = {}
        for line in ls.stdout.splitlines():
            if '\t' not in line:
                continue
            oid, refname = line.split('\t', 1)
            if refname.startswith('refs/heads/'):
                commit_tips.add(oid)
            elif refname.startswith('refs/tags/'):
                if refname.endswith('^{}'):
                    commit_tips.add(oid)
                else:
                    exact_tags[refname] = oid
                    commit_tips.add(oid)
        network_maps.append((commit_tips, exact_tags))
    return local_repos, network_maps


def _network_retains_commit(sub_path: Path, commit_oid: str, live_tips: set[str]) -> bool:
    if commit_oid in live_tips:
        return True
    for tip in live_tips:
        if git_readonly(sub_path, 'cat-file', '-e', f'{tip}^{{commit}}', check=False).returncode != 0:
            continue
        anc = git_readonly(sub_path, 'merge-base', '--is-ancestor', commit_oid, tip, check=False)
        if anc.returncode == 0:
            return True
    return False


def _alternate_external_repos(sub_git_dir: Path, removal_scope: tuple[Path, ...]) -> list[Path]:
    """Discover surviving external git repos referenced via `<sub_git_dir>/objects/info/alternates`."""
    alternates = sub_git_dir / 'objects' / 'info' / 'alternates'
    if not alternates.is_file() or alternates.is_symlink():
        return []
    found: list[Path] = []
    seen: set[Path] = set()
    try:
        lines = alternates.read_text(encoding='utf-8', errors='surrogateescape').splitlines()
    except OSError:
        return []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        obj_dir = Path(line)
        if not obj_dir.is_absolute():
            obj_dir = sub_git_dir / 'objects' / obj_dir
        repo_candidate = obj_dir.parent
        surviving = _surviving_external_repo(repo_candidate, sub_git_dir, removal_scope)
        if surviving is not None and surviving not in seen:
            seen.add(surviving)
            found.append(surviving)
    return found


def unretained_ref_hazards(
    sub_path: Path,
    sub_git_dir: Path,
    *,
    external_sub_path: Path | None = None,
    removal_scope: tuple[Path, ...] = (),
) -> list[str]:
    """Prove every HEAD/branch commit AND every exact tag ref+object OID is retained outside `removal_scope`.

    Never trusts the candidate submodule's own `refs/remotes/*` (which may be stale and will be
    destroyed with the candidate worktree). Fails closed if external retention cannot be proven.
    """
    head_oid = git_readonly(sub_path, 'rev-parse', '--verify', 'HEAD^{commit}').stdout.strip()

    commit_targets: list[tuple[str, str]] = [('HEAD', head_oid)]
    branch_out = git_readonly(sub_path, 'for-each-ref', '--format=%(refname)\t%(objectname)', 'refs/heads').stdout
    for line in branch_out.splitlines():
        if '\t' in line:
            refname, oid = line.split('\t', 1)
            commit_targets.append((refname, oid))

    tag_targets: list[tuple[str, str]] = []
    tags_out = git_readonly(sub_path, 'for-each-ref', '--format=%(refname)\t%(objectname)', 'refs/tags').stdout
    for line in tags_out.splitlines():
        if '\t' in line:
            refname, obj_oid = line.split('\t', 1)
            tag_targets.append((refname, obj_oid))

    # Source 1 (offline): surviving distinct local stores outside removal_scope
    # (main checkout's matching submodule + any surviving git alternates / mirrors).
    local_external_repos: list[Path] = []
    ext_main = _surviving_external_repo(external_sub_path, sub_git_dir, removal_scope)
    if ext_main is not None:
        local_external_repos.append(ext_main)
    for alt_repo in _alternate_external_repos(sub_git_dir, removal_scope):
        if alt_repo not in local_external_repos:
            local_external_repos.append(alt_repo)

    missing_commits: list[tuple[str, str]] = []
    seen_commit_oids: dict[str, bool] = {}
    for label, oid in commit_targets:
        if oid not in seen_commit_oids:
            seen_commit_oids[oid] = any(_repo_retains_commit(repo, oid) for repo in local_external_repos)
        if not seen_commit_oids[oid]:
            missing_commits.append((label, oid))

    needed_tag_refs = {ref for ref, _ in tag_targets}
    local_ext_tag_maps = [_repo_exact_tags(repo, needed_tag_refs) for repo in local_external_repos] if tag_targets else []
    missing_tags = [
        (ref, oid)
        for ref, oid in tag_targets
        if not any(tmap.get(ref) == oid for tmap in local_ext_tag_maps)
    ]

    if not missing_commits and not missing_tags:
        return []

    # Source 2: surviving local remotes (outside removal_scope) or live network ls-remote.
    local_remotes, network_remotes = _remote_live_refs(sub_path, sub_git_dir, removal_scope)

    for label, oid in missing_commits:
        retained = any(_repo_retains_commit(remote_repo, oid) for remote_repo in local_remotes)
        if not retained:
            retained = any(_network_retains_commit(sub_path, oid, tips) for tips, _ in network_remotes)
        if not retained:
            return [f'unretained local commit on {label} ({oid[:12]})']

    if missing_tags:
        missing_tag_refs = {ref for ref, _ in missing_tags}
        local_remote_tag_maps = [_repo_exact_tags(remote_repo, missing_tag_refs) for remote_repo in local_remotes]
        for refname, obj_oid in missing_tags:
            retained = any(tmap.get(refname) == obj_oid for tmap in local_remote_tag_maps)
            if not retained:
                retained = any(tmap.get(refname) == obj_oid for _, tmap in network_remotes)
            if not retained:
                return [f'unretained local tag {refname} ({obj_oid[:12]})']
    return []


def _inspect_submodules_recursive(
    parent_root: Path,
    parent_git_dir: Path,
    parent_common_dir: Path,
    *,
    prefix: str,
    main_parent_root: Path | None,
    removal_scope: tuple[Path, ...],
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
            lambda: index_flag_hazards(sub_toplevel),
            lambda: stash_hazards(sub_toplevel),
            lambda: unretained_ref_hazards(
                sub_toplevel, sub_git_dir, external_sub_path=ext_sub, removal_scope=removal_scope,
            ),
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
            removal_scope=removal_scope,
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
        overrides = _ambient_git_env_overrides()
        if overrides:
            return [f'ambiguous ambient git environment override(s): {", ".join(overrides)}']
        if worktree_path.is_symlink():
            return ['worktree path is a symlink']
        wt_resolved = worktree_path.resolve(strict=True)
        toplevel, git_dir, common_dir = _repo_paths(wt_resolved)
        if toplevel != wt_resolved:
            return [f'worktree toplevel mismatch ({toplevel} != {wt_resolved})']

        hazards = in_progress_hazards(git_dir)
        if hazards:
            return hazards

        hazards = status_hazards(wt_resolved, allow_top_level_target_dirs=allow_top_level_target_dirs)
        if hazards:
            return hazards

        hazards = index_flag_hazards(wt_resolved)
        if hazards:
            return hazards

        removal_scope = (wt_resolved, git_dir)
        st = wt_resolved.stat()
        visited = {(st.st_dev, st.st_ino)}
        return _inspect_submodules_recursive(
            wt_resolved,
            git_dir,
            common_dir,
            prefix='',
            main_parent_root=main_root,
            removal_scope=removal_scope,
            visited=visited,
        )
    except (SafetyCheckError, OSError) as error:
        return [f'safety check failed: {error}']
