"""Unified repo-contained cache/build root resolution for CuteAFD scripts.

When running inside a PeerSwarm-configured repository (including nested peer/task
worktrees under ``<root>/peerswarm.state/peers/<peer>/...``), ephemeral build,
worktree, compiler-cache, WIP, placement-input, and gate-venv storage defaults to
``<root>/peerswarm.state/caches``. Persistent stores (``fidelity``, ``bench``,
``console``, ``instances``, ``~/.config/cuteafd/secrets``) remain under ``~/.cache``
and ``~/.config``.

Unit tests that isolate ``HOME`` or monkeypatch ``Path.home()`` to a temporary
directory outside the repo checkout automatically resolve under that isolated
home's ``.cache/cuteafd`` unless a non-session ``CUTEAFD_CACHE_ROOT`` /
``CUTEAFD_BUILD_ROOT`` override is active.
"""
from __future__ import annotations

import os
from pathlib import Path

_THIS_REPO = Path(__file__).resolve().parents[2]


def _effective_home(env: dict[str, str] | None = None) -> Path:
    if env is None:
        return Path.home().expanduser().resolve()
    raw = env.get('HOME')
    return (Path(raw) if raw else Path.home()).expanduser().resolve()


def _is_stale_session_override(val: str, home: Path) -> bool:
    """Ignore pytest's session-wide `simulated-home*` default when an individual
    test has moved `HOME` / `Path.home()` to its own per-test tmp_path."""
    p = Path(val).expanduser().resolve()
    has_sim = any(part.startswith('simulated-home') for part in p.parts)
    if not has_sim:
        return False
    return not any(part.startswith('simulated-home') for part in home.parts)


def swarm_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path | None:
    environ = os.environ if env is None else env
    explicit = environ.get('PEERSWARM_ROOT')
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / 'peerswarm.toml').is_file():
            return p

    cur = (start or _THIS_REPO).resolve()
    candidates: list[Path] = []
    probe = cur
    while True:
        if (probe / 'peerswarm.toml').is_file():
            candidates.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent

    if not candidates:
        return None
    # Prefer the outermost repo whose peerswarm.state/ encloses `cur`
    for outer in reversed(candidates):
        state = outer / 'peerswarm.state'
        try:
            if cur == state or cur.is_relative_to(state):
                return outer
        except ValueError:
            pass
    return candidates[0]


def cache_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    home = _effective_home(env)
    for key in ('CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES'):
        val = environ.get(key)
        if val and not _is_stale_session_override(val, home):
            return Path(val).expanduser()

    root = swarm_root(start=start, env=environ)
    if root is not None:
        try:
            if root.is_relative_to(home):
                return root / 'peerswarm.state' / 'caches'
        except ValueError:
            pass
    return home / '.cache/cuteafd'


def builds_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    val = environ.get('CUTEAFD_BUILD_ROOT')
    if val:
        # Ignore pytest's session-wide `simulated-home*/builds` default (which differs from
        # `$HOME/.cache/cuteafd/builds` expected by wip-cards/golden-run tests); honor any
        # explicit operator or per-test (`tmp_build_root`) CUTEAFD_BUILD_ROOT override.
        p = Path(val).expanduser().resolve()
        if not any(part.startswith('simulated-home') for part in p.parts):
            return Path(val).expanduser()
    return cache_root(start=start, env=env) / 'builds'
