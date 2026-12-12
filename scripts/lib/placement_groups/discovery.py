"""Discover Python recipe reads and verify them on a restricted read-only projection."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .identity import canonical, parse, relative
from .queries import evaluate
from .sources import File, Tree
from .toolchain import environment

BOOTSTRAP = Path(__file__).with_name("_trace.py")


def _worker_env(build_kind, paths):
    env = environment(build_kind)
    for name, value in env.items():
        for role, path in paths.items():
            value = value.replace(f"<{role}>", str(path))
        env[name] = value
    return env


def _projected(root):
    files = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            files[name] = File("120000", os.readlink(path).encode())
        elif path.is_file():
            files[name] = File("100755" if path.stat().st_mode & 0o111 else "100644", path.read_bytes())
        elif not path.is_dir():
            raise ValueError("unexpected projected source type")
    tree = Tree(files)
    tree.directories.update(p.relative_to(root).as_posix() for p in root.rglob("*")
                            if not p.is_symlink() and p.is_dir())
    return tree


def run(trees, scratch, entry, search, *, build_kind="development", expected=None, timeout=90):
    """One fresh interpreter per recipe. Omit expected only for full-snapshot discovery.

    entry is [repository, source file, callable, positional arguments]. Search roots
    are ordered [repository, directory] pairs. Never fall back to a live source tree.
    """
    repo, path, function, args = entry
    if repo not in trees or not function.isidentifier() or not isinstance(args, list):
        raise ValueError("invalid recipe entry")
    if not relative(path).endswith(".py") or trees[repo].resolve(path)[1] != "file":
        raise ValueError("missing recipe entry")
    if len({canonical(item) for item in search}) != len(search):
        raise ValueError("duplicate import search root")
    for tag, directory in search:
        if tag not in trees or (directory and relative(directory) != directory):
            raise ValueError("invalid import search root")
    inputs = dict(schema=1, entry=entry, search=search)
    selected = {}
    if expected is not None:
        if canonical({**inputs, "queries": expected["queries"]}) != canonical(expected):
            raise ValueError("unreviewed recipe or search order")
        _, selected = evaluate(trees, expected["queries"], build_kind)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="discover-") as tmp:
        roots = {tag: Path(tmp) / tag for tag in ("engine", "fork")}
        work = Path(tmp) / "scratch"
        work.mkdir()
        try:
            for tag, root in roots.items():
                trees[tag].project(root, selected.get(tag))
            payload = dict(**inputs, roots={tag: str(root) for tag, root in roots.items()})
            if expected is not None:
                payload["declared"] = expected["queries"]
            result = subprocess.run([sys.executable, "-B", "-S", "-P", "-c", BOOTSTRAP.read_text()],
                                    cwd=work, input=canonical(payload), capture_output=True, timeout=timeout,
                                    env=_worker_env(build_kind, {**roots, "scratch": work}))
            if result.returncode:
                detail = result.stderr.decode(errors="replace")[-1600:]
                raise ValueError(f"placement dependency discovery failed: {detail}")
            observed = parse(result.stdout)
            declaration = dict(**inputs, queries=observed["queries"])
            if expected is not None and canonical(declaration) != canonical(expected):
                raise ValueError("undeclared or missing recipe dependencies")
            actual = {tag: _projected(root) for tag, root in roots.items()}
            queries = observed["queries"]
            if evaluate(actual, queries, build_kind)[0] != evaluate(trees, queries, build_kind)[0]:
                raise ValueError("projected dependency drift")
            return observed["result"], declaration
        finally:
            for root in roots.values():
                if root.is_dir():
                    root.chmod(0o755)
                    for directory in root.rglob("*"):
                        if not directory.is_symlink() and directory.is_dir():
                            directory.chmod(0o755)


if __name__ == "__main__":
    import argparse
    from .sources import snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", help="full engine commit, default captures working bytes")
    parser.add_argument("--fork-repository", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--build-kind", choices=("development", "release"), default="development")
    parser.add_argument("--entry", required=True, help="JSON [repository, source, callable, arguments]")
    parser.add_argument("--search", default="[]", help="ordered JSON array of [repository, directory] pairs")
    parser.add_argument("--verify", type=Path, help="require a reviewed query declaration")
    args = parser.parse_args()
    snapshot_trees = snapshot(args.root, args.commit, fork_repository=args.fork_repository)
    result, declaration = run(snapshot_trees, args.scratch, parse(args.entry.encode()), parse(args.search.encode()),
                              build_kind=args.build_kind,
                              expected=parse(args.verify.read_bytes()) if args.verify else None)
    print(canonical(declaration).decode())
