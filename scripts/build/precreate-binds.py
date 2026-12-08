#!/usr/bin/env python3
"""Re-create the host bind sources an existing container needs before `docker start`.

Usage: precreate-binds.py CACHE_ROOT WIP_ROOT < sources (one absolute path per line)

The sources come from the container's own recorded bind mounts, so they are
correct whatever CUTEAFD_* environment the caller has now. Sources under the
cache root or the WIP root are created (mkdir -p) with the cache plan's
filesystem and ownership checks; any other missing source is refused, and an
existing one outside both roots (e.g. the read-only HF mounts) is left alone.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("build_filesystem", Path(__file__).with_name("assert-build-filesystem.py"))
filesystem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(filesystem)


def main() -> int:
    roots = [Path(arg).resolve() for arg in sys.argv[1:3] if arg]
    for line in sys.stdin.read().splitlines():
        if not line:
            continue
        path = Path(line)
        inside = any(path.resolve() == root or root in path.resolve().parents for root in roots)
        if not inside:
            if not path.exists():
                print(f"error: bind source {path} is missing and outside the cache and WIP roots; rerun ./wip.sh --recreate", file=sys.stderr)
                return 1
            continue
        if path.exists() and not path.is_dir():
            continue  # file binds (e.g. the kache wrapper) need no directory
        try:
            filesystem.check_path(str(path))
            if path.exists() and (path.stat().st_uid != os.getuid() or not os.access(path, os.W_OK)):
                raise ValueError(
                    f"directory not owned/writable by host uid {os.getuid()}: {path}; "
                    "choose a fresh WIP instance, or have the user run agent-sudo chown "
                    f"-R {os.getuid()}:{os.getgid()} -- {path} (no automatic chown)"
                )
            path.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
