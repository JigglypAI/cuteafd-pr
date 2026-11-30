#!/usr/bin/env python3
"""Print kache's local_max_size for a cache directory.

Usage: python3 scripts/build/kache-max-size.py CACHE_DIR

CUTEAFD_KACHE_MAX_SIZE, when set, wins after validation: a positive integer
byte count, or a positive integer with a KiB/MiB/GiB/TiB unit (a subset of
what kache parses). Otherwise the store may use a quarter of the space free on
the filesystem that holds CACHE_DIR, between 30 GiB (the former fixed cap) and
200 GiB, in whole GiB:

    cap = clamp(floor(free / 4 / GiB), 30, 200) GiB

Hosts with terabytes free get 200 GiB, which holds the hardlinked blobs of six
parallel lanes' target dirs without kache's auto-GC evicting warm entries on
every build. A nearly full disk stays near the old 30 GiB. The store's own
growth lowers free space, and the cap tracks a quarter of it, so the cap
settles at a fixed point instead of chasing the disk full.

Callers on the Docker host compute the cap there and pass it into the
container as CUTEAFD_KACHE_MAX_SIZE, so the container never sizes the store
from its own view of the bind mount.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys

GIB = 1 << 30
FLOOR_GIB = 30
CEILING_GIB = 200
FREE_FRACTION = 4  # the store may use 1/FREE_FRACTION of the free space
_SIZE = re.compile(r'(?:[1-9][0-9]*)(?:KiB|MiB|GiB|TiB)?')


def validate(value: str) -> str:
    """VALUE if kache accepts it as local_max_size, else ValueError."""
    if not _SIZE.fullmatch(value):
        raise ValueError(f'CUTEAFD_KACHE_MAX_SIZE must be a positive integer byte count or an integer '
                         f'with a KiB/MiB/GiB/TiB unit (e.g. 200GiB), got {value!r}')
    return value


def default_for_free_bytes(free: int) -> str:
    gib = max(FLOOR_GIB, min(CEILING_GIB, free // FREE_FRACTION // GIB))
    return f'{gib}GiB'


def free_bytes(path: Path) -> int:
    """Space available to this uid on the filesystem that will hold PATH."""
    existing = Path(path).absolute()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    stat = os.statvfs(existing)
    return stat.f_bavail * stat.f_frsize


def resolve(cache_dir: Path | str, env: dict[str, str] | None = None) -> str:
    environ = os.environ if env is None else env
    explicit = environ.get('CUTEAFD_KACHE_MAX_SIZE', '')
    if explicit:
        return validate(explicit)
    return default_for_free_bytes(free_bytes(Path(cache_dir)))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.split('\n\n', 2)[1], file=sys.stderr)
        return 2
    try:
        print(resolve(argv[1]))
    except (ValueError, OSError) as error:
        print(f'error: kache max size: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
