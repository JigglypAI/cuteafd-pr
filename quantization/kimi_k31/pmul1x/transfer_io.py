"""Local file boundaries for the offline Kimi expert staging tools."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import tempfile


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_json(data):
    return json.loads(data, object_pairs_hook=unique_object)


@contextmanager
def regular_file(path):
    # Walk the actual directory descriptors. Reject links even in ancestors,
    # and use NONBLOCK so a substituted FIFO cannot stall before fstat.
    path = Path(path).absolute()
    directory = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    fd = os.open("/", directory)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, directory, dir_fd=fd)
            os.close(fd)
            fd = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path.name, flags, dir_fd=fd), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"expected regular file: {path}")
            yield stream
    finally:
        os.close(fd)


def checked_parent(path, protected=()):
    parent = path.parent.resolve(strict=True)
    roots = [Path("/mnt/sparknest"), Path.home() / ".cache", *protected]
    roots += [Path(os.environ[key]) for key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE") if os.environ.get(key)]
    if (any(parent.is_relative_to(root.resolve()) for root in roots)
            or any(p.name in ("placement-inputs", "v4-placement-inputs") or
                   (p.name == "caches" and p.parent.name == "peerswarm.state") or
                   (p / "cuteafd-mc.json").exists() for p in (parent, *parent.parents))):
        raise ValueError(f"protected output directory: {parent}")
    return parent


@contextmanager
def atomic_output(path, protected=()):
    parent = checked_parent(path, protected)
    with tempfile.TemporaryDirectory(prefix=".pmul-pending-", dir=parent) as folder:
        pending = Path(folder) / "payload.pending"
        yield pending
        with pending.open("rb") as verified:
            os.fsync(verified.fileno())
        os.link(pending, parent / path.name)
        fd = os.open(parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

