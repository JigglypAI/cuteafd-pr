#!/usr/bin/env python3
"""Prepare an offline placement collector update for review.

Capture each host with inventory --checkout ROOT > HOST.inventory. Pass
the directory of trusted observations and a full target commit to pack.
The tar contains ROLLOUT.json and one copy of each changed collector file
under files/. Prefer a coordinated clean checkout update to applying files.
Verify regenerates the tar byte for byte without extracting it. Neither an
inventory nor a verified package can replace fresh seed readiness reports.
"""
import argparse
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.lib.placement_groups import preflight as gate

COLLECTOR = "scripts/lib/placement_groups/preflight.py"
PATHS = "scripts/lib/cuteafd_paths.py"
FILES = sorted([*gate.GC_FILES, COLLECTOR, PATHS])
CONFIG = "peerswarm.toml"


def git(root, *args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)


def inventory(root):
    head = git(root, "rev-parse", "HEAD")
    files = {}
    for name in [*FILES, CONFIG]:
        path = root / name
        gate.require(path.resolve(strict=True) == path, f"indirect path {path}")
        files[name] = gate.file_sha(path)
    gate.require(git(root, "rev-parse", "HEAD") == head, "checkout changed during inspection")
    return dict(host=socket.gethostname().split(".")[0], head=head.decode().strip(), files=files)


def snapshot(root, commit):
    gate.require(re.fullmatch("[0-9a-f]{40}", commit), "expected full commit")
    gate.require(git(root, "cat-file", "-t", commit) == b"commit\n", f"expected commit {commit}")
    data = {}
    modes = {}
    for line in git(root, "ls-tree", commit, "--", *FILES).decode().splitlines():
        meta, name = line.split("\t")
        mode, kind, oid = meta.split()
        gate.require(kind == "blob" and mode in ("100644", "100755"), f"unexpected mode for {name}")
        data[name] = git(root, "cat-file", "blob", oid)
        modes[name] = int(mode, 8) & 0o777
    gate.require(sorted(data) == FILES, f"incomplete collector at {commit}")
    return data, modes, {name: gate.digest(raw) for name, raw in data.items()}


def package(root, target, directory):
    data, modes, expected = snapshot(root, target)
    pins = {**gate.GC_FILES, COLLECTOR: gate.file_sha(Path(gate.__file__)), PATHS: gate.file_sha(ROOT / PATHS)}
    gate.require(all(expected[k] == v for k, v in pins.items()), "target differs from reviewed collector")
    hosts = gate.required_hosts()
    paths = sorted(directory.glob("*.inventory"))
    gate.require({p.name for p in paths} == {h + ".inventory" for h in hosts}, "incomplete or unknown fleet")
    plans = {}
    baselines = {}
    payload = set()
    for path in paths:
        host = path.stem
        row = gate.load(path.read_bytes())
        gate.require(row["host"] == host, f"wrong inventory for {host}")
        head = row["head"]
        if head not in baselines:
            _, old_modes, old = snapshot(root, head)
            baselines[head] = (old_modes, old)
        old_modes, old = baselines[head]
        files = row["files"]
        gate.require(all(files[name] == old[name] for name in FILES), f"{host}: modified collector")
        gate.require(re.fullmatch("[0-9a-f]{64}", files[CONFIG]), f"{host}: invalid configuration digest")
        changed = [name for name in FILES if old[name] != expected[name] or old_modes[name] != modes[name]]
        plans[host] = dict(head=head, preserve_config_sha256=files[CONFIG], update=changed)
        payload.update(changed)
    manifest = dict(schema=1, target=target, seed_ready=False, hosts=plans, files=expected,
                    modes=modes, baselines={head: files for head, (_, files) in baselines.items()})
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        entries = [("ROLLOUT.json", raw, 0o644)]
        entries.extend(("files/" + name, data[name], modes[name]) for name in sorted(payload))
        for name, content, mode in entries:
            info = tarfile.TarInfo(name)
            info.mode, info.size = mode, len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue(), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inventory")
    inspect.add_argument("--checkout", type=Path, required=True)
    for action in ("pack", "verify"):
        command = commands.add_parser(action)
        command.add_argument("--target", required=True)
        command.add_argument("--inventories", type=Path, required=True)
        command.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "inventory":
            print(json.dumps(inventory(args.checkout.absolute()), sort_keys=True))
            return
        raw, manifest = package(ROOT, args.target, args.inventories)
        if args.action == "pack":
            with args.archive.open("xb") as stream:
                stream.write(raw)
        else:
            gate.require(args.archive.read_bytes() == raw, "rollout package differs from reviewed inputs")
        updates = sorted(h for h, plan in manifest["hosts"].items() if plan["update"])
        print(json.dumps(dict(target=args.target, sha256=gate.digest(raw), updates=updates, seed_ready=False)))
    except (OSError, ValueError, TypeError, LookupError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
