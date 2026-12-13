#!/usr/bin/env python3
"""Check fleet GC protection immediately before a grouped placement seed.

Supply the independently reviewed SHA256 of the policy file, a fresh attempt
ID and one trusted preflight.py collect report per configured host. Reports
are unsigned. Transfer them over trusted channels. Offline assembly receipts
cannot stand in for fleet observations.

Alternatively pass --collect NEW_DIRECTORY instead of report paths to collect
in parallel over SSH and save HOST.json files after verification. Run under
the GC account. Each host uses the installed collector in its first reviewed
checkout. All checkouts are inspected. Use the same attempt ID when refreshing
observations for an interrupted journal.

This checks only the GC prerequisite. It neither opens placement stores nor
authorizes a later write. Use placement_seed.dispatch_grouped_seed at dispatch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.lib.placement_groups import preflight
from scripts.lib.placement_seed import check_seed_gc


# Check the deployed collector before running it. A copied coordinator
# collector would hide a partial rollout. Keep the policy off the command line.
PROBE = """
import hashlib, json, pathlib, sys
_, filename, digest, attempt = sys.argv
path = pathlib.Path(filename)
source = path.read_bytes()
if path.resolve(strict=True) != path or hashlib.sha256(source).hexdigest() != digest:
    sys.exit("deployed preflight differs from coordinator")
gate = dict(__file__=filename, __name__="preflight")
exec(compile(source, filename, "exec"), gate)
try:
    policy = gate["load"](sys.stdin.buffer.read())
    print(json.dumps(gate["collect"](policy, attempt)))
except Exception as error:
    sys.exit(str(error))
"""


def collect_host(host, checkout, digest, raw, attempt):
    collector = Path(checkout) / "scripts/lib/placement_groups/preflight.py"
    argv = ["python3", "-IB", "-c", PROBE, str(collector), digest, attempt]
    if host != socket.gethostname().split(".")[0]:
        command = 'export PATH="$HOME/.local/bin:$PATH" && exec ' + shlex.join(argv)
        argv = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
                "-oConnectTimeout=12", host, command]
    try:
        result = subprocess.run(argv, input=raw, capture_output=True, timeout=120)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip() or f"exit {result.returncode}")
        report = preflight.load(result.stdout)
        if not isinstance(report, dict) or report.get("host") != host:
            raise ValueError("unexpected collector host")
        if report.get("offline") or report.get("recorded"):
            raise ValueError("expected live fleet observations")
        return report
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        raise ValueError(f"{host}: {error}") from error


def collect_fleet(policy_path, policy_sha256, attempt, directory):
    raw = policy_path.read_bytes()
    if preflight.digest(raw) != policy_sha256:
        raise ValueError("policy differs from the reviewed SHA256")
    policy = preflight.load(raw)
    preflight.fleet_context(policy, attempt)
    for host, rule in policy.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host) or not rule["checkouts"]:
            raise ValueError(f"invalid collector host or missing checkout for {host}")
    directory.mkdir(mode=0o700)
    digest = preflight.file_sha(Path(preflight.__file__))
    with ThreadPoolExecutor(max_workers=len(policy)) as pool:
        tasks = [pool.submit(collect_host, host, rule["checkouts"][0], digest, raw, attempt)
                 for host, rule in policy.items()]
        failures = [str(task.exception()) for task in tasks if task.exception() is not None]
        if failures:
            raise ValueError("\n".join(failures))
        reports = [task.result() for task in tasks]
    preflight.verify(policy, attempt, reports)
    paths = []
    for report in reports:
        path = directory / (report["host"] + ".json")
        with path.open("x") as stream:
            json.dump(report, stream, sort_keys=True)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--collect", type=Path, metavar="NEW_DIRECTORY")
    parser.add_argument("reports", type=Path, nargs="*")
    args = parser.parse_args()
    if bool(args.reports) == bool(args.collect):
        parser.error("supply either report paths or --collect NEW_DIRECTORY")
    try:
        reports = args.reports or collect_fleet(args.policy, args.policy_sha256, args.attempt, args.collect)
        result = check_seed_gc(args.policy, args.policy_sha256, args.attempt, reports)
    except (OSError, ValueError, TypeError, LookupError, AttributeError) as error:
        parser.error(f"placement seed GC readiness blocked: {error}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
