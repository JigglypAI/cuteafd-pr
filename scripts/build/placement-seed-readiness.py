#!/usr/bin/env python3
"""Check fleet GC protection immediately before a grouped placement seed.

Supply the independently reviewed SHA256 of the policy file, a fresh attempt
ID and one trusted preflight.py collect report per configured host. Reports
are unsigned. Transfer them over trusted channels. Offline assembly receipts
cannot stand in for fleet observations.

This checks only the GC prerequisite. It neither opens placement stores nor
authorizes a later write. Use placement_seed.dispatch_grouped_seed at dispatch.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.lib.placement_seed import check_seed_gc


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        result = check_seed_gc(args.policy, args.policy_sha256, args.attempt, args.reports)
    except (OSError, ValueError, TypeError, LookupError, AttributeError) as error:
        parser.error(f"placement seed GC readiness blocked: {error}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
