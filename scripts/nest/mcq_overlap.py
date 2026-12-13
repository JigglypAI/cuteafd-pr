"""Compare recorded maxq lease lapses and one MCQ journal offline.

Run python3 -m scripts.nest.mcq_overlap lease.log events.jsonl. Use the
lease_recovery export format and the same host for both inputs. Completions
can be close even if the write did not overlap. Bounds assume an undisturbed
wall clock and use only the daemon's reported interval (recovery - after_ms
to recovery). The real lease can expire earlier. No interval is inferred for
unfinished writes, missing group events or incomplete lease records.
First-group host timings end at progress_write.started_at. A resumed unit
can start without a preceding seal. Core encoding may run during routing.
Durations include descheduling. Overlap does not identify a cause.
"""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path

from .lease_recovery import outages

STAGES = ("create_ns", "write_flush_ns", "file_sync_ns", "close_replace_ns",
          "directory_sync_ns", "cleanup_ns")
PRE_GROUP = ("transition_ns", "prepare_ns", "core_progress_ns", "load_ns", "capture_ns",
             "encode_setup_ns", "routes_progress_ns", "routes_ns", "core_finish_ns",
             "experts_progress_ns", "first_group_ns")


def unix_ns(value):
    if type(value) not in (int, Decimal) or not 0 <= value < 253402300800:
        raise ValueError("expected Unix seconds")
    return round(value * 1_000_000_000)


def measured(timing, order, finish, number):
    start = unix_ns(timing["started_at"])
    stages = {key: timing.get(key) for key in order}
    if any(type(n) is not int or n < 0 for n in stages.values()):
        raise ValueError(f"invalid stage duration at line {number}")
    slack = finish - start - sum(stages.values())
    if slack < 0:
        raise ValueError(f"stages longer than wall interval at line {number}")
    return dict(started_ns=start, stages=stages, slack_ns=slack)


def groups(lines, *, seals=None, pre_groups=None):
    for number, line in enumerate(lines, 1):
        row = json.loads(line, parse_float=Decimal)
        if row["event"] == "seal" and seals is not None:
            if type(row["ordinal"]) is not int or row["ordinal"] < 0:
                raise ValueError(f"invalid seal ordinal at line {number}")
            seals.append(dict(line=number, ordinal=row["ordinal"], event_ns=unix_ns(row["time"])))
        if row["event"] != "group":
            continue
        finish = unix_ns(row["time"])
        identity = dict(line=number, unit=row["unit"], done=row["done"])
        detail = dict(**identity, event_ns=finish)
        if "progress_write" in row:
            detail.update(measured(row["progress_write"], STAGES, finish, number))
        if "pre_group" in row:
            timing = row["pre_group"]
            if ("started_ns" not in detail or type(row["done"]) is not int or row["done"] != 1
                    or not isinstance(timing, dict) or type(timing.get("after_seal")) is not bool
                    or (not timing["after_seal"] and timing.get("transition_ns") != 0)):
                raise ValueError(f"invalid pre_group at line {number}")
            end = detail["started_ns"]
            span = measured(timing, PRE_GROUP, end, number)
            if pre_groups is not None:
                pre_groups.append(dict(**identity, event_ns=end, after_seal=timing["after_seal"], **span))
        yield detail


def overlap_bounds(start, duration, slack, left, right):
    """The stage starts between start and start + slack, inclusive."""
    def overlap(at):
        return max(0, min(right, at + duration) - max(left, at))

    # Sliding a fixed interval gives a trapezoid. The minimum is at an
    # endpoint and the maximum is limited by both widths and the envelope.
    return [min(overlap(start), overlap(start + slack)),
            max(0, min(duration, right - left, start + slack + duration - left, right - start))]


def compare(rows, left, right, order=STAGES):
    hits = []
    for row in rows:
        if "started_ns" not in row or row["started_ns"] >= right or row["event_ns"] <= left:
            continue
        start, slack = row["started_ns"], row["slack_ns"]
        stages = row["stages"]
        total = overlap_bounds(start, sum(stages.values()), slack, left, right)
        if total[1] == 0:
            continue
        bounds = {}
        # Bundle JSON is sorted by key, not by operation order.
        for stage in order:
            duration = stages[stage]
            bounds[stage] = overlap_bounds(start, duration, slack, left, right)
            start += duration
        hits.append(dict(**row, overlap_ns=total, stage_overlap_ns=bounds))
    return hits


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def stamp_ns(stamp):
    return (stamp - EPOCH) // timedelta(microseconds=1) * 1000


def match(rows, start, end, diagnostic, pre_groups=()):
    result = {"nearest": None, "timed_overlaps": None}
    if pre_groups:
        result["pre_group_overlaps"] = None
    if not end or not rows:
        return result
    right = stamp_ns(end)
    row = min(rows, key=lambda item: abs(item["event_ns"] - right))
    result["nearest"] = dict(**row, recovery_minus_event_ns=right - row["event_ns"])
    if "truncated" not in diagnostic and any("started_ns" in item for item in rows):
        result["timed_overlaps"] = compare(rows, stamp_ns(start), right)
        if pre_groups:
            result["pre_group_overlaps"] = compare(pre_groups, stamp_ns(start), right, PRE_GROUP)
    return result


def summary(rows, pre_groups):
    counts = dict(groups=len(rows), untimed_groups=sum("started_ns" not in row for row in rows))
    if pre_groups:
        counts["pre_groups"] = len(pre_groups)
    return counts


def report(lease, journal):
    pre_groups = []
    rows = list(groups(journal, pre_groups=pre_groups))
    events = []
    for start, end, elapsed, diagnostic in outages(lease):
        events.append(dict(recovery=end.isoformat() if end else None, after_ms=elapsed,
                           **match(rows, start, end, diagnostic, pre_groups), **diagnostic))
    return dict(**summary(rows, pre_groups), outages=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lease", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    try:
        with args.lease.open(newline="") as lease, args.journal.open() as journal:
            print(json.dumps(report(lease, journal), indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
