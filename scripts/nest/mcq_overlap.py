"""Compare recorded maxq lease lapses and one MCQ journal offline.

Run python3 -m scripts.nest.mcq_overlap lease.log events.jsonl. Use the
lease_recovery export format and the same host for both inputs. Completions
can be close even if the write did not overlap. Bounds assume an undisturbed
wall clock and use only the daemon's reported interval (recovery - after_ms
to recovery). The real lease can expire earlier. No interval is inferred for
unfinished writes, missing group events or incomplete lease records.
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


def unix_ns(value):
    if type(value) not in (int, Decimal) or not 0 <= value < 253402300800:
        raise ValueError("expected Unix seconds")
    return round(value * 1_000_000_000)


def groups(lines, *, seals=None):
    for number, line in enumerate(lines, 1):
        row = json.loads(line, parse_float=Decimal)
        if row["event"] == "seal" and seals is not None:
            if type(row["ordinal"]) is not int or row["ordinal"] < 0:
                raise ValueError(f"invalid seal ordinal at line {number}")
            seals.append(dict(line=number, ordinal=row["ordinal"], event_ns=unix_ns(row["time"])))
        if row["event"] != "group":
            continue
        finish = unix_ns(row["time"])
        detail = dict(line=number, unit=row["unit"], done=row["done"], event_ns=finish)
        if "progress_write" in row:
            timing = row["progress_write"]
            start = unix_ns(timing["started_at"])
            stages = {key: timing[key] for key in STAGES}
            if any(type(n) is not int or n < 0 for n in stages.values()):
                raise ValueError(f"invalid stage duration at line {number}")
            slack = finish - start - sum(stages.values())
            if slack < 0:
                raise ValueError(f"write longer than wall interval at line {number}")
            detail.update(started_ns=start, stages=stages, slack_ns=slack)
        yield detail


def overlap_bounds(start, duration, slack, left, right):
    """The stage starts between start and start + slack, inclusive."""
    def overlap(at):
        return max(0, min(right, at + duration) - max(left, at))

    # Sliding a fixed interval gives a trapezoid. The minimum is at an
    # endpoint and the maximum is limited by both widths and the envelope.
    return [min(overlap(start), overlap(start + slack)),
            max(0, min(duration, right - left, start + slack + duration - left, right - start))]


def compare(rows, left, right):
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
        for stage in STAGES:
            duration = stages[stage]
            bounds[stage] = overlap_bounds(start, duration, slack, left, right)
            start += duration
        hits.append(dict(**row, overlap_ns=total, stage_overlap_ns=bounds))
    return hits


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def stamp_ns(stamp):
    return (stamp - EPOCH) // timedelta(microseconds=1) * 1000


def match(rows, start, end, diagnostic):
    if not end or not rows:
        return {"nearest": None, "timed_overlaps": None}
    right = stamp_ns(end)
    row = min(rows, key=lambda item: abs(item["event_ns"] - right))
    nearest = dict(**row, recovery_minus_event_ns=right - row["event_ns"])
    hits = None
    if "truncated" not in diagnostic and any("started_ns" in item for item in rows):
        hits = compare(rows, stamp_ns(start), right)
    return {"nearest": nearest, "timed_overlaps": hits}


def report(lease, journal):
    rows = list(groups(journal))
    events = []
    for start, end, elapsed, diagnostic in outages(lease):
        events.append(dict(recovery=end.isoformat() if end else None, after_ms=elapsed,
                           **match(rows, start, end, diagnostic), **diagnostic))
    return dict(groups=len(rows), untimed_groups=sum("started_ns" not in row for row in rows), outages=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lease", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    try:
        with args.lease.open() as lease, args.journal.open() as journal:
            print(json.dumps(report(lease, journal), indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
