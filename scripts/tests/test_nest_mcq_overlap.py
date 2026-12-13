"""Filtered maxq MCQ journal and daemon records, 12 and 13 December 2026."""
import json
from pathlib import Path

import pytest

from scripts.nest import mcq_overlap as mcq

FIXTURES = Path(__file__).with_name("fixtures")
LEASE = (FIXTURES / "nest-maxq-mcq.log.txt").read_text().splitlines()
GROUPS = (FIXTURES / "nest-maxq-mcq.jsonl").read_text().splitlines()
LEGACY = (FIXTURES / "nest-maxq-mcq-legacy.jsonl").read_text().splitlines()


def test_close_completion_is_not_timing_evidence():
    lease = (FIXTURES / "nest-maxq-lease.log.txt").read_text().splitlines()
    result = mcq.report(lease, LEGACY)
    assert result["groups"] == result["untimed_groups"] == 1
    first = result["outages"][0]
    assert first["nearest"]["recovery_minus_event_ns"] == 3893600
    assert first["timed_overlaps"] is None


def test_lease_between_groups():
    result = mcq.report(LEASE, GROUPS)
    assert result["groups"] == 2 and result["untimed_groups"] == 0
    event, = result["outages"]
    assert event["after_ms"] == 482
    assert event["nearest"]["recovery_minus_event_ns"] == -100205853200
    assert event["timed_overlaps"] == []


@pytest.mark.parametrize("lease", [LEASE[:1], LEASE[1:]])
def test_incomplete_outage(lease):
    event, = mcq.report(lease, GROUPS)["outages"]
    assert "truncated" in event and event["timed_overlaps"] is None


def test_stage_bounds_from_real_write():
    rows = list(mcq.groups(GROUPS))
    row = rows[0]
    left, right = row["started_ns"], row["event_ns"]
    hit, = mcq.compare(rows, left, right)
    elapsed = sum(row["stages"].values())
    assert hit["overlap_ns"] == [elapsed, elapsed]
    for stage, width in row["stages"].items():
        assert hit["stage_overlap_ns"][stage] == [width, width]
    assert mcq.compare(rows, right, rows[1]["started_ns"]) == []
    possible, = mcq.compare(rows, left, left + row["slack_ns"])
    assert possible["overlap_ns"] == [0, row["slack_ns"]]
    assert possible["stage_overlap_ns"]["file_sync_ns"] == [0, 0]


def test_sliding_bounds_match_all_possible_placements():
    for duration in range(6):
        for slack in range(6):
            for left in range(-2, 12):
                for right in range(left, 13):
                    window = set(range(left, right))
                    lengths = [len(window.intersection(range(at, at + duration))) for at in range(slack + 1)]
                    assert mcq.overlap_bounds(0, duration, slack, left, right) == [min(lengths), max(lengths)]


@pytest.mark.parametrize("value", [-1, False, 1.5, 10**10])
def test_invalid_stage_or_inverted_wall_clock(value):
    row = json.loads(GROUPS[0])
    row["progress_write"]["file_sync_ns"] = value
    with pytest.raises(ValueError, match="line 1"):
        mcq.report(LEASE, [json.dumps(row)])
