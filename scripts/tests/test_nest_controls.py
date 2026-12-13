"""Offline matched-window checks using retained lease and accounting excerpts."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts.nest import lease_recovery as replay

FIXTURES = Path(__file__).with_name("fixtures")
LEASE = (FIXTURES / "nest-maxq-lease.log.txt").read_text().splitlines(keepends=True)
UNITS = (FIXTURES / "nest-maxq-units.jsonl").read_text().splitlines()
SINCE = datetime.fromisoformat("2026-12-12T07:00:00+00:00")
START = datetime.fromisoformat("2026-12-12T07:05:36.549537+00:00")


@pytest.fixture
def timeline(tmp_path):
    path = tmp_path / "pressure.jsonl"
    # io.some increases from 10% to 70%. memory.some lacks baseline
    # readings. cpu.some has just two intervals during the outage.
    with path.open("w") as f:
        for i in range(-90, 87):
            totals = {"io.some": (i + 90) * 100000 + max(0, i) * 600000}
            if i >= 0:
                totals["memory.some"] = i * 7000
            if i <= 2:
                totals["cpu.some"] = 0
            print(json.dumps({
                "host": "maxq", "utc_us": round(START.timestamp() * 1e6) + i * 1000000,
                "monotonic_us": (i + 90) * 1000000, "total_us": totals, "read_us": 20,
            }), file=f)
    return path


def compare(path, lease=LEASE, units=UNITS, since=SINCE):
    return replay.report(lease, units, 5000, timeline_path=path, controls_since=since)["outages"][0]["control"]


def test_matched_pressure(timeline):
    result = compare(timeline)
    assert result["excluded"] == []
    assert result["delta_pp"] == {"io.some": 60}
    assert result["host_psi"]["io.some"]["coverage_pct"] == round(8500 / 85.568, 3)
    assert result["insufficient_samples"]["cpu.some"] == ["outage"]
    assert result["insufficient_samples"]["memory.some"] == ["control"]
    assert result["insufficient_samples"]["memory.full"] == ["outage", "control"]
    assert result["end"] == (START - timedelta(seconds=2)).isoformat()
    assert len(result["spanning_units"]) == 1


@pytest.mark.parametrize("units,reason", [
    ([], "no_spanning_unit"),
    ([UNITS[0]], "incomplete_units"),
    ([UNITS[-1]], "incomplete_units"),
    ([UNITS[0], UNITS[-1], UNITS[3]], "incomplete_units"),
])
def test_unmatched_units(timeline, units, reason):
    result = compare(timeline, units=units)
    assert reason in result["excluded"]
    assert not result["delta_pp"]


def test_job_change(timeline):
    start = json.loads(UNITS[0])
    start["_SOURCE_REALTIME_TIMESTAMP"] = round(START.timestamp() * 1e6)
    result = compare(timeline, units=[json.dumps(start), UNITS[-1]])
    assert "job_change" in result["excluded"]
    assert not result["delta_pp"]


def test_control_overlaps_previous_outage(timeline):
    # Move the second outage to start 8 s after first recovery.
    shifted = [line.replace("07:08:", "07:07:") for line in LEASE[2:4]]
    events = replay.report(LEASE[:2] + shifted, UNITS, 5000,
                           timeline_path=timeline, controls_since=SINCE)["outages"]
    control = events[1]["control"]
    assert "other_outage" in control["excluded"]
    assert not control["delta_pp"]


def test_missing_evidence(timeline):
    assert "no_timeline" in compare(None)["excluded"]
    assert "outside_lease_history" in compare(timeline, since=START)["excluded"]
    assert "incomplete_outage" in compare(timeline, lease=LEASE[:1])["excluded"]
    assert "uncertain_outage_start" in compare(timeline, lease=LEASE[1:2])["excluded"]
    with pytest.raises(ValueError, match="timezone"):
        compare(timeline, since=SINCE.replace(tzinfo=None))
    # Three or more deltas are still insufficient with less than 80% coverage.
    timeline.write_text("\n".join(timeline.read_text().splitlines()[:120]))
    result = compare(timeline)
    assert "insufficient_samples" in result["excluded"]
    assert not result["delta_pp"]


def test_control_schema_and_missing_timeline(timeline, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    full = compare(timeline)
    for path, reason, count in [(None, "no_timeline", None), (empty, "empty_timeline", 0)]:
        report = replay.report(LEASE[:3], UNITS, 5000, timeline_path=path, controls_since=SINCE)
        for event in report["outages"]:
            control = event["control"]
            assert control.keys() == full.keys()
            assert not control["host_psi"] and not control["insufficient_samples"]
            assert not control["delta_pp"]
        assert report["outages"][0]["control"]["spanning_units"]
        assert report["outages"][1]["control"]["start"] is None
        summary = report["control_summary"]
        assert summary["timeline_samples"] == count
        assert summary["excluded_pairs"] == summary["candidate_pairs"] == 2
        assert summary["pairs_with_deltas"] == 0
        assert summary["exclusion_counts"] == {reason: 2, "incomplete_outage": 1}
        assert all(m["unassessed"] == 2 for m in summary["metrics"].values())


def test_control_summary_sampled_vs_comparable(timeline):
    result = replay.report(LEASE, UNITS, 5000, timeline_path=timeline, controls_since=SINCE)
    summary = result["control_summary"]
    assert summary["candidate_pairs"] == 4
    assert summary["pairs_with_deltas"] == 1
    assert summary["excluded_pairs"] == 3
    assert summary["timeline_samples"] == 177
    assert summary["metrics"]["io.some"] == {
        "unassessed": 0, "insufficient_control": 3, "insufficient_outage": 3,
        "both_sampled": 1, "comparable": 1,
    }
    assert summary["metrics"]["memory.some"]["insufficient_control"] == 4
    assert summary["metrics"]["memory.some"]["insufficient_outage"] == 3
    blocked = replay.report(LEASE[:2], UNITS[:1], 5000, timeline_path=timeline, controls_since=SINCE)
    metric = blocked["control_summary"]["metrics"]["io.some"]
    assert metric["both_sampled"] == 1 and metric["comparable"] == 0


def test_no_outages_or_controls():
    assert "control_summary" not in replay.report(LEASE, UNITS, 5000)
    summary = replay.report([], UNITS, 5000, controls_since=SINCE)["control_summary"]
    assert summary["candidate_pairs"] == summary["excluded_pairs"] == summary["pairs_with_deltas"] == 0


@pytest.mark.parametrize("since", ["2026-12-12T07:00:00Z", "2026-12-12T07:00:00z", "2026-12-12T15:00:00+08:00"])
def test_controls_cli(monkeypatch, capsys, since, timeline):
    monkeypatch.setattr("sys.argv", [
        "lease_recovery.py", str(FIXTURES / "nest-maxq-lease.log.txt"),
        str(FIXTURES / "nest-maxq-units.jsonl"), "--controls-since", since,
        "--pressure-timeline", str(timeline),
    ])
    assert replay.main() == 1
    summary = json.loads(capsys.readouterr().out)["control_summary"]
    assert summary["since_utc"] == SINCE.isoformat()
    assert summary["pairs_with_deltas"] == 1


@pytest.mark.parametrize("lines", [[], LEASE])
@pytest.mark.parametrize("since", ["2026-12-12T07:00:00", "2026-12-12T07:00:00Z", "2026-12-12T15:00:00+08:00"])
def test_cli_timezone(tmp_path, lines, since):
    import subprocess
    import sys

    lease = tmp_path / "lease.log"
    lease.write_text("".join(lines))
    result = subprocess.run([
        sys.executable, "-I", replay.__file__, str(lease), str(FIXTURES / "nest-maxq-units.jsonl"),
        "--controls-since", since,
    ], capture_output=True, text=True, timeout=10)
    if since == "2026-12-12T07:00:00":
        assert result.returncode == 2 and not result.stdout
        assert "--controls-since: explicit timezone required" in result.stderr
        with pytest.raises(ValueError, match="timezone"):
            replay.report(lines, UNITS, 5000, controls_since=SINCE.replace(tzinfo=None))
    else:
        assert result.returncode == (1 if lines else 2)
        assert json.loads(result.stdout)["control_summary"]["since_utc"] == SINCE.isoformat()


def test_timezone_error_before_file_access(monkeypatch, capsys, tmp_path):
    missing = str(tmp_path / "absent")
    monkeypatch.setattr("sys.argv", ["lease_recovery.py", missing, missing, "--controls-since", "2026-12-12"])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert error.value.code == 2
    assert "explicit timezone required" in capsys.readouterr().err
