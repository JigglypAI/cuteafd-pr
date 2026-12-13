"""Full recording controls using retained maxq samples and journal excerpts."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts.nest import lease_recovery as lease
from scripts.tests.test_nest_controls import LEASE, SINCE
from scripts.tests.test_nest_multigate import FIRST, LAST, NAME, OTHER, ROWS, SAMPLE, journal, utc


@pytest.fixture
def window(tmp_path):
    rows = deepcopy(ROWS)
    for row in rows:
        gate = row["cgroups"].pop("gate")
        row["cgroups"][NAME] = gate
        row["discovery"] = {"root": str(Path(gate["path"]).parent), "status": "complete"}

    def run(lines=LEASE, units=None, since=SINCE, until=utc(LAST + 3_000_000)):
        path = tmp_path / "timeline"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return lease.report(lines, journal(NAME) if units is None else units, 5000, timeline_path=path,
                            controls_since=since, controls_until=until, control_window=True)

    return rows, run


def test_measured_control_does_not_change_wait_verdict(window):
    rows, run = window
    report = run()
    assert report["lease_verdict"] == "wait_exhausted"
    control = report["control_window"]
    assert control["status"] == "measured_no_logged_outage"
    assert control["lease_status"] == "no_logged_outage"
    assert control["excluded"] == []
    assert control["discovery"]["ticks"] == len(rows)
    assert control["end"] == utc(LAST + rows[-1]["read_us"]).isoformat()
    assert control["store_psi"]["io.some"]["store"]["stall_us"] == 2999736
    assert control["gate_windows"][0]["paired_psi"]["io.some"]["gate"]["stall_us"] == 1803
    assert "delta_pp" not in control


def test_silence_and_unaccounted_gates_are_not_evidence(window):
    _, run = window
    report = run([], units=[])
    control = report["control_window"]
    assert report["lease_verdict"] == "inconclusive"
    assert control["status"] == control["lease_status"] == "inconclusive"
    assert control["excluded"] == ["missing_serving_baseline", "incomplete_gate_accounting"]
    assert control["discovery"]["issues"] == {}
    assert control["unit_issues"] == {"unaccounted_gate": 1}
    assert control["gate_windows"][0]["paired_psi"] is None
    assert control["host_psi"]["cpu.some"]["intervals"] == 3


@pytest.mark.parametrize("kwargs,reason", [
    ({"since": None}, "missing_lease_bounds"),
    ({"until": None}, "missing_lease_bounds"),
    ({"since": utc(FIRST - 1)}, "recovery_predates_history"),
    ({"until": utc(LAST + 2_000_000)}, "outside_lease_history"),
    ({"lines": LEASE[:-1]}, "outage_or_lease_guard"),
])
def test_lease_coverage(window, kwargs, reason):
    _, run = window
    control = run(**kwargs)["control_window"]
    assert control["status"] == control["lease_status"] == "inconclusive"
    assert reason in control["excluded"]


def test_lease_detection_gap(window):
    _, run = window
    fields = LEASE[0].split(maxsplit=4)
    fields[0] = fields[3] = utc(LAST + 1_000_000).isoformat()
    control = run(LEASE + [" ".join(fields)])["control_window"]
    assert "outage_or_lease_guard" in control["excluded"]


def test_last_scan_and_inode_reuse(window):
    rows, run = window
    rows[-1]["discovery"]["status"] = "scan_failed"
    control = run()["control_window"]
    assert control["discovery"]["issues"] == {"scan_failed": 1}
    assert "incomplete_discovery" in control["excluded"]
    assert "insufficient_samples" in control["excluded"]
    assert control["lease_status"] == "no_logged_outage"
    rows[-1]["discovery"]["status"] = "complete"
    rows[-1]["cgroups"]["store"]["inode"] += 1
    control = run()["control_window"]
    assert control["unit_issues"] == {"replaced_cgroup": 1}
    assert "incomplete_discovery" in control["excluded"]


def test_absent_and_static_capture(tmp_path):
    path = tmp_path / "empty"
    path.touch()
    for source, reason in [(None, "no_timeline"), (path, "empty_timeline"), (SAMPLE, "missing_discovery")]:
        result = lease.report([], [], 5000, timeline_path=source, control_window=True)
        assert reason in result["control_window"]["excluded"]
    assert "control_window" not in lease.report([], [], 5000, timeline_path=SAMPLE)
    with pytest.raises(ValueError, match="history bounds"):
        lease.report([], [], 5000, controls_since=SINCE, controls_until=SINCE, control_window=True)


def test_partial_journal_overlap_does_not_cover_first_scan(window):
    _, run = window
    control = run(units=journal(NAME, FIRST + 1))["control_window"]
    assert control["gate_windows"][0]["status"] == "measured"
    assert control["unit_issues"] == {"unaccounted_gate": 1}
    assert "incomplete_gate_accounting" in control["excluded"]
    assert "insufficient_gate_samples" in control["excluded"]


def test_uncertain_prior_recovery(window):
    _, run = window
    changed = LEASE.copy()
    changed[-1] = changed[-1].replace("after_ms=113831", "after_ms=3000")
    assert "uncertain_recovery" in run(changed)["control_window"]["excluded"]


def test_history_shortfalls_include_lease_guard_and_read_span(window):
    rows, run = window
    prior = lease.parse_timestamp(LEASE[-1].split()[3])
    guard = LAST + rows[-1]["read_us"] + 2_000_000
    control = run(since=utc(FIRST), until=utc(guard - 1))["control_window"]
    assert control["lease_coverage"] == {
        "required_since": prior.isoformat(), "required_until": utc(guard).isoformat(),
        "missing_before_us": FIRST - round(prior.timestamp() * 1e6), "missing_after_us": 1,
    }
    exact = run(since=prior, until=utc(guard))["control_window"]
    assert exact["lease_status"] == "no_logged_outage"
    assert exact["lease_coverage"]["missing_before_us"] == exact["lease_coverage"]["missing_after_us"] == 0
    unknown = run([], until=None)["control_window"]["lease_coverage"]
    assert unknown["required_since"] is unknown["missing_before_us"] is unknown["missing_after_us"] is None


@pytest.mark.parametrize("endpoint", [0, 1])
def test_unseen_partial_unit_can_overlap(window, endpoint):
    _, run = window
    partial = journal(OTHER)[endpoint]
    control = run(units=journal(NAME) + [partial])["control_window"]
    assert control["excluded"] == ["incomplete_gate_accounting"]
    assert control["unresolved_gate_units"][0]["unit"] == OTHER
    outside = journal(OTHER, LAST + 1000, LAST + 2000)[0] if not endpoint else journal(OTHER, FIRST - 1, FIRST)[1]
    assert run(units=journal(NAME) + [outside])["control_window"]["excluded"] == []


@pytest.mark.parametrize("jump,reason", [(1_000_000, "missed_tick"), (0, "clock_step")])
def test_successful_scans_can_hide_gap_above_coverage_threshold(window, jump, reason):
    rows, run = window
    # Repeat the retained counters at later ticks to isolate the time gap.
    for i in range(1, 11):
        row = deepcopy(rows[-1])
        row["utc_us"] += 2_000_000 if i == 1 else 1_000_000
        row["monotonic_us"] += 1_000_000 + (jump if i == 1 else 0)
        rows.append(row)
    end = rows[-1]["utc_us"]
    control = run(units=journal(NAME, FIRST, end + 1000), until=utc(end + 3_000_000))["control_window"]
    assert control["discovery"]["issues"] == {}
    assert control["insufficient_samples"] == {"host": [], "store": []}
    assert control["lease_status"] == "no_logged_outage"
    assert control["excluded"] == ["interrupted_sampling"]
    assert control["sampling_gaps"] == [{
        "start_utc_us": LAST, "end_utc_us": LAST + 2_000_000,
        "monotonic_us": 1_000_000 + jump, "reason": reason,
    }]


def test_detection_inside_guard_despite_later_reconstructed_start(window):
    rows, run = window
    guard = LAST + rows[-1]["read_us"] + 2_000_000
    lines = LEASE.copy()
    # The rounded duration places onset exactly on the boundary. The daemon
    # timestamp precedes it by one microsecond, invisible in rounded offsets.
    for line, stamp in zip(LEASE[:2], (guard - 1, guard + 85_568_000)):
        fields = line.split(maxsplit=4)
        fields[0] = fields[3] = utc(stamp).isoformat()
        lines.append(" ".join(fields))
    result = run(lines, until=utc(guard + 90_000_000))
    assert result["outages"][-1]["start"] == utc(guard).isoformat()
    assert result["control_window"]["excluded"] == ["outage_or_lease_guard"]
