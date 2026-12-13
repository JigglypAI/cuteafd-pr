"""Replay a retained store/gate recording with controlled unit boundaries."""
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.nest import lease_recovery as replay
from scripts.nest import pressure_timeline as psi

FIXTURES = Path(__file__).with_name("fixtures")
SAMPLE = FIXTURES / "nest-maxq-cgroups.jsonl"
ROWS = list(map(json.loads, SAMPLE.read_text().splitlines()))
FIRST = ROWS[0]["utc_us"]
LAST = ROWS[-1]["utc_us"]
NAME = Path(ROWS[0]["cgroups"]["gate"]["path"]).name
OTHER = json.loads((FIXTURES / "nest-maxq-units.jsonl").read_text().splitlines()[1])["USER_UNIT"]


def utc(us):
    return datetime.fromtimestamp(us / 1e6, timezone.utc)


def journal(name, start=FIRST, end=LAST + 1000, marker=replay.UNIT_RESOURCES):
    return [json.dumps({"USER_UNIT": name, "_HOSTNAME": "maxq", "_SOURCE_REALTIME_TIMESTAMP": stamp,
                        "MESSAGE_ID": kind}) for stamp, kind in [(start, replay.UNIT_STARTED), (end, marker)]]


def multiple():
    rows = deepcopy(ROWS)
    for i, row in enumerate(rows):
        scope = row["cgroups"]
        scope["gate2"] = dict(scope["gate"], inode=99, path=str(Path(scope["gate"]["path"]).with_name(OTHER)),
                              total_us={"io.some": i * 500000})
    return rows


def replay_rows(tmp_path, rows, units, start=FIRST, end=LAST + 1000):
    path = tmp_path / "timeline"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    timeline, groups = psi.load_scopes(path)
    return psi.gate_windows(timeline, groups, list(replay.unit_windows(units)), utc(start), utc(end))


def test_retained_store_gate():
    timeline, groups = psi.load_scopes(SAMPLE)
    gate, = psi.gate_windows(timeline, groups, list(replay.unit_windows(journal(NAME))),
                             utc(FIRST), utc(LAST + 1000))
    assert gate["unit"] == NAME and gate["inode"] == 73489
    assert gate["status"] == "measured"
    assert all(metric["intervals"] == 3 for metric in gate["paired_psi"].values())
    io = gate["paired_psi"]["io.some"]
    assert io["gate"]["stall_us"] == 1803
    assert io["store"]["stall_us"] == 2999736
    assert "host" not in io


def test_partial_overlaps_and_read_span(tmp_path):
    rows = multiple()
    # Exclude the leading and trailing intervals on gate2 alone.
    units = journal(NAME) + journal(OTHER, FIRST + 1, LAST + ROWS[-1]["read_us"] - 1)
    gate, second = replay_rows(tmp_path, rows, units)
    assert gate["paired_psi"]["io.some"]["intervals"] == 3
    assert second["paired_psi"]["io.some"]["intervals"] == 1
    assert second["paired_psi"]["io.some"]["gate"]["stall_us"] == 500000
    assert second["paired_psi"]["cpu.some"]["gate"]["stall_us"] is None
    assert second["start"] == utc(FIRST + 1).isoformat()
    for gate in replay_rows(tmp_path, rows, units, start=FIRST + 1, end=LAST):
        assert gate["paired_psi"]["io.some"]["intervals"] == 1


def test_disappearance_and_replacement(tmp_path):
    rows = multiple()
    units = journal(NAME) + journal(OTHER)
    rows[2]["cgroups"]["gate2"].update(inode=None, total_us={})
    first, second = replay_rows(tmp_path, rows, units)
    assert first["paired_psi"]["io.some"]["intervals"] == 3
    assert second["paired_psi"]["io.some"]["intervals"] == 1
    rows[3]["cgroups"]["gate2"]["inode"] = 100
    first, second = replay_rows(tmp_path, rows, units)
    assert first["status"] == "measured"
    assert second["status"] == "gate_replaced" and second["paired_psi"] is None


@pytest.mark.parametrize("units,reason", [
    (journal(OTHER), "no_matching_window"),
    (journal(NAME, end=FIRST, start=FIRST - 1000), "no_matching_window"),
    (journal(NAME)[:1], "incomplete_accounting"),
    (journal(NAME, marker=next(iter(replay.FALLBACK_FINISH))), "incomplete_accounting"),
    (journal(NAME, end=FIRST + 1) + journal(NAME, start=FIRST + 2), "ambiguous_unit"),
])
def test_unverified_units(tmp_path, units, reason):
    gate, = replay_rows(tmp_path, ROWS, units)
    assert gate["status"] == reason and gate["paired_psi"] is None


@pytest.mark.parametrize("failure", ["alias", "duplicate_inode", "missing_role", "changed_path"])
def test_malformed_capture(tmp_path, failure):
    rows = multiple()
    scopes = rows[1]["cgroups"]
    if failure == "alias":
        scopes["gate2"]["path"] = scopes["gate"]["path"]
    elif failure == "duplicate_inode":
        scopes["gate2"]["inode"] = scopes["gate"]["inode"]
    elif failure == "changed_path":
        scopes["gate2"]["path"] += "-replaced"
    else:
        del scopes["gate2"]
    with pytest.raises(ValueError):
        replay_rows(tmp_path, rows, journal(NAME))


def test_report_keeps_host_evidence_independent(tmp_path):
    rows = multiple()
    path = tmp_path / "concurrent.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # Use an explicit test window around the actual readings. The retained
    # sample provides no evidence that a real outage occurred at this time.
    lease = []
    for line, stamp in zip((FIXTURES / "nest-maxq-lease.log.txt").read_text().splitlines(keepends=True)[:2],
                           (FIRST - 1000, FIRST + 3999000)):
        fields = line.split(maxsplit=4)
        fields[0] = fields[3] = utc(stamp).isoformat()
        lease.append(" ".join(fields).replace("after_ms=85568", "after_ms=4000"))
    units = journal(NAME) + journal(OTHER)
    result = replay.report(lease, units, 5000, timeline_path=path, controls_since=utc(FIRST - 8000000))
    event, = result["outages"]
    first, second = event["gate_windows"]
    assert "paired_psi" not in event
    assert all("host_psi" not in gate for gate in event["gate_windows"])
    assert first["paired_psi"]["io.some"]["gate"]["stall_us"] == 1803
    assert second["paired_psi"]["io.some"]["gate"]["stall_us"] == 1500000
    assert all(gate["status"] == "no_matching_window" for gate in event["control"]["gate_windows"])
    assert event["host_psi"] == replay.report(
        lease, [], 5000, timeline_path=SAMPLE
    )["outages"][0]["host_psi"]


@pytest.mark.parametrize("host_only", [False, True])
@pytest.mark.parametrize("controls", [False, True])
def test_reports_without_cgroups(tmp_path, host_only, controls):
    timeline = None
    if host_only:
        timeline = tmp_path / "host.jsonl"
        host_rows = [{key: value for key, value in row.items() if key != "cgroups"} for row in ROWS]
        timeline.write_text("".join(json.dumps(row) + "\n" for row in host_rows))
    lease = (FIXTURES / "nest-maxq-lease.log.txt").read_text().splitlines(keepends=True)
    result = replay.report(lease, [], 5000, timeline_path=timeline,
                           controls_since=utc(0) if controls else None)
    assert result["lease_verdict"] == "wait_exhausted"
    assert "cgroups" not in result
    assert len(result["outages"]) == 4
    for event in result["outages"]:
        assert ("host_psi" in event) == host_only
        assert ("control" in event) == controls
        for window in (event, event.get("control", {})):
            assert "gate_windows" not in window
            assert "paired_psi" not in window
