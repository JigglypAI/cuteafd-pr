"""2026-12-12 maxq journal excerpts with systemd fields filtered for replay."""
import json
from pathlib import Path

import pytest

from scripts.nest import lease_recovery as replay

FIXTURES = Path(__file__).with_name("fixtures")
LEASE = (FIXTURES / "nest-maxq-lease.log.txt").read_text().splitlines(keepends=True)
UNITS = (FIXTURES / "nest-maxq-units.jsonl").read_text().splitlines()


def test_incident():
    result = replay.report(LEASE, UNITS, 5000)
    assert result["lease_verdict"] == "wait_exhausted"
    events = result["outages"]
    assert [event["after_ms"] for event in events] == [85568, 23403, 109729, 113831]
    jobs = [event["complete_unit_overlaps"] for event in events]
    assert [len(rows) for rows in jobs] == [1, 1, 2, 2]
    assert all("qwen4-k23-607-full" in rows[0]["unit"] for rows in jobs)
    for rows in jobs[2:]:
        assert "inkling650-gate" in rows[1]["unit"]
        assert int(rows[1]["cpu_usage_ns"]) == 2677851834000
        assert rows[1]["io_psi_avg10"] is None


def test_budget_boundary():
    assert replay.report(LEASE, UNITS, 113831)["lease_verdict"] == "wait_exhausted"
    assert replay.report(LEASE, UNITS, 120000)["lease_verdict"] == "within_wait"


@pytest.mark.parametrize("lines", [[], LEASE[:1], LEASE[:-1]])
def test_missing_evidence(lines):
    assert replay.report(lines, UNITS, 120000)["lease_verdict"] == "inconclusive"


@pytest.mark.parametrize("lines", [LEASE[:2] + LEASE[3:], LEASE[::2], LEASE[::-1]])
def test_unpaired_or_disordered(lines):
    with pytest.raises(ValueError):
        replay.report(lines, UNITS, 120000)


def test_job_pressure(tmp_path):
    name = next(json.loads(row)["USER_UNIT"] for row in UNITS if "inkling650" in row)
    path = tmp_path / "gate.log"
    path.write_text(
        f"[peerswarm-job #11810 {name}] started\n"
        "[peerswarm-gate-io] start io some avg10=1.00 avg60=0.50\n"
        "[peerswarm-gate-io] end io.pressure full avg10=0.00 avg60=0.00\n"
    )
    event = replay.report(LEASE, UNITS, 5000, [path])["outages"][-1]
    quant, gate = event["complete_unit_overlaps"]
    assert quant["io_psi_avg10"] is None
    assert gate["io_psi_avg10"] == {"start": {"io.some": 1.0}, "end": {"io.pressure.full": 0.0}}


def test_delayed_journal_and_tracing():
    lines = (FIXTURES / "nest-maxq-delayed.log.txt").read_text().splitlines(keepends=True)
    stalled, delayed = replay.report(lines, UNITS, 5000)["outages"]
    assert stalled["start"] == "2026-12-12T04:18:41.836763+00:00"
    assert stalled["end"] == "2026-12-12T04:21:59.979763+00:00"
    assert stalled["journal_duration_minus_elapsed_ms"] == -198143
    assert stalled["clock_mismatch"] and delayed["clock_mismatch"]
    assert delayed["tracing_start_minus_estimate_ms"] == 12134


def test_source_timestamp_required():
    shifted = [json.dumps(dict(json.loads(row), __REALTIME_TIMESTAMP="0")) for row in UNITS]
    assert replay.report(LEASE, shifted, 5000) == replay.report(LEASE, UNITS, 5000)
    with pytest.raises(KeyError, match="_SOURCE_REALTIME_TIMESTAMP"):
        replay.report(LEASE, [UNITS[0].replace("_SOURCE_REALTIME_TIMESTAMP", "ignored")], 5000)


def test_unmatched_edges():
    result = replay.report(LEASE, [UNITS[0], UNITS[2], UNITS[3]], 5000)
    assert result["units_missing_start"] == 1
    assert result["units_missing_finish"] == 2
    for event in result["outages"]:
        assert not event["complete_unit_overlaps"]
        early, late = event["possible_unit_overlaps"]
        assert early["unit_finish"] is None and late["unit_start"] is None
        assert "inkling671" not in early["unit"] + late["unit"]


def test_restart_retains_incomplete_outage():
    records = LEASE[:1] + [line.replace("[2761221]", "[235]") for line in LEASE[2:]]
    result = replay.report(records, UNITS, 120000)
    assert result["lease_verdict"] == "inconclusive"
    assert result["outages"][0]["truncated"] == "daemon_restart"
    assert result["outages"][0]["end"] is None
    assert result["outages"][-1]["after_ms"] == 113831


@pytest.mark.parametrize("units", [
    [UNITS[0], UNITS[0]],
    [UNITS[0].replace("maxq", "raptor")],
])
def test_invalid_units(units):
    with pytest.raises(ValueError):
        replay.report(LEASE, units, 5000)


@pytest.mark.parametrize("wait", [0, -1])
def test_nonpositive_wait(wait):
    with pytest.raises(ValueError):
        replay.report(LEASE, UNITS, wait)


def test_bad_duration():
    with pytest.raises(ValueError):
        replay.report([LEASE[0], LEASE[1].replace("85568", "unknown")], UNITS, 5000)


def test_bad_gate_logs(tmp_path):
    path = tmp_path / "gate.log"
    path.write_text("")
    with pytest.raises(ValueError, match="missing job unit"):
        replay.report(LEASE, UNITS, 5000, [path])
    name = json.loads(UNITS[1])["USER_UNIT"]
    header = f"[peerswarm-job #11810 {name}] started\n"
    path.write_text(header)
    with pytest.raises(ValueError, match="duplicate job log"):
        replay.report(LEASE, UNITS, 5000, [path, path])
    path.write_text(header + "[peerswarm-gate-io] end io some avg10=1.00\n" * 2)
    with pytest.raises(ValueError, match="duplicate end"):
        replay.report(LEASE, UNITS, 5000, [path])


@pytest.mark.parametrize("lines,wait,code", [(LEASE, 120000, 0), (LEASE, 5000, 1), (LEASE[:1], 5000, 2), (LEASE[1:2], 5000, 1)])
def test_exit_codes(monkeypatch, tmp_path, lines, wait, code):
    lease = tmp_path / "lease.log"
    lease.write_text("".join(lines))
    monkeypatch.setattr("sys.argv", [
        "lease_recovery.py", str(lease), str(FIXTURES / "nest-maxq-units.jsonl"), "--wait-ms", str(wait),
    ])
    assert replay.main() == code


def test_new_pid_recovery_cannot_close_old_outage():
    records = LEASE[:1] + [line.replace("[2761221]", "[235]") for line in LEASE[1:]]
    result = replay.report(records, UNITS, 120000)
    assert result["lease_verdict"] == "inconclusive"
    assert result["outages"][0]["truncated"] == "daemon_restart"
    assert result["outages"][1]["truncated"] == "missing_start_after_restart"
    assert result["outages"][1]["after_ms"] == 85568
    assert len(result["outages"][1]["complete_unit_overlaps"]) == 1
    assert replay.report(records[:2], UNITS, 5000)["lease_verdict"] == "wait_exhausted"
    assert result["outages"][2]["after_ms"] == 23403


def test_unit_finish_fallback():
    lines = (FIXTURES / "nest-maxq-markers.jsonl").read_text().splitlines()
    windows = list(replay.unit_windows(lines))
    assert len(windows) == 4
    by_job = {name.split("-2026")[0]: (finish, usage["finish_source"])
              for name, _, finish, usage in windows}
    assert by_job["peerswarm-cuteafd-inkling650-gate"][1] == "accounting"
    assert by_job["peerswarm-cuteafd-inkling650-twins-gpu"][1] == "failure_result"
    assert by_job["peerswarm-cuteafd-inkling650-rebase-gate"][1] == "stopping"
    assert by_job["peerswarm-cuteafd-inkling650-2210-maxq"][1] == "stopped"
    result = replay.report(LEASE, lines, 5000)
    assert result["units_fallback_finish"] == 3
    assert result["units_missing_finish"] == 0
    assert all(not event["possible_unit_overlaps"] for event in result["outages"])
    assert not result["outages"][0]["complete_unit_overlaps"]


def test_export_starts_during_outage():
    result = replay.report(LEASE[1:], UNITS, 120000)
    assert result["lease_verdict"] == "within_wait"
    first, second, *_ = result["outages"]
    assert first["truncated"] == "export_start"
    assert first["start"] == "2026-12-12T07:05:36.549537+00:00"
    assert first["after_ms"] == 85568
    assert replay.report(LEASE[1:2], UNITS, 5000)["lease_verdict"] == "wait_exhausted"
    assert first["end"] == "2026-12-12T07:07:02.117537+00:00"
    assert second["after_ms"] == 23403


def test_truncated_starts_approximate():
    records = [LEASE[0], LEASE[2].replace("[2761221]", "[235]")]
    events = replay.report(records, UNITS, 120000)["outages"]
    assert [event["truncated"] for event in events] == ["daemon_restart", "export_end"]
    assert all(event["start_approximate"] for event in events)


def test_finish_rank():
    assert replay.finish_rank((1, "stopped")) > replay.finish_rank((2, "stopping"))
    assert replay.finish_rank((1, "failure_result")) > replay.finish_rank((2, "process_exit"))
    assert replay.finish_rank((2, "failure_result")) > replay.finish_rank((1, "stopped"))
    assert replay.finish_rank((2, "stopped")) > replay.finish_rank((1, "failure_result"))


@pytest.mark.parametrize("cut", [1, 2, 3])
@pytest.mark.parametrize("recovery_only", [False, True])
def test_cli_rejects_torn_duration(tmp_path, monkeypatch, capsys, cut, recovery_only):
    lease = tmp_path / "lease"
    rows = (FIXTURES / "nest-maxq-13952.log.txt").read_bytes().splitlines(keepends=True)
    lease.write_bytes((rows[-1] if recovery_only else b"".join(rows))[:-cut])
    monkeypatch.setattr("sys.argv", ["lease_recovery.py", str(lease), str(FIXTURES / "nest-maxq-units.jsonl")])
    with pytest.raises(SystemExit) as exc:
        replay.main()
    assert exc.value.code == 2
    assert "unterminated lease record" in capsys.readouterr().err


@pytest.mark.parametrize("wait", [500, 5000])
def test_cli_mismatched_duration(tmp_path, monkeypatch, capsys, wait):
    lease = tmp_path / "lease"
    text = (FIXTURES / "nest-maxq-13952.log.txt").read_text()
    lease.write_text(text.replace("after_ms=5844", "after_ms=584"))
    monkeypatch.setattr("sys.argv", ["lease_recovery.py", str(lease), str(FIXTURES / "nest-maxq-units.jsonl"),
                                     "--wait-ms", str(wait)])
    assert replay.main() == 2
    result = json.loads(capsys.readouterr().out)
    assert result["lease_verdict"] == "inconclusive"
    assert result["outages"][0]["clock_mismatch"]
    mixed = LEASE + lease.read_text().splitlines(keepends=True)
    assert replay.report(mixed, [], wait)["lease_verdict"] == "wait_exhausted"
