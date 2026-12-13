"""Exercise job evidence against retained journal records and controlled PSI."""
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest

from scripts.nest import lease_incident as incident
from scripts.nest import lease_recovery
from scripts.tests.test_nest_controls import LEASE, START, UNITS, timeline
from scripts.tests.test_nest_multigate import ROWS

FIXTURES = Path(__file__).with_name("fixtures")
UNIT = json.loads(UNITS[0])["USER_UNIT"]
OTHER = json.loads(UNITS[1])["USER_UNIT"]
SINCE = "2026-12-12T07:00:00Z"
UNTIL = "2026-12-12T07:10:00Z"


@pytest.fixture
def setup(tmp_path, timeline):
    database = tmp_path / "records.db"
    output = tmp_path / "incident"
    logs = tmp_path / "data"
    logs.mkdir()
    header = f"[peerswarm-job #42 {UNIT}] started {SINCE} host=maxq workdir=/test"
    (logs / "job").write_text(header + "\ncpu-gate: resolved child tools: {}\nprivate log text")
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE jobs(id, unit_name, host, command, log_path, started_at, finished_at)")
        db.execute("INSERT INTO jobs VALUES (42,?, 'maxq','scripts/dev/cpu-gate secret','data/job',?,?)",
                   (UNIT, SINCE, UNTIL))
        db.commit()
    (tmp_path / "units").write_text("\n".join([UNITS[0], UNITS[-1]]))
    (tmp_path / "lease").write_text("".join(LEASE[:2]))
    rows = list(map(json.loads, timeline.read_text().splitlines()))
    for i, row in enumerate(rows):
        paths = ROWS[0]["cgroups"]
        path = str(Path(paths["gate"]["path"]).with_name(UNIT))
        row["cgroups"] = {
            "store": dict(paths["store"], total_us={"io.some": i * 100000 + max(0, i - 90) * 100000}),
            "gate": dict(paths["gate"], path=path, total_us={"io.some": i * 100000}),
        }

    def save(gate_run=None, *, mcq=None):
        timeline.write_text("".join(json.dumps(row) + "\n" for row in rows))
        source = ["--gate-run", str(gate_run)] if gate_run else ["--timeline", str(timeline)]
        if mcq:
            source += ["--mcq-events", str(mcq)]
        assert incident.main(["capture", str(output), "--lease", str(tmp_path / "lease"),
                              "--units", str(tmp_path / "units"), "--since", SINCE, "--until", UNTIL,
                              *source, "--database", str(database)]) == 0
        return output

    return save, rows, database


def test_offline_bundle_replay(setup, tmp_path, capsys):
    save, _, database = setup
    bundle = save()
    database.unlink()
    (tmp_path / "data/job").unlink()
    evidence = (bundle / "evidence.json").read_text()
    assert "secret" not in evidence and "private log" not in evidence
    assert incident.main(["replay", str(bundle)]) == 1
    result = json.loads(capsys.readouterr().out)
    event, = result["outages"]
    interval, = event["job_intervals"]
    assert interval["start"] == event["complete_unit_overlaps"][0]["unit_start"]
    assert interval["control_overlap"] and interval["outage_overlap"] and interval["job_id"] == 42
    comparison, = event["gate_comparisons"]
    assert comparison["delta_pp"] == {"io.some": {"store": 10, "gate": 0}}
    assert event["control"]["delta_pp"] == {"io.some": 60}
    assert result["gate_summary"]["outages_with_paired_deltas"] == 1
    (bundle / "units").write_text("")
    with pytest.raises(ValueError, match="changed"):
        incident.replay(bundle, 5000)


@pytest.mark.parametrize("case", ["no_job", "no_journal", "missing_start", "missing_finish",
                                  "fallback", "wrong_header", "no_marker", "other_host", "open"])
def test_incomplete_jobs_never_establish_pairs(setup, tmp_path, case):
    save, _, database = setup
    if case in ("no_job", "other_host"):
        with closing(sqlite3.connect(database)) as db:
            db.execute("DELETE FROM jobs" if case == "no_job" else "UPDATE jobs SET host='local'")
            db.commit()
    elif case == "open":
        (tmp_path / "lease").write_text(LEASE[0])
    elif case in ("wrong_header", "no_marker"):
        path = tmp_path / "data/job"
        path.write_text(path.read_text().replace("#42", "#41") if case == "wrong_header" else
                        path.read_text().splitlines()[0])
    else:
        fallback = UNITS[-1].replace(lease_recovery.UNIT_RESOURCES, next(iter(lease_recovery.FALLBACK_FINISH)))
        rows = {"no_journal": [], "missing_start": [UNITS[-1]], "missing_finish": [UNITS[0]],
                "fallback": [UNITS[0], fallback]}
        (tmp_path / "units").write_text("\n".join(rows[case]))
    result = incident.replay(save(), 5000)
    event, = result["outages"]
    assert not result["gate_summary"]["outages_with_paired_deltas"]
    assert not result["gate_summary"]["outages_with_accounted_cpu_gate"]
    if case == "no_journal":
        assert result["missing_journal"] == [UNIT] and not event["job_intervals"]
    if case in ("no_job", "other_host"):
        assert result["missing_job_records"] == [UNIT]
    if case in ("missing_start", "missing_finish", "fallback", "open"):
        assert event["job_intervals"][0]["outage_overlap"] is None


@pytest.mark.parametrize("case", ["store_replaced", "insufficient_paired_samples", "incomplete_jobs"])
def test_paired_gaps_do_not_inherit_host_deltas(setup, case):
    save, rows, database = setup
    if case == "incomplete_jobs":
        with closing(sqlite3.connect(database)) as db:
            db.execute("INSERT INTO jobs VALUES (43,?,'maxq','other','data/missing',?,NULL)", (OTHER, SINCE))
            db.commit()
    elif case == "store_replaced":
        for row in rows[90:]:
            row["cgroups"]["store"]["inode"] = 9123
    else:
        for row in rows[:80]:
            row["cgroups"]["gate"]["total_us"] = {}
    report = incident.replay(save(), 5000)
    event, = report["outages"]
    if case == "incomplete_jobs":
        assert not event["control"]["delta_pp"]
        assert report["control_summary"]["pairs_with_deltas"] == 0
        assert report["control_summary"]["exclusion_counts"]["incomplete_jobs"] == 1
    comparison, = event["gate_comparisons"]
    assert comparison["excluded"] == case and not comparison["delta_pp"]


@pytest.mark.parametrize("edge", ["control_start", "outage_end"])
def test_nonoverlapping_coordinator_records_do_not_block(setup, edge):
    save, _, database = setup
    event, = lease_recovery.report(LEASE[:2], UNITS, 5000, controls_since=incident.timestamp(SINCE))["outages"]
    limits = (SINCE, event["control"]["start"]) if edge == "control_start" else (event["end"], UNTIL)
    with closing(sqlite3.connect(database)) as db:
        db.execute("INSERT INTO jobs VALUES (43,?,'maxq','other','data/missing',?,?)", (OTHER, *limits))
        db.commit()
    report = incident.replay(save(), 5000)
    assert report["missing_journal"] == [OTHER]
    assert report["gate_summary"]["outages_with_paired_deltas"] == 1


@pytest.mark.parametrize("path", [None, ""])
def test_missing_log_path_preserves_job_without_gate_attribution(setup, path):
    save, _, database = setup
    with closing(sqlite3.connect(database)) as db:
        db.execute("UPDATE jobs SET log_path=?", (path,))
        db.commit()
    result = incident.replay(save(), 5000)
    assert result["job_records"][UNIT]["gate_startup"] == "unavailable"
    event, = result["outages"]
    interval, = event["job_intervals"]
    assert interval["job_id"] == 42 and interval["accounted"] and not interval["cpu_gate"]
    assert event["job_exclusions"] == [{"unit": UNIT, "reason": "unverified_gate"}]
    assert not event["gate_comparisons"] and not event["control"]["delta_pp"]


def write_segments(directory, rows, size, keep, interrupted):
    """Lay out the retained segments of a stopped PSI recording."""
    directory.mkdir()
    run = "f" * 32
    (directory / "recording.json").write_text(json.dumps(dict(run=run, size=size, keep=keep)))
    last = (len(rows) - 1) // size
    for index in range(max(0, last + 1 - keep), last + 1):
        suffix = "jsonl" if index < last else "part" if interrupted else f"final-{len(rows)}"
        with (directory / f"{index:06}.{suffix}").open("w") as stream:
            for i in range(index * size, min((index + 1) * size, len(rows))):
                print(json.dumps(dict(rows[i], run=run, sequence=i)), file=stream)


@pytest.mark.parametrize("case", ["matched", "recorder_error", "partial_after_close",
                                  "truncated", "aborted", "wrong_id", "replaced_run",
                                  "wrong_host", "partial", "rotated", "interrupted", "phase_change"])
def test_gate_phase_coverage(tmp_path, setup, case):
    save, rows, database = setup
    run = tmp_path / "run"
    run.mkdir()
    samples = rows[40:] if case == "partial" else rows
    write_segments(run / "timeline", samples, 60, 2 if case == "rotated" else 3, case == "interrupted")
    identity = json.loads((run / "timeline/recording.json").read_text())["run"]
    marks = []

    def emit(index, **data):
        row = rows[index]
        marks.append(json.dumps(dict(utc_us=row["utc_us"], monotonic_us=row["monotonic_us"], **data)) + "\n")

    emit(0, job_id=43 if case == "wrong_id" else 42, host="raptor" if case == "wrong_host" else "maxq",
         unit=UNIT, run="other" if case == "replaced_run" else identity)
    if case == "phase_change":
        emit(0, phase="head_prepare", edge="start")
        emit(89, phase="head_prepare", edge="end")
    emit(90 if case == "phase_change" else 0, phase="head_test", edge="start")
    emit(-1, phase="head_test", edge="aborted" if case == "aborted" else "end")
    emit(-1, status="interrupted" if case == "aborted" else "closed")
    if case == "truncated":
        marks = marks[:2] + ['{"utc_us":']
    elif case in ("recorder_error", "partial_after_close"):
        emit(-1, error="stop_timeout")
        if case == "partial_after_close":
            marks[-1] = marks[-1][:-3]
    (run / "phases.jsonl").write_text("".join(marks))
    if case in ("replaced_run", "wrong_host"):
        with pytest.raises(SystemExit) as exc:
            save(run)
        assert exc.value.code == 2
        return
    journal = FIXTURES / "nest-maxq-mcq-legacy.jsonl" if case == "matched" else None
    result = incident.replay(save(run, mcq=journal), 5000)
    event, = result["outages"]
    phase = event["phase_match"]
    assert result["gate_run"]["unit"] == UNIT
    assert result["gate_run"]["run"] == identity
    if case == "matched":
        assert event["mcq"]["nearest"]["recovery_minus_event_ns"] == 3893600
        assert phase == {"job_id": 42, "phase": "head_test", "excluded": None}
        assert result["gate_summary"]["outages_with_paired_deltas"] == 1
    else:
        assert not result["gate_summary"]["outages_with_paired_deltas"]
        assert not event["control"]["delta_pp"]
        if case == "rotated":
            assert "outside_retained_timeline" in event["control"]["excluded"]
        elif case == "partial":
            assert "insufficient_samples" in event["control"]["excluded"]
        elif case == "phase_change":
            assert phase["excluded"] == "no_spanning_phase"
        elif case == "wrong_id":
            assert phase["excluded"] == "unverified_phase_job"
        else:
            assert phase["excluded"] == "interrupted_gate"
            if case == "recorder_error":
                assert result["gate_run"]["status"] == "recorder_error"
            elif case == "partial_after_close":
                assert result["gate_run"]["status"] == "interrupted"


def test_optional_recorded_control_uses_bundle_bounds(setup, capsys):
    save, _, _ = setup
    bundle = save()
    assert incident.main(["replay", str(bundle), "--control-window"]) == 1
    control = json.loads(capsys.readouterr().out)["control_window"]
    assert control["history_start"] == incident.timestamp(SINCE).isoformat()
    assert control["history_end"] == incident.timestamp(UNTIL).isoformat()
    assert "outage_or_lease_guard" in control["excluded"]
    assert "control_window" not in incident.replay(bundle, 5000)


def test_mcq_pre_group_lapse(tmp_path, setup):
    _, _, database = setup
    events = tmp_path / "events.jsonl"
    events.write_text((FIXTURES / "nest-maxq-13952.jsonl").read_text())
    units = tmp_path / "empty"
    units.touch()
    bundle = tmp_path / "field"
    assert incident.main([
        "capture", str(bundle), "--lease", str(FIXTURES / "nest-maxq-13952.log.txt"),
        "--since", "2026-12-13T10:15:00Z", "--until", "2026-12-13T10:55:00Z",
        "--units", str(units), "--database", str(database), "--mcq-events", str(events),
    ]) == 0
    events.unlink()
    result = incident.replay(bundle, 5000)
    assert result["lease_verdict"] == "wait_exhausted"
    event, = result["outages"]
    assert event["after_ms"] == 5844
    record = event["mcq"]
    assert record["nearest"]["recovery_minus_event_ns"] == 117606405800
    assert record["last_seal"]["ordinal"] == 1
    assert record["next_timed_group"]["unit"] == "layer-01"
    assert record["next_timed_group"]["done"] == 1
    assert record["timed_overlaps"] == []


def test_mcq_filtered_bundle(setup, tmp_path):
    save, _, _ = setup
    path = tmp_path / "journal"
    legacy = json.loads((FIXTURES / "nest-maxq-mcq-legacy.jsonl").read_text())
    legacy["path"] = "private path"
    path.write_text(json.dumps(legacy) + '\n{"event":"admission","disk":"private path"}\n')
    bundle = save(mcq=path)
    path.unlink()
    assert "private path" not in (bundle / "evidence.json").read_text()
    result = incident.replay(bundle, 5000)
    assert result["mcq_summary"] == {"groups": 1, "untimed_groups": 1}
    event, = result["outages"]
    assert event["mcq"]["timed_overlaps"] is None
    assert event["mcq"]["nearest"]["recovery_minus_event_ns"] == 3893600
    assert event["control"]["delta_pp"] == {"io.some": 60}


@pytest.mark.parametrize("field,value", [("unit", "/private/path"), ("done", False)])
def test_mcq_identity_is_filtered(setup, tmp_path, field, value):
    save, _, _ = setup
    path = tmp_path / "journal"
    row = json.loads((FIXTURES / "nest-maxq-mcq-legacy.jsonl").read_text())
    row[field] = value
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit) as error:
        save(mcq=path)
    assert error.value.code == 2


def test_mcq_pressure_inside_write_only(timeline):
    samples = incident.psi.load(timeline)
    # Use the existing pressure timeline. One nanosecond of uncertainty
    # excludes the first timestamp. The last read would end outside the span.
    first = incident.mcq.stamp_ns(START)
    hit = {"started_ns": first, "event_ns": first + 12_000_000_000, "slack_ns": 1}
    end = START + timedelta(seconds=30)
    result = incident.write_pressure(hit, START, end, samples)
    assert result["excluded"] is None
    assert result["host_psi"]["io.some"]["stall_pct"] == 70
    assert result["host_psi"]["io.some"]["intervals"] == 10
    assert "cpu.some" not in result["host_psi"]
    assert incident.write_pressure(hit, START, end, None)["excluded"] == "no_timeline"
    hit["slack_ns"] = 6_000_000_000
    assert incident.write_pressure(hit, START, end, samples)["excluded"] == "no_common_interval"


def test_boundary_write_preserves_stage_order_after_sorted_json(setup, tmp_path):
    save, _, _ = setup
    row = json.loads((FIXTURES / "nest-maxq-mcq.jsonl").read_text().splitlines()[0])
    # Move the retained write so the lapse starts during file fsync.
    shift = START.timestamp() - 0.001 - row["progress_write"]["started_at"]
    row["time"] += shift
    row["progress_write"]["started_at"] += shift
    journal = tmp_path / "events.jsonl"
    journal.write_text(json.dumps(row))
    report = incident.replay(save(mcq=journal), 5000)
    event, = report["outages"]
    hit, = event["mcq"]["timed_overlaps"]
    assert hit["stage_overlap_ns"]["create_ns"] == [0, 0]
    assert 0 < hit["stage_overlap_ns"]["file_sync_ns"][0] < hit["stages"]["file_sync_ns"]
    assert hit["stage_overlap_ns"]["cleanup_ns"] == [hit["stages"]["cleanup_ns"]] * 2
    assert hit["pressure"]["excluded"] == "insufficient_samples"
    assert report["gate_summary"]["outages_with_paired_deltas"] == 1


def test_capture_pre_group_span_separately(setup, tmp_path):
    save, _, _ = setup
    row = json.loads((FIXTURES / "nest-mcq-pre-group.jsonl").read_text().splitlines()[0])
    # Align the retained CPU example to test a boundary inside capture.
    shift = START.timestamp() - 0.02 - row["pre_group"]["started_at"]
    row["time"] += shift
    row["progress_write"]["started_at"] += shift
    row["pre_group"]["started_at"] += shift
    row["pre_group"]["path"] = "private path"
    journal = tmp_path / "events.jsonl"
    journal.write_text(json.dumps(row))
    bundle = save(mcq=journal)
    assert "private path" not in (bundle / "evidence.json").read_text()
    report = incident.replay(bundle, 5000)
    assert report["mcq_summary"]["pre_groups"] == 1
    event, = report["outages"]
    write, = event["mcq"]["timed_overlaps"]
    hit, = event["mcq"]["pre_group_overlaps"]
    assert hit["event_ns"] == write["started_ns"]
    assert hit["stage_overlap_ns"]["load_ns"] == [0, 0]
    assert 0 < hit["stage_overlap_ns"]["capture_ns"][0] < hit["stages"]["capture_ns"]
    assert hit["stage_overlap_ns"]["first_group_ns"] == [hit["stages"]["first_group_ns"]] * 2
    assert hit["pressure"]["excluded"] == "insufficient_samples"


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_reject_torn_lease_in_capture_and_replay(tmp_path, setup, capsys, cut):
    _, _, database = setup
    lease = tmp_path / "lease"
    original = (FIXTURES / "nest-maxq-13952.log.txt").read_bytes()
    lease.write_bytes(original[:-cut])
    args = ["--lease", str(lease), "--units", str(tmp_path / "units"), "--database", str(database),
            "--since", "2026-12-13T10:15:00Z", "--until", "2026-12-13T10:55:00Z"]
    with pytest.raises(SystemExit) as exc:
        incident.main(["capture", str(tmp_path / "bad"), *args])
    assert exc.value.code == 2
    assert "unterminated lease record" in capsys.readouterr().err
    # A bundle captured by the old reader can have a valid manifest for a torn export.
    lease.write_bytes(original)
    bundle = tmp_path / "old"
    assert incident.main(["capture", str(bundle), *args]) == 0
    (bundle / "lease").write_bytes(original[:-cut])
    (bundle / "manifest.json").write_text(json.dumps(incident.fingerprints(bundle)))
    with pytest.raises(SystemExit) as exc:
        incident.main(["replay", str(bundle)])
    assert exc.value.code == 2
    assert "unterminated lease record" in capsys.readouterr().err


def test_mismatched_lease_is_inconclusive(tmp_path, setup, capsys):
    save, _, _ = setup
    lease = tmp_path / "lease"
    lease.write_text(lease.read_text().replace("after_ms=85568", "after_ms=855"))
    assert incident.main(["replay", str(save())]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["lease_verdict"] == "inconclusive"
    assert result["outages"][0]["clock_mismatch"]
