"""Replay retained #13061 scans 40–43 and the separately queried recovery."""
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts.nest import lease_incident as incident
from scripts.tests.test_nest_controls import LEASE

FIXTURES = Path(__file__).with_name("fixtures")
SAMPLES = FIXTURES / "nest-maxq-13061.jsonl"
PRIOR = FIXTURES / "nest-maxq-13061-prior.log.txt"
SINCE = "2026-12-12T20:00:00Z"
UNTIL = "2026-12-12T22:09:00Z"


def cli(*args):
    return subprocess.run([sys.executable, "-m", "scripts.nest.lease_incident", *args],
                          cwd=FIXTURES.parents[2], capture_output=True, text=True)


@pytest.mark.parametrize("earlier", [False, True])
def test_recording_without_journal_or_continuous_baseline(tmp_path, earlier):
    scans = list(map(json.loads, SAMPLES.read_text().splitlines()))
    units = sorted(scans[0]["cgroups"].keys() - {"store"})
    db_path = tmp_path / "jobs.db"
    logs = tmp_path / "data"
    logs.mkdir()
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE jobs(id, unit_name, host, command, log_path, started_at, finished_at)")
        for job, unit, start, end in [(13056, units[1], "21:58:12", "22:09:14"),
                                      (13062, units[0], "22:03:47", "22:17:43")]:
            path = logs / str(job)
            path.write_text(f"[peerswarm-job #{job} {unit}] started 2026-12-12T{start}Z host=maxq workdir=/test\n"
                            "cpu-gate: resolved child tools: {}\n")
            db.execute("INSERT INTO jobs VALUES (?,?,'maxq','scripts/dev/cpu-gate',?,?,?)",
                       (job, unit, str(path), f"2026-12-12T{start}Z", f"2026-12-12T{end}Z"))
        db.commit()
    empty = tmp_path / "empty"
    empty.touch()
    bundle = tmp_path / "incident"
    prior = ["--prior-recovery", PRIOR] if earlier else []
    saved = cli("capture", bundle, "--database", db_path, "--lease", empty, "--units", empty,
                "--timeline", SAMPLES, "--since", SINCE, "--until", UNTIL, *prior)
    assert saved.returncode == 0, saved.stderr
    db_path.unlink()
    empty.unlink()
    for wait in ("5000", "120000"):
        result = cli("replay", bundle, "--control-window", "--wait-ms", wait)
        assert result.returncode == 2, result.stderr
        report = json.loads(result.stdout)
        assert report["lease_verdict"] == "inconclusive"
        assert report["outages"] == []
        assert report["control_summary"]["candidate_pairs"] == 0
        assert not any(report["gate_summary"].values())
        window = report["control_window"]
        assert window["status"] == window["lease_status"] == "inconclusive"
        reason = "recovery_predates_history" if earlier else "missing_serving_baseline"
        assert window["excluded"] == [reason, "incomplete_gate_accounting", "incomplete_jobs"]
        assert window["lease_coverage"]["missing_before_us"] == (4312406536 if earlier else None)
        assert window["missing_journal"] == units
        assert all(report["job_records"][name]["gate_startup"] == "observed" for name in units)
        assert window["unit_issues"] == {"unaccounted_gate": 2}
        assert all(gate["paired_psi"] is None for gate in window["gate_windows"])
        assert window["store_psi"]["io.full"]["intervals"] == 3
    if earlier:
        (bundle / "prior-recovery").write_text("")
        with pytest.raises(ValueError, match="changed"):
            incident.replay(bundle, 5000, control_window=True)


@pytest.mark.parametrize("line", ["", LEASE[0], "".join(LEASE[:2]), PRIOR.read_text().replace("18:", "20:"),
                                  PRIOR.read_text().replace("18:", "20:", 1)])
def test_reject_invalid_prior_recovery(tmp_path, line):
    path = tmp_path / "earlier"
    path.write_text(line)
    with pytest.raises(ValueError, match="prior recovery"):
        incident.prior_recovery(path, incident.timestamp(SINCE))


def test_torn_prior_recovery(tmp_path):
    path = tmp_path / "prior"
    path.write_bytes(PRIOR.read_bytes()[:-1])
    with pytest.raises(ValueError, match="unterminated lease record"):
        incident.prior_recovery(path, incident.timestamp(SINCE))


@pytest.mark.parametrize("edge", ["before", "overlap", "after"])
def test_job_without_unit_only_blocks_during_recording(tmp_path, edge):
    from scripts.tests.test_nest_multigate import journal, utc

    scans = list(map(json.loads, SAMPLES.read_text().splitlines()))
    first = scans[0]["utc_us"]
    end = scans[-1]["utc_us"] + scans[-1]["read_us"]
    names = scans[0]["cgroups"].keys() - {"store"}
    units = tmp_path / "units"
    units.write_text("\n".join(line for name in names for line in journal(name, first, end)))
    database = tmp_path / "jobs.db"
    start, finish = {"before": (first - 1, first), "overlap": (first, end), "after": (end, end + 1)}[edge]
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE jobs(id, unit_name, host, command, log_path, started_at, finished_at)")
        for index, name in enumerate(sorted(names)):
            db.execute("INSERT INTO jobs VALUES (?,?,'maxq','other',NULL,?,?)",
                       (index, name, utc(first).isoformat(), utc(end).isoformat()))
        db.execute("INSERT INTO jobs VALUES (3,'unseen','maxq','other',NULL,?,?)",
                   (utc(start).isoformat(), utc(finish).isoformat()))
        db.commit()
    earlier = tmp_path / "earlier"
    earlier.write_text(LEASE[-1])
    bundle = tmp_path / "bundle"
    # In this boundary check the continuous export includes the recovery.
    # The separate earlier record must not displace it or enter the verdict.
    saved = cli("capture", bundle, "--database", database, "--lease", PRIOR, "--units", units,
                "--timeline", SAMPLES, "--since", "2026-12-12T18:00:00Z", "--until", UNTIL,
                "--prior-recovery", earlier)
    assert saved.returncode == 0, saved.stderr
    report = incident.replay(bundle, 5000, control_window=True)
    assert len(report["outages"]) == 1 and report["lease_verdict"] == "within_wait"
    assert report["missing_journal"] == ["unseen"]
    window = report["control_window"]
    assert window["lease_coverage"]["missing_before_us"] == 0
    assert window["lease_status"] == "no_logged_outage"
    assert window["missing_journal"] == (["unseen"] if edge == "overlap" else [])
    assert window["status"] == ("inconclusive" if edge == "overlap" else "measured_no_logged_outage")
