"""Bundle exported maxq journals, optional stopped PSI recording and job evidence.

python3 -m scripts.nest.lease_incident capture NEW_DIR --database WORK/peerswarm.db
    --lease day.log --units units.jsonl --since 2026-12-12T00:00:00Z
    --until 2026-12-12T14:43:00Z [--timeline PATH | --gate-run DIR]
    [--prior-recovery LINE_FILE] [--mcq-events events.jsonl]
python3 -m scripts.nest.lease_incident replay NEW_DIR [--wait-ms 5000] [--control-window]

Use lease_recovery's journal exports. Supply the continuous lease history
bounds and widen unit exports to include full jobs. Capture reads only
the local database and retained files. Replay needs only the bundle.
Keep a separate earlier serving-again line in --prior-recovery to quantify
missing history in --control-window. It never extends the export, changes
the wait verdict or creates an outage. Jobs overlapping the recording
without journal records are reported even when the export is empty.
A matching job header plus a cpu-gate startup marker in the first 128 KiB
confirms a gate ran in the job, not when individual test phases ran.
Alternatively, --gate-run accepts archived experimental PSI recorder runs
containing phases.jsonl and the timeline/ rotation directory. Current
cpu-gate job logs do not contain this format. Replay requires
both windows to fit within one complete phase of the recorded job.
Optionally include a finished maxq MCQ events.jsonl from the same period.
Only group identifiers, seal ordinals, line numbers and timings are saved. Replay
attaches nearest completions, timed write overlaps and (when recorded)
separate pre_group overlaps to each lapse. Null
means unavailable. Empty means no observed overlap among recorded spans.
Host PSI uses only whole sample intervals inside both the lapse and every
possible placement of the span. It is descriptive, independent of job
accounting, and cannot assign pressure to the writer. No lease or control
verdict changes when a journal is supplied.
Coordinator timestamps include waiting and supervision. They can flag
a missing journal interval but never establish execution. Only systemd
accounting defines measured intervals. Host deltas remain guest-wide.
Store/gate comparisons are per job. Never sum concurrent store samples
or interpret correlation as causation. Replay exits as lease_recovery.
"""
import argparse
import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

from . import gate_phases, mcq_overlap as mcq
from . import lease_recovery as lease
from . import pressure_timeline as psi


def timestamp(value):
    stamp = lease.parse_timestamp(value)
    if stamp.utcoffset() is None:
        raise ValueError("expected timezone-aware job timestamp")
    return stamp


def startup(root, path, job_id, unit):
    if not path:
        return "unavailable"
    path = (root / path).resolve()
    if not path.is_relative_to(root / "data") or not path.is_file():
        return "unavailable"
    with path.open("rb") as stream:
        data = stream.read(128 * 1024).decode(errors="replace")
    header = f"[peerswarm-job #{job_id} {unit}] started "
    if not data.startswith(header) or " host=maxq " not in data.partition("\n")[0]:
        return "header_mismatch"
    return "observed" if re.search(r"^cpu-gate: resolved child tools: ", data, re.M) else "unobserved"


def jobs(database, units, since, until):
    # Select just the metadata we need. Do not export command lines or logs.
    database = database.resolve()
    query = """SELECT id, unit_name, started_at, finished_at, log_path,
                      instr(command, 'scripts/dev/cpu-gate') > 0
               FROM jobs WHERE host='maxq' ORDER BY id"""
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(query).fetchall()
    records = {}
    for job_id, unit, begin, finish, path, requested in rows:
        start, end = timestamp(begin), timestamp(finish) if finish else None
        if unit not in units and (start >= until or (end and end <= since)):
            continue
        if end and end < start:
            raise ValueError(f"invalid coordinator interval for job {job_id}")
        records[unit] = {
            "id": job_id, "coordinator_start": begin, "coordinator_finish": finish,
            "gate_command": bool(requested), "gate_startup": startup(database.parent, path, job_id, unit),
        }
    return records


def fingerprints(directory):
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("unexpected symlink in bundle")
        if path.is_file() and path != directory / "manifest.json":
            with path.open("rb") as stream:
                files[str(path.relative_to(directory))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def prior_recovery(path, since):
    with path.open(newline="") as stream:
        lines = list(stream)
    if len(lines) != 1:
        raise ValueError("expected one prior recovery line")
    _, end, _, _ = next(lease.outages(lines))
    if end is None or end >= since or timestamp(lines[0].split()[0]) >= since:
        raise ValueError("prior recovery must precede continuous history")
    return end


def capture(args):
    if args.until <= args.since:
        raise ValueError("invalid history bounds")
    directory = args.directory
    directory.mkdir(mode=0o700)
    timeline = args.timeline
    if args.gate_run:
        shutil.copyfile(args.gate_run / "phases.jsonl", directory / "phases.jsonl")
        timeline = args.gate_run / "timeline"
    for source, name in ((args.units, "units"), (args.lease, "lease"), (timeline, "timeline")):
        if source is None:
            continue
        if name == "timeline" and source.is_dir():
            (directory / name).mkdir()
            for part in source.iterdir():
                if part.is_symlink() or not part.is_file():
                    raise ValueError("unexpected rotation entry")
                shutil.copyfile(part, directory / name / part.name)
        else:
            shutil.copyfile(source, directory / name)
    with (directory / "units").open() as stream:
        names = {row[0] for row in lease.unit_windows(stream)}
    with (directory / "lease").open(newline="") as stream:
        for start, end, _, _ in lease.outages(stream):
            if (end or start) < args.since or (end or start) >= args.until:
                raise ValueError("lease evidence outside requested history")
    if args.prior_recovery:
        shutil.copyfile(args.prior_recovery, directory / "prior-recovery")
        prior_recovery(directory / "prior-recovery", args.since)
    if args.gate_run:
        gate_phases.inspect(directory / "phases.jsonl", directory / "timeline", expected_host="maxq")
    elif timeline:
        psi.load_scopes(directory / "timeline")
    evidence = {"since": args.since.isoformat(), "until": args.until.isoformat(),
                "jobs": jobs(args.database, names, args.since, args.until)}
    if args.mcq_events:
        with args.mcq_events.open() as stream:
            seals = []
            pre_groups = []
            rows = list(mcq.groups(stream, seals=seals, pre_groups=pre_groups))
        for row in rows:
            if (not isinstance(row["unit"], str) or not re.fullmatch(r"layer-[0-9]+", row["unit"])
                    or type(row["done"]) is not int or row["done"] < 1):
                raise ValueError(f"invalid MCQ group identity at line {row['line']}")
        evidence["mcq"] = {"groups": rows, "seals": seals}
        if pre_groups:
            evidence["mcq"]["pre_groups"] = pre_groups
    (directory / "evidence.json").write_text(json.dumps(evidence, sort_keys=True))
    (directory / "manifest.json").write_text(json.dumps(fingerprints(directory), sort_keys=True))


def paired(event, unit):
    """Compare only measured store and job counters for the same unit."""
    control = event["control"]
    if control["excluded"] or unit not in control["spanning_units"]:
        return {}, "unmatched_control"
    windows = []
    for item in (event, control):
        rows = [row for row in item.get("gate_windows", []) if row["unit"] == unit]
        if len(rows) != 1 or rows[0]["status"] != "measured":
            return {}, "missing_paired_window"
        windows.append(rows[0])
    if len(set(windows[0]["store_inodes"] + windows[1]["store_inodes"])) != 1:
        return {}, "store_replaced"
    deltas = {}
    for key in psi.CG_METRICS:
        a, b = (window["paired_psi"][key] for window in windows)
        if all(psi.sufficient(metric, event["after_ms"]) for metric in (a, b)):
            deltas[key] = {role: round(a[role]["stall_pct"] - b[role]["stall_pct"], 3)
                           for role in ("store", "gate")}
    return (deltas, None) if deltas else ({}, "insufficient_paired_samples")


def match_phase(run, joins, left, end):
    unit = run["unit"]
    job = next((row for row in joins if row["unit"] == unit), None)
    if not job or job["job_id"] != run["job_id"] or not job["cpu_gate"] or not job["accounted"]:
        return None, "unverified_phase_job"
    if run["status"] != "closed" or run["rotation"]["interrupted"]:
        return None, "interrupted_gate"
    for phase in run["phases"]:
        if not phase["complete"] or not end:
            continue
        begin, finish = timestamp(phase["start"]), timestamp(phase["end"])
        if timestamp(job["start"]) <= begin <= left < end <= finish <= timestamp(job["finish"]):
            return phase["phase"], None
    return None, "no_spanning_phase"


def correlate(report, records, windows, until):
    journal = {}
    for unit, begin, finish, usage in windows:
        if unit in journal:
            raise ValueError(f"ambiguous journal interval for {unit}")
        journal[unit] = begin, finish, usage["finish_source"]
    missing = records.keys() - journal.keys()
    report["job_records"] = records
    report["missing_job_records"] = sorted(journal.keys() - records.keys())
    report["missing_journal"] = sorted(missing)

    def missing_during(left, limit):
        for unit in sorted(missing):
            job = records[unit]
            finish = job["coordinator_finish"]
            if timestamp(job["coordinator_start"]) < limit and (not finish or timestamp(finish) > left):
                yield unit

    window = report.get("control_window")
    if window and window["start"]:
        window["missing_journal"] = list(missing_during(timestamp(window["start"]), timestamp(window["end"])))
        if window["missing_journal"]:
            window["excluded"].append("incomplete_jobs")
            window["status"] = "inconclusive"

    overlap_count = matched_count = 0
    for event in report["outages"]:
        control = event["control"]
        left = timestamp(control["start"] or event["start"])
        start = timestamp(event["start"])
        end = timestamp(event["end"]) if event["end"] else None
        limit = end or until
        joins = event["job_intervals"] = []
        blockers = event["job_exclusions"] = []
        for unit in missing_during(left, limit):
            blockers.append({"unit": unit, "reason": "missing_journal"})
        for unit, (begin, finish, source) in journal.items():
            if (begin and begin >= limit) or (finish and finish <= left):
                continue
            job = records.get(unit)
            if not job:
                blockers.append({"unit": unit, "reason": "missing_job_record"})
            elif job["gate_command"] and job["gate_startup"] != "observed":
                blockers.append({"unit": unit, "reason": "unverified_gate"})
            accounted = bool(begin and finish and source == "accounting")
            joins.append({
                "unit": unit, "job_id": job["id"] if job else None,
                "start": begin.isoformat() if begin else None, "finish": finish.isoformat() if finish else None,
                "finish_source": source, "accounted": accounted,
                "cpu_gate": bool(job and job["gate_startup"] == "observed"),
                "outage_overlap": bool(finish > start and begin < end) if accounted and end else None,
                "control_overlap": bool(finish > left and begin < timestamp(control["end"]))
                if accounted and control["end"] else None,
            })
        if "gate_run" in report:
            run = report["gate_run"]
            phase, reason = match_phase(run, joins, left, end if control["start"] else None)
            event["phase_match"] = {"job_id": run["job_id"], "phase": phase, "excluded": reason}
            if reason:
                blockers.append({"unit": run["unit"], "reason": reason})
        if blockers:
            control["excluded"].append("incomplete_jobs")
            control["delta_pp"].clear()
        comparisons = event["gate_comparisons"] = []
        for row in joins:
            if not row["cpu_gate"]:
                continue
            deltas, reason = ({}, "incomplete_jobs") if blockers else paired(event, row["unit"])
            comparisons.append({"job_id": row["job_id"], "delta_pp": deltas, "excluded": reason})
        overlap_count += any(row["cpu_gate"] and row["outage_overlap"] for row in joins)
        matched_count += any(row["delta_pp"] for row in comparisons)
    report["gate_summary"] = {"outages_with_accounted_cpu_gate": overlap_count,
                              "outages_with_paired_deltas": matched_count}


def write_pressure(hit, start, end, timeline):
    if timeline is None:
        return {"excluded": "no_timeline"}
    # Earliest possible finish and latest possible start bound the common
    # interior. Round inwards to PSI microseconds and include read latency.
    slack = hit["slack_ns"]
    begin = max(start, mcq.EPOCH + timedelta(microseconds=(hit["started_ns"] + slack + 999) // 1000))
    finish = min(end, mcq.EPOCH + timedelta(microseconds=(hit["event_ns"] - slack) // 1000))
    if begin >= finish:
        return {"excluded": "no_common_interval"}
    metrics = psi.summarize(timeline, begin, finish, strict_end=True)
    elapsed_ms = (finish - begin) / timedelta(milliseconds=1)
    measured = {key: row for key, row in metrics.items() if psi.sufficient(row, elapsed_ms)}
    return {"start": begin.isoformat(), "end": finish.isoformat(), "host_psi": measured,
            "excluded": None if measured else "insufficient_samples"}


def correlate_writes(report, journal, timeline_path):
    timeline = None
    rows = journal["groups"]
    pre_groups = journal.get("pre_groups", [])
    report["mcq_summary"] = mcq.summary(rows, pre_groups)
    for event in report["outages"]:
        start = timestamp(event["start"])
        end = timestamp(event["end"]) if event["end"] else None
        event["mcq"] = mcq.match(rows, start, end, event, pre_groups)
        if end and "truncated" not in event:
            # Bracket pre-group work without inferring that a particular
            # phase ran continuously or that the writer caused a lapse.
            left, right = mcq.stamp_ns(start), mcq.stamp_ns(end)
            event["mcq"]["last_seal"] = max(
                (seal for seal in journal["seals"] if seal["event_ns"] <= left),
                key=lambda seal: seal["event_ns"], default=None)
            event["mcq"]["next_timed_group"] = min(
                (row for row in rows if row.get("started_ns", -1) >= right),
                key=lambda row: row["started_ns"], default=None)
        writes = event["mcq"]["timed_overlaps"] or []
        preparatory = event["mcq"].get("pre_group_overlaps") or []
        for hit in writes + preparatory:
            if abs(event.get("tracing_start_minus_estimate_ms", 0)) > 1000:
                hit["pressure"] = {"excluded": "uncertain_outage_start"}
            else:
                if timeline is None and timeline_path.exists():
                    timeline = psi.load(timeline_path)
                hit["pressure"] = write_pressure(hit, start, end, timeline)


def replay(directory, wait_ms, *, control_window=False):
    if fingerprints(directory) != json.loads((directory / "manifest.json").read_text()):
        raise ValueError("incident bundle changed or incomplete")
    evidence = json.loads((directory / "evidence.json").read_text())
    timeline = directory / "timeline"
    units = (directory / "units").read_text().splitlines()
    prior = directory / "prior-recovery"
    since = timestamp(evidence["since"])
    earlier = prior_recovery(prior, since) if prior.exists() else None
    with (directory / "lease").open(newline="") as stream:
        report = lease.report(stream, units, wait_ms, timeline_path=timeline if timeline.exists() else None,
                              controls_since=since, control_window=control_window, prior_recovery=earlier,
                              controls_until=timestamp(evidence["until"]) if control_window else None)
    if "mcq" in evidence:
        correlate_writes(report, evidence["mcq"], timeline)
    markers = directory / "phases.jsonl"
    if markers.exists():
        report["gate_run"] = gate_phases.inspect(markers, timeline, expected_host="maxq")
    correlate(report, evidence["jobs"], lease.unit_windows(units), timestamp(evidence["until"]))
    report["control_summary"] = psi.control_summary(
        report["outages"], report["control_summary"]["timeline_samples"], timestamp(evidence["since"])
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("capture")
    for name in ("lease", "units", "database"):
        save.add_argument("--" + name, type=Path, required=True)
    save.add_argument("--prior-recovery", type=Path)
    save.add_argument("--mcq-events", type=Path)
    source = save.add_mutually_exclusive_group()
    source.add_argument("--timeline", type=Path)
    source.add_argument("--gate-run", type=Path, help="archived PSI recorder directory with phases.jsonl")
    for name in ("since", "until"):
        save.add_argument("--" + name, type=lease.parse_controls_since, required=True)
    read = commands.add_parser("replay")
    for mode in (save, read):
        mode.add_argument("directory", type=Path)
    read.add_argument("--wait-ms", type=int, default=5000)
    read.add_argument("--control-window", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            capture(args)
            return 0
        result = replay(args.directory, args.wait_ms, control_window=args.control_window)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return {"within_wait": 0, "wait_exhausted": 1, "inconclusive": 2}[result["lease_verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
