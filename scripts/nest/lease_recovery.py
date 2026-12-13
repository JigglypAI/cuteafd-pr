"""Replay maxq SparkNest lease outages against PeerSwarm user units offline.

Export on maxq with journalctl --since/--until, widening the unit window to
include whole jobs. Use the following additional journalctl arguments.

  -q -t sparknestd -g 'serving again|not serving:' -o short-iso-precise --utc
  -q --user -g peerswarm-cuteafd -o json --output-fields=USER_UNIT,CPU_USAGE_NSEC,MEMORY_PEAK,MESSAGE_ID,_HOSTNAME,_SOURCE_REALTIME_TIMESTAMP

Run lease_recovery.py lease.log units.jsonl [--job-log PATH ...].
Preserve the final newline on every journalctl lease record. A torn
after_ms can look like a valid shorter duration.
Optionally add --pressure-timeline PATH from a maxq PSI capture for
host stall percentages over measured intervals and uncovered UTC ranges.
Pass the whole directory for rotated recordings. Incomplete tail records
are discarded only from the last active segment. Control pairs crossing
a discarded prefix or interrupted tail are excluded.
gate_windows pairs store and gate deltas separately for each selected
unit inside its exact journal accounting and outage/control boundaries.
Overlapping gates can share store samples. Never sum them. With one gate,
paired_psi also describes raw cgroup readings without journal attribution.
Host PSI and control deltas remain guest-wide and cannot identify a gate.
Use --control-window to summarize the retained PSI span independently of
outages. Pass --controls-since and --controls-until for the continuous lease
export, including a preceding serving-again transition and two seconds after
the last read. An empty export cannot establish a serving baseline. Complete
gate discovery and unit accounting are checked separately. The report lists
missing lease history in microseconds, interrupted sampling and unresolved
gate units. Unknown bounds are null. A gap between scans can hide a gate
even when aggregate pressure coverage is sufficient. This diagnostic
does not change the lease verdict or establish service health or causation.
For dynamic captures, discovery issues across the comparison window exclude
host deltas. Missing cgroups and failed scans contribute no paired samples.
Use --controls-since with the timezone-aware start of continuous lease
history to compare each outage to the preceding equal-duration window,
leaving a 2 s lease gap. Both windows must have the same fully accounted
jobs. Each metric requires at least three deltas and 80% UTC coverage in
each window. delta_pp is outage minus control in percentage points.
Without a timeline, --controls-since audits window and job eligibility
only. control_summary.timeline_samples is null for absent input and zero
for an empty file. Exclusion reasons may overlap. Only comparable metrics
have deltas. These comparisons cannot establish causation or host health.
Exit 0 for measured lapses shorter than the wait with none open, 1 for a
confirmed overrun, 2 for inconclusive evidence or invalid input. A clock
mismatch cannot establish either result for that lapse. An independent
confirmed overrun still exhausts the wait. This tests the lease
budget only. A read can still fail or exhaust its budget before recovery.
after_ms starts at detection. Lease expiry and read failures may precede the
reported start by about one lease period (default 2 s). No margin is added.
CPU and memory are unit totals, excluding work outside the cgroup such as
container workloads. Overlap does not imply that the job caused a stall. PSI
snapshots bracket the job, so they cannot establish pressure at outage onset.
Without accounting, use the latest stopped or failure result as the finish.
If neither is available, shutdown may continue beyond the last exit or
stopping signal used as an estimate.
"""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

UNIT_STARTED = "39f53479d3a045ac8e11786248231fbf"
UNIT_RESOURCES = "ae8f7b866b0347b9af31fe1c80b127c0"

FALLBACK_FINISH = {
    "98e322203f7a4ed290d09fe03c09fe15": "process_exit",
    "d9b373ed55a64feb8242e02dbe79a49c": "failure_result",
    "9d1aaa27d60140bd96365438aad20286": "stopped",
    "de5b426a63be47a7b6ac3eaac82e2f6f": "stopping",
}


def parse_timestamp(value):
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def parse_controls_since(value):
    parsed = parse_timestamp(value)
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("explicit timezone required, e.g. Z or +08:00")
    return parsed


def outages(lines, *, include_detection=False):
    pending = None
    previous = None
    for index, line in enumerate(lines):
        if not line.endswith("\n"):
            raise ValueError(f"unterminated lease record at line {index + 1}")
        stamp, host, process, message = line.split(maxsplit=3)
        when = parse_timestamp(stamp)
        if host != "maxq" or not re.fullmatch(r"sparknestd\[\d+\]:", process) or when.tzinfo is None:
            raise ValueError("expected maxq sparknestd short-iso-precise log")
        if previous and when < previous:
            raise ValueError("lease records out of order")
        previous = when
        traced = parse_timestamp(message.split()[0])
        if traced.tzinfo is None:
            raise ValueError("missing tracing timezone")
        restarted = pending is not None and pending[1] != process
        if restarted:
            yield pending[0], None, None, {"truncated": "daemon_restart", "start_approximate": True}
            pending = None
        if "not serving: could not confirm with the cluster within the lease" in message:
            if pending:
                raise ValueError("duplicate outage or missing recovery")
            pending = traced, process, when
        elif "serving again: the cluster confirmed this host's lease" in message:
            match = re.search(r"\bafter_ms=(\d+)\s*$", message)
            if not match or (not pending and index != 0 and not restarted):
                raise ValueError("unpaired or malformed lease recovery")
            # journald can receive both records at once after a long stall.
            elapsed = int(match[1])
            start = traced - timedelta(milliseconds=elapsed)
            if not pending:
                # The daemon still measures the full lapse when its start
                # falls outside the export or belongs to a new process.
                reason = "export_start" if index == 0 else "missing_start_after_restart"
                yield start, traced, elapsed, {"truncated": reason}
                continue
            trace_gap = round((pending[0] - start).total_seconds() * 1000)
            journal_gap = round((when - pending[2]).total_seconds() * 1000) - elapsed
            yield start, traced, elapsed, {
                **({"detected_at": pending[0].isoformat()} if include_detection else {}),
                "tracing_start_minus_estimate_ms": trace_gap,
                "journal_duration_minus_elapsed_ms": journal_gap,
                "clock_mismatch": max(abs(trace_gap), abs(journal_gap)) > 1000,
            }
            pending = None
        else:
            raise ValueError("unexpected lease record")
    if pending:
        yield pending[0], None, None, {"truncated": "export_end", "start_approximate": True}


def finish_rank(candidate):
    when, source = candidate
    return source in ("stopped", "failure_result"), when


def unit_windows(lines):
    starts = {}
    fallback = {}
    for row in map(json.loads, lines):
        if row["_HOSTNAME"] != "maxq":
            raise ValueError("expected maxq unit journal")
        name = row.get("USER_UNIT", "")
        if not name.startswith("peerswarm-cuteafd-"):
            continue
        marker = row.get("MESSAGE_ID")
        if marker not in (UNIT_STARTED, UNIT_RESOURCES) and marker not in FALLBACK_FINISH:
            continue
        when = datetime.fromtimestamp(int(row["_SOURCE_REALTIME_TIMESTAMP"]) / 1e6, timezone.utc)
        if marker == UNIT_STARTED:
            if name in starts:
                raise ValueError(f"duplicate start for {name}")
            starts[name] = when
        elif marker in FALLBACK_FINISH:
            candidate = when, FALLBACK_FINISH[marker]
            if name not in fallback or finish_rank(candidate) > finish_rank(fallback[name]):
                fallback[name] = candidate
        else:
            fallback.pop(name, None)
            start = starts.pop(name, None)
            if start and when <= start:
                raise ValueError("invalid unit accounting interval")
            yield name, start, when, {
                "finish_source": "accounting",
                "cpu_usage_ns": row.get("CPU_USAGE_NSEC"),
                "memory_peak_bytes": row.get("MEMORY_PEAK"),
            }
    for name, (finish, source) in fallback.items():
        start = starts.pop(name, None)
        if start and finish < start:
            raise ValueError("invalid unit fallback interval")
        yield name, start, finish, {"finish_source": source}
    for name, start in starts.items():
        yield name, start, None, {"finish_source": None}


def pressure(path):
    """Extract only host and cgroup PSI from a supervised gate log."""
    with path.open(errors="replace") as lines:
        header = re.match(r"\[peerswarm-job #\d+ (peerswarm-cuteafd-\S+\.service)\]", next(lines, ""))
        if not header:
            raise ValueError(f"missing job unit in {path}")
        snapshots = {}
        for line in lines:
            match = re.match(
                r"\[peerswarm-gate-io\] (start|end) (io|io\.pressure) (some|full) avg10=(\d+\.\d+)\b",
                line,
            )
            if match:
                edge, scope, kind, value = match.groups()
                key = f"{scope}.{kind}"
                if key in snapshots.setdefault(edge, {}):
                    raise ValueError(f"duplicate {edge} {key} in {path}")
                snapshots[edge][key] = float(value)
        return header[1], snapshots or None


def outside_retention(rotation, stamps, begin, finish):
    if begin is None or finish is None:
        # compare_control already excludes incomplete outages without a pair.
        return False
    if not stamps:
        return True
    lost_start = rotation["first_sequence"] > 0 and round(begin.timestamp() * 1e6) < stamps[0]
    lost_end = rotation["interrupted"] and round(finish.timestamp() * 1e6) > stamps[-1]
    return lost_start or lost_end


def report(lease, units, wait_ms, logs=(), timeline_path=None, controls_since=None, *, offline=False,
           control_window=False, controls_until=None, prior_recovery=None):
    if wait_ms <= 0:
        raise ValueError("wait must be positive")
    timeline = None
    groups = {}
    rotation = {}
    if controls_since is not None and controls_since.utcoffset() is None:
        raise ValueError("controls-since needs a timezone")
    if controls_until is not None:
        if not control_window or controls_until.utcoffset() is None:
            raise ValueError("controls-until needs --control-window and a timezone")
        if controls_since is not None and controls_until <= controls_since:
            raise ValueError("invalid lease history bounds")
    if timeline_path or controls_since is not None or control_window:
        if __package__:
            from . import pressure_timeline
        else:
            # Direct invocation under python -I excludes the script directory.
            import importlib.util
            source = Path(__file__).resolve().with_name("pressure_timeline.py")
            spec = importlib.util.spec_from_file_location("pressure_timeline", source)
            pressure_timeline = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(pressure_timeline)
        if timeline_path:
            timeline, groups = pressure_timeline.load_scopes(
                timeline_path, expected_host="offline" if offline else "maxq", rotation_info=rotation
            )
    dynamic = bool(groups and "discovery" in groups["store"])
    windows = sorted(unit_windows(units), key=lambda window: window[1] or window[2])
    psi = {}
    for path in logs:
        name, snapshot = pressure(path)
        if name in psi:
            raise ValueError(f"duplicate job log for {name}")
        psi[name] = snapshot
    events = []
    exceeded = False
    lapses = list(outages(lease, include_detection=control_window))
    for index, (start, end, elapsed, diagnostics) in enumerate(lapses):
        overlaps = []
        possible = []
        complete = start is not None and end is not None
        if complete:
            for name, begin, finish, usage in windows:
                if (begin and begin >= end) or (finish and finish <= start):
                    continue
                target = overlaps if begin and finish else possible
                target.append({
                    "unit": name,
                    "unit_start": begin.isoformat() if begin else None,
                    "unit_finish": finish.isoformat() if finish else None,
                    **usage, "io_psi_avg10": psi.get(name),
                })
        if timeline is not None:
            diagnostics["host_psi"] = pressure_timeline.summarize(timeline, start, end) if complete else None
        if groups:
            diagnostics["gate_windows"] = pressure_timeline.gate_windows(timeline, groups, windows, start, end)
            if dynamic:
                diagnostics["discovery"] = pressure_timeline.discovery_summary(
                    timeline, groups, windows, start, end
                ) if complete else None
            elif len(groups) == 2:
                diagnostics["paired_psi"] = (
                    pressure_timeline.summarize(timeline, start, end, groups=groups) if complete else None
                )
        if controls_since is not None:
            diagnostics["control"] = pressure_timeline.compare_control(
                timeline, controls_since, lapses, index, windows
            )
            control = diagnostics["control"]
            left = parse_timestamp(control["start"]) if control["start"] else None
            right = parse_timestamp(control["end"]) if control["end"] else None
            if rotation:
                stamps = timeline[0]
                control_cut = outside_retention(rotation, stamps, left, right)
                outage_cut = outside_retention(rotation, stamps, start, end)
                if control_cut or outage_cut:
                    control["excluded"].append("outside_retained_timeline")
                    control["delta_pp"].clear()
            if groups:
                control["gate_windows"] = pressure_timeline.gate_windows(timeline, groups, windows, left, right)
                if dynamic:
                    control["discovery"] = pressure_timeline.discovery_summary(
                        timeline, groups, windows, left, right
                    ) if left else None
                    if left and any(
                        item["discovery"]["issues"]
                        or any(gate["status"] != "measured" for gate in item["gate_windows"])
                        for item in (diagnostics, control)
                    ):
                        control["excluded"].append("incomplete_discovery")
                        control["delta_pp"].clear()
                elif len(groups) == 2:
                    control["paired_psi"] = pressure_timeline.summarize(
                        timeline, left, right, groups=groups
                    ) if left else None
        if elapsed is not None and elapsed >= wait_ms and not diagnostics.get("clock_mismatch"):
            exceeded = True
        events.append({
            "start": start.isoformat() if start else None,
            "end": end.isoformat() if end else None,
            "after_ms": elapsed, **diagnostics,
            "complete_unit_overlaps": overlaps if complete else None,
            "possible_unit_overlaps": possible if complete else None,
        })
    verdict = "inconclusive"
    if exceeded:
        verdict = "wait_exhausted"
    elif events and all(event["after_ms"] is not None and not event.get("clock_mismatch") for event in events):
        verdict = "within_wait"
    result = {
        "lease_verdict": verdict, "wait_ms": wait_ms,
        "units_missing_start": sum(row[1] is None for row in windows),
        "units_missing_finish": sum(row[2] is None for row in windows),
        "units_fallback_finish": sum(row[3]["finish_source"] in FALLBACK_FINISH.values() for row in windows),
        "outages": events,
    }
    if control_window:
        result["control_window"] = pressure_timeline.recorded_control(
            timeline, groups, windows, lapses, controls_since, controls_until, prior_recovery=prior_recovery
        )
    if rotation:
        result["rotation"] = rotation
    if groups:
        result["cgroups"] = {
            role: {
                "path": group["path"],
                "samples": len(group["samples"]),
                "readable": sum(bool(values) for _, values in group["samples"]),
                "inodes": sorted({inode for inode, _ in group["samples"] if inode is not None}),
            } for role, group in groups.items()
        }
    if dynamic:
        result["discovery"] = pressure_timeline.discovery_summary(timeline, groups, windows)
    if controls_since is not None:
        samples = len(timeline[0]) if timeline is not None else None
        result["control_summary"] = pressure_timeline.control_summary(events, samples, controls_since)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lease", type=Path)
    parser.add_argument("units", type=Path)
    parser.add_argument("--wait-ms", type=int, default=5000)
    parser.add_argument("--job-log", type=Path, action="append", default=[])
    parser.add_argument("--pressure-timeline", type=Path)
    parser.add_argument("--controls-since", type=parse_controls_since, metavar="ISO_TIMESTAMP")
    parser.add_argument("--control-window", action="store_true")
    parser.add_argument("--controls-until", type=parse_controls_since, metavar="ISO_TIMESTAMP")
    args = parser.parse_args()
    try:
        with args.lease.open(newline="") as lease, args.units.open() as units:
            result = report(lease, units, args.wait_ms, args.job_log, args.pressure_timeline, args.controls_since,
                            control_window=args.control_window, controls_until=args.controls_until)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return {"within_wait": 0, "wait_exhausted": 1, "inconclusive": 2}[result["lease_verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
