"""Read maxq PSI samples and compare complete windows in exported journals.

Use a single JSONL file or the directory of a stopped rotation. Unobserved
intervals, ambiguous timing and cgroup changes must not become zero pressure.
Guest PSI cannot rule out starvation on the host or identify a responsible job.
"""
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

METRICS = ("cpu.some", "memory.some", "memory.full", "io.some", "io.full")
CG_METRICS = (*METRICS, "cpu.full")
SECOND = 1_000_000
MAX_ACTIVE = 16
MAX_TRACKED = 128
GATE = re.compile(r"peerswarm-cuteafd-(?:[a-zA-Z0-9_.-]+-)?gate(?:-[a-zA-Z0-9_.-]+)?-\d{8}-\d{6}-r\d+-[a-f0-9]{32}\.service")
ABSENT = (None, {})


def roles(count):
    return ["store", "gate", *(f"gate{i}" for i in range(2, count))]


def validate_paths(paths):
    if any(not path.is_absolute() or ".." in path.parts for path in paths):
        raise ValueError("expected absolute cgroup paths without traversal")
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("duplicate cgroup unit name")
    for left, right in combinations(paths, 2):
        if left.is_relative_to(right) or right.is_relative_to(left):
            raise ValueError("store and gate cgroups must be disjoint")


def check_rotation(size, keep):
    if type(size) is not int or not 2 <= size <= 3600 or type(keep) is not int or not 2 <= keep <= 8:
        raise ValueError("rotation requires 2–3600 samples per segment and 2–8 retained segments")


def segment_rows(path, metadata):
    manifest = path / "recording.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("missing recording identity")
    with manifest.open() as source:
        config = json.load(source)
    if (not isinstance(config, dict) or not isinstance(config.get("run"), str)
            or not re.fullmatch("[a-f0-9]{32}", config["run"])):
        raise ValueError("invalid recording identity")
    size, keep = config["size"], config["keep"]
    check_rotation(size, keep)
    files = []
    for part in path.iterdir():
        if part.name == "recording.json":
            continue
        if len(files) >= keep + 1 or part.is_symlink() or not part.is_file():
            raise ValueError("unexpected rotation directory contents")
        match = re.fullmatch(r"(\d{6})\.(jsonl|part|final-(\d+))", part.name)
        if not match:
            raise ValueError(f"unexpected segment {part.name}")
        files.append((int(match[1]), part, match[2], match[3]))
    if not files:
        raise ValueError("empty rotation directory")
    files.sort()
    last = files[-1][0]
    interrupted = files[-1][3] is None
    # A crash after sealing and before pruning can leave one extra segment.
    oldest = max(0, last + (files[-1][2] != "part") - keep)
    if len(files) == keep + 1 and files[-1][2] != "part":
        oldest -= 1
    if [item[0] for item in files] != list(range(oldest, last + 1)):
        raise ValueError("missing or duplicated segment")
    sequence = files[0][0] * size
    metadata.update(run=config["run"], first_sequence=sequence, interrupted=interrupted,
                    segments=len(files), discarded_tail=False)
    for index, part, mode, count in files:
        if index * size != sequence or (index != last and mode != "jsonl"):
            raise ValueError("missing, duplicated or unfinished interior segment")
        with part.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    if mode != "part":
                        raise ValueError("truncated sealed segment")
                    metadata["discarded_tail"] = True
                    break
                row = json.loads(line)
                if (not isinstance(row, dict) or row.get("run") != config["run"]
                        or type(row.get("sequence")) is not int or row["sequence"] != sequence
                        or sequence >= (index + 1) * size):
                    raise ValueError("mixed recording or broken sample sequence")
                sequence += 1
                yield row
        if ((mode == "jsonl" and sequence != (index + 1) * size)
                or (count and (int(count) != sequence or sequence == index * size))):
            raise ValueError("truncated segment")
    metadata["retained_samples"] = sequence - metadata["first_sequence"]


@contextmanager
def timeline_rows(path, metadata):
    if path.is_dir():
        yield segment_rows(path, metadata)
    else:
        with path.open() as stream:
            yield map(json.loads, stream)


def load(path, *, expected_host="maxq"):
    host, _ = load_scopes(path, expected_host=expected_host)
    return host


def load_scopes(path, *, expected_host="maxq", rotation_info=None):
    stamps, samples, groups = [], [], {}
    expected_roles = None
    dynamic_root = None
    metadata = rotation_info if rotation_info is not None else {}
    metadata.clear()
    with timeline_rows(path, metadata) as rows:
        for row in rows:
            if not isinstance(row, dict) or row.get("host") != expected_host:
                raise ValueError(f"expected {expected_host} PSI samples")
            if not metadata and ("run" in row or "sequence" in row):
                raise ValueError("pass the entire rotation directory for replay")
            stamp, tick, totals = row["utc_us"], row["monotonic_us"], row["total_us"]
            span = row["read_us"]
            if not isinstance(totals, dict) or not totals.keys() <= set(METRICS):
                raise ValueError("unexpected PSI metrics")
            if any(type(n) is not int or n < 0 for n in (stamp, tick, span, *totals.values())):
                raise ValueError("expected nonnegative integer PSI readings and timestamps")
            if samples and tick <= samples[-1][0]:
                raise ValueError("unordered PSI timeline or recorder restart")
            if span > 100_000 and totals:
                raise ValueError("ambiguous PSI sample with slow reads")
            raw = row.get("cgroups", {})
            if not isinstance(raw, dict):
                raise ValueError("expected cgroup mapping")
            scan = row.get("discovery")
            if expected_roles is None:
                expected_roles = set(roles(len(raw))) if raw else set()
                if scan is not None:
                    if not isinstance(scan, dict) or not isinstance(scan.get("root"), str):
                        raise ValueError("invalid discovery root")
                    dynamic_root = Path(scan["root"])
            if dynamic_root is not None:
                if not isinstance(scan, dict) or scan.get("root") != str(dynamic_root):
                    raise ValueError("discovery directory changed")
                if "store" not in raw or not isinstance(scan.get("status"), str):
                    raise ValueError("invalid discovery sample")
                if len(raw) > MAX_ACTIVE + 1 or len(set(groups).union(raw)) > MAX_TRACKED * metadata.get("segments", 1) + 1:
                    raise ValueError("too many gate paths")
            elif scan is not None or set(raw) != expected_roles:
                raise ValueError("inconsistent cgroup fields")
            for role, info in raw.items():
                if not isinstance(info, dict):
                    raise ValueError("invalid cgroup record")
                name, inode, values = info["path"], info["inode"], info["total_us"]
                if not isinstance(name, str) or not Path(name).is_absolute():
                    raise ValueError("expected absolute cgroup path")
                if inode is not None and (type(inode) is not int or inode <= 0):
                    raise ValueError("invalid cgroup inode")
                if not isinstance(values, dict) or not values.keys() <= set(CG_METRICS):
                    raise ValueError("unexpected cgroup metrics")
                if any(type(n) is not int or n < 0 for n in values.values()):
                    raise ValueError("invalid cgroup counter")
                if values and (inode is None or span > 100_000):
                    raise ValueError("ambiguous cgroup sample")
                if role in groups and name != groups[role]["path"]:
                    raise ValueError("cgroup path changed")
                if dynamic_root is not None and role != "store":
                    if not GATE.fullmatch(role) or Path(name) != dynamic_root / role:
                        raise ValueError("unexpected discovered unit")
                if role not in groups:
                    groups[role] = {"path": name, "samples": [ABSENT] * len(stamps)}
            if raw:
                if dynamic_root is not None:
                    if not stamps:
                        validate_paths([Path(raw["store"]["path"]), dynamic_root])
                        groups["store"]["discovery"] = []
                        groups["store"]["root"] = str(dynamic_root)
                    status = scan["status"]
                    if status == "complete" and any(set(info["total_us"]) != set(CG_METRICS) for info in raw.values()):
                        raise ValueError("incomplete discovery marked complete")
                    if status != "complete":
                        for info in raw.values():
                            info["total_us"] = {}
                elif not stamps:
                    validate_paths([Path(info["path"]) for info in raw.values()])
                inodes = [info["inode"] for info in raw.values() if info["inode"] is not None]
                if len(set(inodes)) != len(inodes):
                    raise ValueError("identical cgroup inodes")
            if stamps and stamp <= stamps[-1]:
                # Remove both versions of repeated UTC time. Keep a single
                # empty boundary at the high-water mark to break deltas.
                high = stamps[-1]
                cut = bisect_left(stamps, stamp)
                del stamps[cut:]
                del samples[cut:]
                stamp, totals = high, {}
                for role in groups:
                    del groups[role]["samples"][cut:]
                    if role in raw:
                        raw[role]["total_us"] = {}
                if dynamic_root is not None:
                    del groups["store"]["discovery"][cut:]
                    status = "clock_step"
            if dynamic_root is not None:
                groups["store"]["discovery"].append(status)
            for role, group in groups.items():
                info = raw.get(role)
                group["samples"].append((info["inode"], info["total_us"]) if info else ABSENT)
            stamps.append(stamp)
            samples.append((tick, totals, span))
    return (stamps, samples), groups


def sampling_gap(wall_us, duration_us):
    if abs(wall_us - duration_us) > 50_000:
        return "clock_step"
    if duration_us > 1_500_000:
        return "missed_tick"
    return None


def summarize(timeline, start, end, *, groups=None, strict_end=False):
    stamps, samples = timeline
    begin = round(start.timestamp() * SECOND)
    finish = round(end.timestamp() * SECOND)
    first, stop = bisect_left(stamps, begin), bisect_right(stamps, finish)

    def iso(us):
        return datetime.fromtimestamp(us / SECOND, timezone.utc).isoformat()

    result = {}
    for key in (CG_METRICS if groups else METRICS):
        cursor = begin
        covered = intervals = wall_us = 0
        stalled = dict.fromkeys(groups or ("host",), 0)
        gaps = []
        for i in range(first + 1, stop):
            left, right = stamps[i - 1], stamps[i]
            t0, a, span0 = samples[i - 1]
            t1, b, span1 = samples[i]
            if strict_end and right + span1 > finish:
                continue
            duration = t1 - t0
            # Discard missed ticks, wall-clock steps and reset counters.
            if sampling_gap(right - left, duration):
                continue
            pairs = {}
            if groups:
                for role, group in groups.items():
                    before, old = group["samples"][i - 1]
                    after, new = group["samples"][i]
                    if before == after and before is not None:
                        pairs[role] = (old, new)
            else:
                pairs["host"] = (a, b)
            if len(pairs) != len(stalled) or any(key not in x or key not in y for x, y in pairs.values()):
                continue
            # Each counter is sampled somewhere in its read span. Keep
            # saturated intervals within that uncertainty, but never count
            # more than the interval or accept an unbounded counter jump.
            deltas = {role: y[key] - x[key] for role, (x, y) in pairs.items()}
            if any(not 0 <= delta <= duration + span0 + span1 for delta in deltas.values()):
                continue
            if left > cursor:
                gaps.append([iso(cursor), iso(left)])
            cursor = right
            covered += duration
            wall_us += right - left
            intervals += 1
            for role, delta in deltas.items():
                stalled[role] += min(delta, duration)
        if cursor < finish:
            gaps.append([iso(cursor), iso(finish)])
        result[key] = {
            "intervals": intervals, "covered_utc_us": wall_us,
            "coverage_pct": round(100 * wall_us / (finish - begin), 3) if finish > begin else None,
            "observed_us": covered, "gaps_utc": gaps,
        }
        for role, value in stalled.items():
            target = result[key].setdefault(role, {}) if groups else result[key]
            target["stall_us"] = value if covered else None
            target["stall_pct"] = round(100 * value / covered, 3) if covered else None
    return result


def gate_windows(timeline, groups, units, start, end):
    """Pair each selected gate with the store on its own accounted interval."""
    if start is None or end is None:
        return []
    stamps, _ = timeline
    results = []
    dynamic = "discovery" in groups["store"]
    for role in sorted(groups.keys() - {"store"}):
        group = groups[role]
        name = Path(group["path"]).name
        matches = [
            (begin, finish, usage) for unit, begin, finish, usage in units
            if unit == name and (not begin or begin < end) and (not finish or finish > start)
        ]
        item = {"role": role, "unit": name, "start": None, "end": None, "paired_psi": None}
        if dynamic and not matches:
            lo = bisect_left(stamps, round(start.timestamp() * SECOND))
            hi = bisect_left(stamps, round(end.timestamp() * SECOND))
            if not any(inode is not None for inode, _ in group["samples"][lo:hi]):
                continue
        results.append(item)
        if not matches:
            item["status"] = "no_matching_window"
            continue
        if len(matches) != 1:
            item["status"] = "ambiguous_unit"
            continue
        begin, finish, usage = matches[0]
        if not begin or not finish or usage["finish_source"] != "accounting":
            item["status"] = "incomplete_accounting"
            continue
        left, right = max(start, begin), min(end, finish)
        item.update(start=left.isoformat(), end=right.isoformat())
        # Reuse of a path within one accounting window makes unit identity
        # ambiguous, even when only the replacement overlaps this outage.
        first = bisect_left(stamps, round(begin.timestamp() * SECOND))
        stop = bisect_left(stamps, round(finish.timestamp() * SECOND))
        inodes = {inode for inode, _ in group["samples"][first:stop] if inode is not None}
        if len(inodes) > 1:
            item["status"] = "gate_replaced"
            continue
        item["inode"] = next(iter(inodes), None)
        lo = bisect_left(stamps, round(left.timestamp() * SECOND))
        hi = bisect_right(stamps, round(right.timestamp() * SECOND))
        item["store_inodes"] = sorted({inode for inode, _ in groups["store"]["samples"][lo:hi]
                                       if inode is not None})
        pair = {"store": groups["store"], "gate": group}
        metrics = summarize(timeline, left, right, groups=pair, strict_end=True)
        item["paired_psi"] = metrics
        item["status"] = "measured" if any(m["intervals"] for m in metrics.values()) else "no_paired_samples"
    return results


def discovery_summary(timeline, groups, units, start=None, end=None):
    """Distinguish verified empty scans from lost or incomplete evidence."""
    stamps, _ = timeline
    low = bisect_left(stamps, round(start.timestamp() * SECOND)) if start else 0
    high = bisect_left(stamps, round(end.timestamp() * SECOND)) if end else len(stamps)
    statuses = groups["store"]["discovery"][low:high]
    issues = Counter(status for status in statuses if status != "complete")
    if not statuses:
        issues["no_samples"] += 1
    if start and end:
        # A correctly named journal unit can fall entirely between scans,
        # disappear prematurely, or be missing from the selected slice.
        accounted = {}
        for name, begin, finish, usage in units:
            if not GATE.fullmatch(name) or not begin or not finish or begin >= end or finish <= start:
                continue
            first = max(low, bisect_left(stamps, round(begin.timestamp() * SECOND)))
            stop = min(high, bisect_left(stamps, round(finish.timestamp() * SECOND)))
            if usage["finish_source"] == "accounting":
                accounted.setdefault(name, []).append((first, stop))
            if first >= stop or name not in groups or any(
                inode is None for inode, _ in groups[name]["samples"][first:stop]
            ):
                issues["missing_gate"] += 1
        for role, group in groups.items():
            observed = group["samples"][low:high]
            if len({inode for inode, _ in observed if inode is not None}) > 1:
                issues["replaced_cgroup"] += 1
            if role != "store" and any(
                inode is not None and not any(a <= i < b for a, b in accounted.get(role, ()))
                for i, (inode, _) in enumerate(observed, low)
            ):
                issues["unaccounted_gate"] += 1
    return {"directory": groups["store"]["root"], "ticks": len(statuses), "issues": dict(issues)}


def sufficient(metric, elapsed_ms):
    return metric["intervals"] >= 3 and metric["covered_utc_us"] * 5 >= elapsed_ms * 1000 * 4


def recorded_control(timeline, groups, units, lapses, since, until, *, prior_recovery=None):
    """Summarize one retained recording without inventing an outage to pair it with."""
    excluded = []
    result = {
        "status": "inconclusive", "excluded": excluded,
        "history_start": since.isoformat() if since else None,
        "history_end": until.isoformat() if until else None,
        "last_recovery": None, "start": None, "end": None,
    }
    if timeline is None or not timeline[0]:
        excluded.append("no_timeline" if timeline is None else "empty_timeline")
        return result

    stamps, samples = timeline
    # Include the last read and its discovery scan in this half-open window.
    start = datetime.fromtimestamp(stamps[0] / SECOND, timezone.utc)
    finish = stamps[-1] + max(1, samples[-1][2])
    end = datetime.fromtimestamp(finish / SECOND, timezone.utc)
    elapsed_ms = (finish - stamps[0]) / 1000
    result.update(start=start.isoformat(), end=end.isoformat(), samples=len(stamps))
    # A lapse may begin up to a lease period before detection.
    guard = end + timedelta(seconds=2)
    if since is None or until is None:
        excluded.append("missing_lease_bounds")
    elif since > start or until < guard:
        excluded.append("outside_lease_history")
    prior = max((right for _, right, _, _ in lapses if right and right <= start), default=None)
    if prior_recovery is not None:
        if not since or prior_recovery >= since:
            raise ValueError("prior recovery must precede continuous history")
        result["prior_recovery"] = prior_recovery.isoformat()
        if prior is None and prior_recovery <= start:
            prior = prior_recovery
    if prior is None:
        excluded.append("missing_serving_baseline")
    else:
        result["last_recovery"] = prior.isoformat()
        if since and prior < since:
            excluded.append("recovery_predates_history")
        if any(right == prior and info.get("clock_mismatch") for _, right, _, info in lapses):
            excluded.append("uncertain_recovery")
    # A separate earlier recovery excerpt cannot fill a gap in the export.
    # Without a known recovery, the required lower bound is still unknown.
    result["lease_coverage"] = {
        "required_since": prior.isoformat() if prior else None,
        "required_until": guard.isoformat(),
        "missing_before_us": max(0, (since - prior) // timedelta(microseconds=1)) if since and prior else None,
        "missing_after_us": max(0, (guard - until) // timedelta(microseconds=1)) if until else None,
    }
    # Elapsed time reconstructs the onset for the wait verdict. Preserve
    # earlier direct evidence of lease loss at the detection boundary.
    for left, right, _, info in lapses:
        if "detected_at" in info:
            left = min(left, datetime.fromisoformat(info["detected_at"]))
        if left < guard and (right is None or right > start):
            excluded.append("outage_or_lease_guard")
            break
    result["lease_status"] = "inconclusive" if excluded else "no_logged_outage"

    # A gap between two successful scans can hide a short-lived gate even
    # when the remaining PSI samples exceed the metric coverage threshold.
    gaps = result["sampling_gaps"] = []
    for i in range(1, len(stamps)):
        duration = samples[i][0] - samples[i - 1][0]
        reason = sampling_gap(stamps[i] - stamps[i - 1], duration)
        if reason:
            gaps.append({"start_utc_us": stamps[i - 1], "end_utc_us": stamps[i],
                         "monotonic_us": duration, "reason": reason})
    if gaps:
        excluded.append("interrupted_sampling")
    host = summarize(timeline, start, end, strict_end=True)
    result["host_psi"] = host
    if not groups:
        excluded.append("missing_store")
        return result
    store = summarize(timeline, start, end, groups={"store": groups["store"]}, strict_end=True)
    result["store_psi"] = store
    result["insufficient_samples"] = {
        scope: [key for key, metric in metrics.items() if not sufficient(metric, elapsed_ms)]
        for scope, metrics in (("host", host), ("store", store))
    }
    if any(result["insufficient_samples"].values()):
        excluded.append("insufficient_samples")
    if "discovery" not in groups["store"]:
        excluded.append("missing_discovery")
    else:
        # A successful directory scan is not journal accounting. Keep these
        # independent so missing unit logs cannot be mistaken for failed scans.
        result["discovery"] = discovery_summary(timeline, groups, units)
        issues = discovery_summary(timeline, groups, units, start, end)["issues"]
        if result["discovery"]["issues"] or "missing_gate" in issues or "replaced_cgroup" in issues:
            excluded.append("incomplete_discovery")
        result["unit_issues"] = {key: issues[key] for key in ("missing_gate", "replaced_cgroup", "unaccounted_gate")
                                 if key in issues}
    gates = gate_windows(timeline, groups, units, start, end)
    result["gate_windows"] = gates
    # gate_windows iterates observed paths only. A partial journal unit
    # may overlap the recording even when no scan ever saw its directory.
    unresolved = result["unresolved_gate_units"] = [
        {"unit": name, "start": begin.isoformat() if begin else None,
         "end": finish.isoformat() if finish else None, "finish_source": usage["finish_source"]}
        for name, begin, finish, usage in units
        if GATE.fullmatch(name) and (not begin or begin < end) and (not finish or finish > start)
        and (not begin or not finish or usage["finish_source"] != "accounting")
    ]
    if (unresolved or "unaccounted_gate" in result.get("unit_issues", {})
            or any(gate["status"] != "measured" for gate in gates)):
        excluded.append("incomplete_gate_accounting")
    for gate in gates:
        if gate["paired_psi"] is not None:
            width = datetime.fromisoformat(gate["end"]) - datetime.fromisoformat(gate["start"])
            if any(not sufficient(metric, width.total_seconds() * 1000) for metric in gate["paired_psi"].values()):
                excluded.append("insufficient_gate_samples")
                break
    if not excluded:
        result["status"] = "measured_no_logged_outage"
    return result


def compare_control(timeline, since, lapses, index, windows):
    """Describe pressure differences only for comparable, well-sampled windows."""
    start, end, elapsed, diagnostics = lapses[index]
    excluded = []
    result = {
        "start": None, "end": None, "excluded": excluded,
        "spanning_units": [], "incomplete_units": [], "changing_units": [],
        "host_psi": {}, "insufficient_samples": {}, "delta_pp": {},
    }
    if timeline is None:
        excluded.append("no_timeline")
    elif not timeline[0]:
        excluded.append("empty_timeline")
    if not start or not end or not elapsed:
        excluded.append("incomplete_outage")
        return result

    # Exclude the default lease period before detection from the baseline.
    right = start - timedelta(seconds=2)
    left = right - (end - start)
    result.update(start=left.isoformat(), end=right.isoformat())
    if left < since:
        excluded.append("outside_lease_history")
    if diagnostics.get("truncated") or abs(diagnostics.get("tracing_start_minus_estimate_ms", 0)) > 1000:
        excluded.append("uncertain_outage_start")
    for other, (a, b, _, _) in enumerate(lapses):
        if other != index and (not a or a < end) and (not b or b > left):
            excluded.append("other_outage")
            break

    # A unit must have measured endpoints and be active throughout both
    # windows. A changing set of jobs would confound the comparison.
    matched = result["spanning_units"]
    incomplete = result["incomplete_units"]
    partial = result["changing_units"]
    for name, begin, finish, usage in windows:
        if (begin and begin >= end) or (finish and finish <= left):
            continue
        if not begin or not finish or usage["finish_source"] != "accounting":
            incomplete.append(name)
        elif begin > left or finish < end:
            partial.append(name)
        else:
            matched.append(name)
    if incomplete:
        excluded.append("incomplete_units")
    if partial:
        excluded.append("job_change")
    if not matched:
        excluded.append("no_spanning_unit")

    if timeline is None or not timeline[0]:
        return result

    baseline = summarize(timeline, left, right)
    result["host_psi"] = baseline
    insufficient = result["insufficient_samples"]
    for key in METRICS:
        observed = diagnostics["host_psi"][key]
        missing = [
            label for label, metric in (("outage", observed), ("control", baseline[key]))
            if not sufficient(metric, elapsed)
        ]
        if missing:
            insufficient[key] = missing
        elif not excluded:
            result["delta_pp"][key] = round(observed["stall_pct"] - baseline[key]["stall_pct"], 3)
    if len(insufficient) == len(METRICS):
        excluded.append("insufficient_samples")
    return result


def control_summary(events, timeline_samples, since):
    """Count candidate pairs once, even when multiple reasons exclude them."""
    controls = [event["control"] for event in events]
    reasons = Counter(reason for c in controls for reason in c["excluded"])
    usable = sum(bool(c["delta_pp"]) for c in controls)
    metrics = {}
    assessed = [c for c in controls if c["host_psi"]]
    for key in METRICS:
        missing = [c["insufficient_samples"].get(key, []) for c in assessed]
        metrics[key] = {
            "unassessed": len(controls) - len(assessed),
            "insufficient_outage": sum("outage" in labels for labels in missing),
            "insufficient_control": sum("control" in labels for labels in missing),
            "both_sampled": missing.count([]),
            "comparable": sum(key in c["delta_pp"] for c in controls),
        }
    return {
        "since_utc": since.astimezone(timezone.utc).isoformat(),
        "timeline_samples": timeline_samples,
        "candidate_pairs": len(controls), "pairs_with_deltas": usable,
        "excluded_pairs": len(controls) - usable, "exclusion_counts": dict(reasons),
        "metrics": metrics,
    }
