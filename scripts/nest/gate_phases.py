"""Read archived phases.jsonl from the experimental PSI recorder.

This is a separate format from the cpu-gate begin/end job log.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import pressure_timeline as psi


def inspect(markers, timeline, *, expected_host=None):
    """Read only newline-terminated markers. Never infer a missing endpoint."""
    # The gate writes status before joining the recorder. A trailing
    # fragment may hide stop_timeout or a worker exception even after close.
    rows = []
    torn = False
    with markers.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                torn = True
                break
            rows.append(json.loads(line))
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("missing gate phase evidence")
    identity = rows[0]
    host = identity["host"]
    if not isinstance(host, str) or (expected_host and host != expected_host):
        raise ValueError("unexpected gate host")
    rotation = {}
    data, groups = psi.load_scopes(timeline, expected_host=host, rotation_info=rotation)
    unit = identity["unit"]
    if (identity["run"] != rotation["run"] or type(identity["job_id"]) is not int or identity["job_id"] <= 0
            or not re.fullmatch(r"peerswarm-cuteafd-[a-zA-Z0-9_.-]+\.service", unit)
            or (groups and (set(groups) != {"store", "gate"} or Path(groups["gate"]["path"]).name != unit))):
        raise ValueError("gate phase provenance mismatch")

    def when(row):
        return datetime.fromtimestamp(row["utc_us"] / 1e6, timezone.utc)

    status = "interrupted"
    closed = False
    intervals = []
    pending = None
    prior = identity
    for index, row in enumerate(rows[1:], 1):
        delta = row["monotonic_us"] - prior["monotonic_us"]
        if delta < 0 or row["utc_us"] < prior["utc_us"] or abs(row["utc_us"] - prior["utc_us"] - delta) > 50000:
            raise ValueError("gate phase clock discontinuity")
        prior = row
        if "error" in row:
            status = "recorder_error"
            break
        if closed:
            raise ValueError("unexpected data after gate close")
        if "status" in row:
            closed = True
            if row["status"] not in ("closed", "interrupted") or pending:
                raise ValueError("invalid gate close marker")
            if index == len(rows) - 1 and not torn:
                status = row["status"]
            continue
        name = row["phase"]
        if name not in ("head_prepare", "base_prepare", "head_test", "base_test"):
            raise ValueError("unknown gate phase")
        if row["edge"] == "start" and not pending:
            pending = row
        elif row["edge"] in ("end", "aborted") and pending and pending["phase"] == name:
            begin, end = when(pending), when(row)
            intervals.append({"phase": name, "start": begin.isoformat(), "end": end.isoformat(),
                              "complete": row["edge"] == "end", "host_psi": psi.summarize(data, begin, end)})
            pending = None
        else:
            raise ValueError("unpaired gate phase")
    if pending:
        intervals.append({"phase": pending["phase"], "start": when(pending).isoformat(),
                          "end": None, "complete": False, "host_psi": None})
    return {"host": host, "unit": unit, "job_id": identity["job_id"], "run": identity["run"],
            "status": status, "rotation": rotation, "phases": intervals}
