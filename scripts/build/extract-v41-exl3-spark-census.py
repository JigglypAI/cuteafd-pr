#!/usr/bin/env python3
"""Extract verbatim SM121/48 Spark slot census rows for DeepSeek V4.1 EXL3 (#887).

Reads real `v41_exl3.json` manifests emitted by `compare-sm-exports.py --_worker`
(`exl3-v41-k2p53-spark-mul1` and `exl3-compact-v41-k2p53-mul1`) or a built Spark
`exl3-v41-k2p53-mul1` package directory, verifies every SM121/48 invariant (all 9
capacities, `m16` canonical tile match, MUL1 `[25, 3]` A16 contract, verbatim buffer manifests,
and for the widths of `WS_WIDTHS` the warp-specialized prefill and the `m<capacity>-a8` sibling of
every prefill capacity as `a8_manifests`, #898), and writes or merges the resulting rows into
`rust/crates/cuteafd-loader/src/plan/layout/spark_slot_census.json`.

Never synthesizes buffer sizes: fails closed unless real SM121/48 export manifests
are supplied on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CENSUS = ROOT / "rust/crates/cuteafd-loader/src/plan/layout/spark_slot_census.json"
CAPACITIES = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)
A8_CAPACITIES = tuple(capacity for capacity in CAPACITIES if capacity > 128)
A8_FORM = "fc2_rows"  # `_sparkinfer_capabilities.MUL1_A8_FORM`
WS_WIDTHS, WS_MIN_ROWS = (384, 768, 1152), 1024  # `package_exl3_aot.MUL1_K2P5_WS_WIDTHS` / `_MIN_ROWS` on Sparks
REQUIRED_ORDINARY_WIDTHS = (256, 384, 512, 640, 768, 1152)
REQUIRED_COMPACT_WIDTHS = (384, 512, 640)
_PROFILE_RE = re.compile(r"^tp([1-8])-(compact-)?(width\d+|rank\d+)$")


def _canonical_m1_tile(width: int, compact: bool) -> list[int]:
    if compact:
        return [64, 128, 64, 128]
    tile_n = 256 if width % 256 == 0 else 128
    return [64, tile_n, 64, tile_n]


def _validate_manifest(meta: dict, *, width: int, compact: bool, capacity: int, path: Path,
                       a8: bool = False) -> None:
    if meta.get("compute") != [12, 1]:
        raise ValueError(f"{path}: expected SM121 compute [12, 1], got {meta.get('compute')!r}")
    if meta.get("sms") != 48:
        raise ValueError(f"{path}: expected 48 SMs (GB10), got {meta.get('sms')!r}")
    if meta.get("capacity") != capacity:
        raise ValueError(f"{path}: expected capacity {capacity}, got {meta.get('capacity')!r}")
    if (meta.get("hidden"), meta.get("intermediate"), meta.get("experts"), meta.get("top_k")) != (5120, width, 384, 6):
        raise ValueError(f"{path}: unexpected V4.1 geometry {(meta.get('hidden'), meta.get('intermediate'), meta.get('experts'), meta.get('top_k'))!r}")
    if meta.get("codebook") != "mul1" or meta.get("bits") != [25, 3]:
        raise ValueError(f"{path}: expected MUL1 [25, 3], got codebook={meta.get('codebook')!r} bits={meta.get('bits')!r}")
    if meta.get("output_dtype") != "bf16" or meta.get("input_format", "bf16") != "bf16":
        raise ValueError(f"{path}: expected BF16 Spark I/O, got out={meta.get('output_dtype')!r} in={meta.get('input_format', 'bf16')!r}")
    if a8:
        if (meta.get("activations") != "a8" or meta.get("a8_form") != A8_FORM or meta.get("row_addresses")
                or not meta.get("warp_specialized") or meta.get("direct") is not False):
            raise ValueError(f"{path}: MUL1 K=2.5 int8 prefill manifests must be packed-route A8 of the {A8_FORM} "
                             f"form, got {meta.get('activations', 'a16')!r} {meta.get('a8_form')!r}")
    else:
        ws = not compact and width in WS_WIDTHS and capacity >= WS_MIN_ROWS
        if bool(meta.get("warp_specialized")) != ws or meta.get("activations", "a16") != "a16" or meta.get("row_addresses"):
            raise ValueError(f"{path}: MUL1 K=2.5 Spark manifests must be {'warp-specialized' if ws else 'cooperative'} "
                             f"A16 without segments at width {width}, {capacity} rows")
    expected_block = 64 if a8 or capacity >= 1024 else 8
    if meta.get("route_block", 8) != expected_block:
        raise ValueError(f"{path}: expected route_block={expected_block}, got {meta.get('route_block', 8)!r}")
    expected_contract = (7, 3) if compact else (3, 2)
    actual_contract = (meta.get("descriptor_rows", 3), meta.get("native_info_version", 2))
    if actual_contract != expected_contract:
        raise ValueError(f"{path}: descriptor contract {actual_contract} != {expected_contract}")
    if capacity in (1, 16) and meta.get("tile") is not None:
        expected_tile = _canonical_m1_tile(width, compact)
        if meta["tile"] != expected_tile:
            raise ValueError(f"{path}: m{capacity} tile {meta['tile']} != canonical m1 tile {expected_tile}")
    buffers = meta.get("buffers")
    if not isinstance(buffers, dict) or not {"rotation_gate", "fc1_scratch", "fc2_scratch", "workspace"} <= set(buffers):
        raise ValueError(f"{path}: incomplete execution buffer inventory")
    if not meta.get("sparkinfer_revision"):
        raise ValueError(f"{path}: missing sparkinfer_revision")


def collect_rows(export_dirs: list[Path], *, require_all_widths: bool = True,
                 source_method: str | None = None) -> list[dict]:
    """Collect deduplicated `(width, compact)` census rows from real SM121/48 export dirs."""
    grouped: dict[tuple[int, bool], dict[tuple[int, bool], dict]] = {}
    profiles_by_key: dict[tuple[int, bool], set[str]] = {}
    revisions: set[str] = set()

    for root in export_dirs:
        if not root.is_dir():
            raise ValueError(f"export directory does not exist: {root}")
        for profile_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            match = _PROFILE_RE.match(profile_dir.name)
            if not match:
                continue
            compact = bool(match.group(2))
            programs = [*((cap, False) for cap in CAPACITIES), *((cap, True) for cap in A8_CAPACITIES)]
            for cap, a8 in programs:
                if a8 and (compact or width not in WS_WIDTHS):
                    if (profile_dir / f"m{cap}-a8").exists():
                        raise ValueError(f"{profile_dir}: V4.1 width {width} compact={compact} has no int8 prefill")
                    continue
                manifest_path = profile_dir / (f"m{cap}-a8" if a8 else f"m{cap}") / "v41_exl3.json"
                if not manifest_path.is_file():
                    raise ValueError(f"missing capacity manifest: {manifest_path}")
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                width = meta.get("intermediate")
                if not isinstance(width, int) or width <= 0 or width % 128 != 0:
                    raise ValueError(f"{manifest_path}: invalid intermediate width {width!r}")
                _validate_manifest(meta, width=width, compact=compact, capacity=cap, path=manifest_path, a8=a8)
                revisions.add(meta["sparkinfer_revision"])
                key = (width, compact)
                profiles_by_key.setdefault(key, set()).add(profile_dir.name)
                bucket = grouped.setdefault(key, {})
                if bucket.setdefault((cap, a8), meta) != meta:
                    raise ValueError(
                        f"divergent v41_exl3.json for width={width} compact={compact} m{cap} ({manifest_path})"
                    )

    if not grouped:
        raise ValueError("no SM121/48 v41 EXL3 profile directories found")
    if len(revisions) != 1:
        raise ValueError(f"mixed sparkinfer_revision across export manifests: {sorted(revisions)}")
    (revision,) = revisions

    if require_all_widths:
        missing_ord = [w for w in REQUIRED_ORDINARY_WIDTHS if (w, False) not in grouped]
        missing_cmp = [w for w in REQUIRED_COMPACT_WIDTHS if (w, True) not in grouped]
        if missing_ord or missing_cmp:
            raise ValueError(
                f"incomplete V4.1 EXL3 width census: missing ordinary={missing_ord} compact={missing_cmp}"
            )

    method = source_method or (
        "SM121/48 exl3-v41-k2p53-mul1 Spark exports (#887, compare-sm-exports / package_exl3_aot)"
    )
    rows: list[dict] = []
    for compact in (False, True):
        widths = sorted(w for w, c in grouped if c == compact)
        for width in widths:
            bucket = grouped[(width, compact)]
            manifests = [bucket[cap, False] for cap in CAPACITIES]
            a8_manifests = [bucket[cap, True] for cap in A8_CAPACITIES if (cap, True) in bucket]
            label = f"compact-width{width}" if compact else f"width{width}"
            rows.append({
                "package": f"exl3-v41-k2p53-mul1/{label}",
                "family": "deepseek_v41",
                "format": "exl3",
                "codebook": "mul1",
                "width": width,
                "compact": compact,
                "hidden": 5120,
                "topk": 6,
                "sparkinfer_revision": revision,
                "source": {
                    "method": method,
                    "compute": [12, 1],
                    "sms": 48,
                    "fork": revision,
                    "profiles": sorted(profiles_by_key[(width, compact)]),
                },
                "manifests": manifests,
                **({"a8_manifests": a8_manifests} if a8_manifests else {}),
            })
    return rows


def merge_census(census_path: Path, new_rows: list[dict]) -> list[dict]:
    """Replace any existing deepseek_v41 EXL3 MUL1 rows while preserving every other row."""
    existing = json.loads(census_path.read_text(encoding="utf-8"))
    kept = [
        row for row in existing
        if not (row.get("family") == "deepseek_v41" and row.get("format") == "exl3"
                and row.get("codebook") == "mul1")
    ]
    return [*kept, *new_rows]


def _is_v41_exl3_row(row: dict) -> bool:
    return (row.get("family") == "deepseek_v41" and row.get("format") == "exl3"
            and row.get("codebook") == "mul1")


def write_census(census_path: Path, new_rows: list[dict]) -> list[dict]:
    """Merge deepseek_v41:exl3 rows as compact single-line entries without reformatting prior rows."""
    raw = census_path.read_text(encoding="utf-8")
    existing = json.loads(raw)
    merged = merge_census(census_path, new_rows)
    lines = raw.splitlines()
    # Preserve existing formatting verbatim when replacing only trailing compact rows or appending.
    if lines and lines[-1].strip() == "]":
        body = lines[:-1]
        while body:
            candidate = body[-1].strip().rstrip(",")
            if candidate.startswith("{") and candidate.endswith("}"):
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    break
                if isinstance(parsed, dict) and _is_v41_exl3_row(parsed):
                    body.pop()
                    continue
            break
        prefix_body = [*body[:-1], body[-1].rstrip().rstrip(",")] if body else []
        prefix_text = "\n".join(prefix_body) + "\n]\n"
        try:
            prefix_rows = json.loads(prefix_text)
        except json.JSONDecodeError:
            prefix_rows = None
        if prefix_rows is not None and not any(_is_v41_exl3_row(r) for r in prefix_rows):
            if body and not body[-1].rstrip().endswith(","):
                body[-1] = body[-1].rstrip() + ","
            formatted = [
                json.dumps(row, separators=(",", ":")) + ("," if idx + 1 < len(new_rows) else "")
                for idx, row in enumerate(new_rows)
            ]
            out = "\n".join([*body, *formatted, "]"]) + "\n"
            if json.loads(out) == merged:
                census_path.write_text(out, encoding="utf-8")
                return merged
    census_path.write_text(json.dumps(merged, indent=1) + "\n", encoding="utf-8")
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, action="append", required=True,
                        help="SM121/48 export or package directory containing tp*/m*/v41_exl3.json (repeatable)")
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS,
                        help="Target spark_slot_census.json path")
    parser.add_argument("--partial-widths", action="store_true",
                        help="Allow extracting a subset of widths (e.g. width1152 only during bringup)")
    parser.add_argument("--source-method", default=None,
                        help="Override source.method provenance string")
    parser.add_argument("--write", action="store_true",
                        help="Merge extracted rows into --census in place (default prints JSON summary)")
    args = parser.parse_args(argv)

    rows = collect_rows(args.export_dir, require_all_widths=not args.partial_widths,
                        source_method=args.source_method)
    if args.write:
        merged = write_census(args.census, rows)
        print(f"Wrote {len(rows)} deepseek_v41:exl3 rows into {args.census} (total {len(merged)} rows)")
    else:
        print(json.dumps([
            {k: v for k, v in row.items() if k not in ("manifests", "a8_manifests")} | {"manifest_capacities": [m["capacity"] for m in row["manifests"]],
             "a8_manifest_capacities": [m["capacity"] for m in row.get("a8_manifests", [])]}
            for row in rows
        ], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
