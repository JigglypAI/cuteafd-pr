"""Create Ergo's deterministic per-component train/validation assignment from verified v3 tokens."""
from __future__ import annotations

import argparse
from array import array
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from panel_corpus import (COMPONENT_ORDER, _append_to_split, canonical, component_input_ids_sha256,
                          load_token_records, sha256_file)
from kimi_k3.uniform_k2.storage import atomic_json, checkpoint_io, fsync_directory


PARENT_SHA = "4685a1dd0f39d2de92e6d2288511a10d037f9fc56becb2daf394fa9381cbbba6"
POLICY = "ergo-processed-v3-component-hash-split-v1"
SEED = 787
MOBILE = ("agentic", "long_context")
SPLITS = ("calibration", "heldout")


def assign(rows, component):
    """Select the nearest fifth of distinct examples by seeded independent hash rank."""
    def key(row):
        token_hash = row["input_ids_sha256"]
        return hashlib.sha256(canonical([POLICY, SEED, component, token_hash])).digest(), token_hash
    ordered = sorted(rows, key=key)
    count = (len(rows) + 2) // 5
    if not 0 < count < len(rows):
        raise ValueError("component too small for a nonempty 80/20 split")
    return {r["input_ids_sha256"] for r in ordered[:count]}


def summary(rows):
    stream = hashlib.sha256()
    for r in rows:
        stream.update(canonical({"id": r["id"], "input_ids": r["input_ids"]}) + b"\n")
    return dict(count=len(rows), tokens=sum(r["tokens"] for r in rows),
                input_ids_sha256=component_input_ids_sha256(r["input_ids"] for r in rows),
                token_stream_sha256=stream.hexdigest())


def long_summary(rows, old_info):
    lengths = {}
    for row in rows:
        group = lengths.setdefault(row["length_class"], {"count": 0, "tokens": 0})
        group["count"] += 1
        group["tokens"] += row["tokens"]
    groups = {r["record_id"] for r in rows}
    original = {r["id"]: r for split in (old_info, old_info["heldout"]) for r in split["sources"]}
    sources = [dict(original[k], assigned_windows=[r["window"] for r in rows if r["record_id"] == k])
               for k in sorted(groups)]
    return dict(summary(rows), mode=old_info["mode"], window_tokens=old_info["window_tokens"],
                min_tail_tokens=old_info["min_tail_tokens"], sources=sources,
                length_classes=lengths)


def prepare(parent, output):
    if sha256_file(parent / "manifest.json") != PARENT_SHA:
        raise ValueError("expected the exact frozen Ergo v3 tokenized corpus")
    if sha256_file(parent / "exl3_standard.json") != "56e59e34076560669b61deb82e95736c465b4631d7d7c8cc612cabbbc0e913a4":
        raise ValueError("standard EXL3 packing receipt differs")
    old = json.loads((parent / "manifest.json").read_bytes())
    manifest = deepcopy(old)
    pool = {c: [] for c in COMPONENT_ORDER}
    owner = {}
    duplicates = []
    for split in SPLITS:
        rows = load_token_records(parent, split, full=True)
        for meta, verified in zip(old["splits"][split]["records"], rows, strict=True):
            component, key = meta["component"], meta["input_ids_sha256"]
            if component not in COMPONENT_ORDER or not 0 < meta["tokens"] <= 2048:
                raise ValueError("unexpected component or processed context length")
            if key in owner:
                if owner[key][0] != component or component == "exl3_standard":
                    raise ValueError("ambiguous component ownership for exact duplicate")
                duplicates.append(dict(id=meta["id"], retained=owner[key][1], input_ids_sha256=key))
                continue
            owner[key] = (component, meta["id"])
            pool[component].append(dict(meta, input_ids=verified["input_ids"], original_split=split))
    held = {c: assign(pool[c], c) for c in MOBILE}
    screening = load_token_records(parent, "screening", full=True)
    if len(screening) != len(old["splits"]["screening"]["records"]):
        raise ValueError("screening inventory differs")
    screening_hashes = {r["input_ids_sha256"] for r in old["splits"]["screening"]["records"]}
    assigned = {}
    for split in SPLITS:
        groups = {c: [dict(r, **({"split": split} if c == "long_context" else {})) for r in pool[c]
                      if (r["input_ids_sha256"] in held.get(c, set())) == (split == "heldout")] for c in COMPONENT_ORDER}
        assigned[split] = groups
    by_split = {s: {r["input_ids_sha256"] for group in groups.values() for r in group} for s, groups in assigned.items()}
    if by_split["calibration"] & by_split["heldout"] or set.union(*by_split.values()) != owner.keys():
        raise ValueError("split ownership is incomplete or overlapping")
    traces = {s: {r["record_id"] for r in groups["long_context"]} for s, groups in assigned.items()}
    audit = dict(policy=POLICY, seed=SEED, heldout_fraction="1/5 records rounded to nearest",
                 parent_manifest_sha256=PARENT_SHA, removed_exact_duplicates=duplicates,
                 cross_split_exact_duplicates=0, shared_long_context_traces=sorted(set.intersection(*traces.values())),
                 screening_overlap={s: len(keys & screening_hashes) for s, keys in by_split.items()},
                 independent_evaluation=False)
    manifest["contract"]["processed_split"] = audit
    manifest["components"]["agentic"] = summary(assigned["calibration"]["agentic"])
    old_long = old["components"]["long_context"]
    manifest["components"]["long_context"] = dict(schema=old_long["schema"],
        **long_summary(assigned["calibration"]["long_context"], old_long),
        heldout=long_summary(assigned["heldout"]["long_context"], old_long))
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        for name in ("screening.safetensors", "exl3_standard.json"):
            shutil.copyfile(parent / name, stage / name)
        for split, groups in assigned.items():
            rows = [r for group in groups.values() for r in group]
            flat, offsets, report = array("q"), [0], {"records": []}
            _append_to_split(flat, offsets, report, rows, (r["input_ids"] for r in rows))
            path = stage / (split + ".safetensors")
            receipt = checkpoint_io().write_safetensors(path, {
                "input_ids": torch.frombuffer(flat, dtype=torch.int64).clone(), "offsets": torch.tensor(offsets)},
                metadata=dict(schema=manifest["schema"], split=split), hash_algorithm="sha256")
            manifest["splits"][split] = dict(report, file=path.name, sha256=receipt["sha256"])
        atomic_json(stage / "manifest.json", manifest)
        for split in manifest["splits"]:
            load_token_records(stage, split, full=True)
        if sha256_file(parent / "manifest.json") != PARENT_SHA:
            raise ValueError("parent manifest changed during preparation")
        stage.rename(output)
        fsync_directory(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepared = prepare(args.parent, args.output)
    print(json.dumps(dict(sha256=sha256_file(args.output / "manifest.json"),
                          audit=prepared["contract"]["processed_split"],
                          splits={s:{k:v[k] for k in ("count","tokens","sha256","token_stream_sha256")}
                                  for s,v in prepared["splits"].items()}), indent=2))
