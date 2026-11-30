"""Plan a lossless community K2 expert transfer into the pinned Kimi MC.

Reads the existing MC index and Campfire /api/jobs JSON. Once Campfire names a
release, supply its immutable HF /api/models/REPO/revision/COMMIT?blobs=true
metadata to record the index and K2 file sizes and SHA256s. It never downloads
payloads or writes checkpoints. --mapping emits every routed projection as JSONL.
The name-to-shard inventory covers indexed names. Use preservation.py to
fingerprint retained tensor content and compare the candidate checkpoint.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

from transfer_io import atomic_output, checked_parent, parse_json, regular_file

JOB = "kimi-k31-pmul1x-f16"
SOURCE = "moonshotai/Kimi-K3.1-Pro"
REVISION = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
WEIGHTS_ID = "fd60deec1f24953995872744cf085c3cdae261e73fd203046e5f74f6ee9d9c79"
MC_REVISION = "1455b31b0acc53f36df916864fb541d9f536b3f8"
MC_INDEX_SHA256 = "130ce49498101c711d435a38d39ba69edbadd109d91117242c465b3ca34735ac"
LAYERS, EXPERTS, HIDDEN, INTERMEDIATE = 92, 896, 3584, 3072
PROJECTIONS = (("gate", "w1"), ("up", "w3"), ("down", "w2"))


def community_job(jobs):
    matches = [job for job in jobs if job["job"] == JOB]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous Kimi Campfire job")
    job = matches[0]
    if (job.get("weights") != dict(hf=SOURCE, revision=REVISION, id=WEIGHTS_ID)
            or job.get("model") != "Kimi-K3.1-Pro"
            or job.get("codebooks") != ["pmul1x-f16"]
            or (job["layers"], job["experts"]) != (LAYERS, EXPERTS + 1)):
        raise ValueError("unexpected community model, codec, or source revision")
    return job


def selected_files():
    for layer in range(1, LAYERS + 1):
        for store in ("index", "k2"):
            yield f"experts/exlr8-layer-{layer:03d}.{store}.safetensors"


def checked_names(mapping):
    if set(mapping) != {"tensor_prefix", "expert_names"} or mapping["tensor_prefix"] != "language_model.model.layers.":
        raise ValueError("unexpected Kimi source tensor prefix")
    names = mapping["expert_names"]
    routed = {p: f"block_sparse_moe.experts.{{e}}.{hf}" for p, hf in PROJECTIONS}
    if (not isinstance(names, dict) or any(names.get(p) != value for p, value in routed.items())
            or (names.keys() - routed.keys()) - {"shared." + p for p in routed}
            or any(not isinstance(v, str) or not v for v in names.values())):
        raise ValueError("missing or swapped Kimi source expert names")
    return mapping


def release_lock(job, remote, mapping):
    repo = (job.get("release") or {}).get("hf")
    if not repo:
        raise ValueError("Campfire has not published this release yet")
    if remote.get("id") != repo or not re.fullmatch("[0-9a-f]{40}", remote.get("sha", "")):
        raise ValueError("HF inventory is not the immutable release identified by Campfire")
    siblings = {item["rfilename"]: item for item in remote["siblings"]}
    if len(siblings) != len(remote["siblings"]):
        raise ValueError("duplicate sibling in HF release information")
    shas, sizes = {}, {}
    for path in selected_files():
        entry = siblings[path]
        blob = entry.get("lfs", {})
        if not re.fullmatch("[0-9a-f]{64}", blob.get("sha256", "")) or type(blob.get("size")) is not int or blob["size"] <= 0:
            raise ValueError(f"missing HF LFS digest/size: {path}")
        shas[path], sizes[path] = blob["sha256"], blob["size"]
    return dict(schema="cuteafd.kimi-release-lock/1", names=checked_names(mapping), job=JOB, source_repo=SOURCE, source_revision=REVISION, weights_id=WEIGHTS_ID,
                release_repo=repo, release_revision=remote["sha"], sha256=shas, sizes=sizes)


def name_to_shard_inventory(snapshot, original):
    manifest = (snapshot / "cuteafd-mc.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "7a44b5e07de0bc6166b3a5420bca99efe4454e5e421951afe03c176636f5f31d":
        raise ValueError("wrong MC view manifest")
    view_manifest = json.loads(manifest)
    results = {}
    for variant in view_manifest["variants"]:
        for name, wanted in variant["metadata_sha256"].items():
            with (snapshot / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != wanted:
                    raise ValueError(f"{variant['name']}: altered view metadata {name}")
        view = (original if variant["name"] == "original" else
                json.loads((snapshot / variant["index"]).read_bytes())["weight_map"])
        keep = {}
        expert_count = 0
        for name, shard in view.items():
            if ".block_sparse_moe.experts." in name:
                if original.get(name) != shard:
                    raise ValueError(f"{variant['name']}: expert source mapping differs from original: {name}")
                expert_count += 1
            else:
                keep[name] = shard
        if expert_count != 4 * LAYERS * EXPERTS * 3 or not set(variant["core_tensors"]) <= keep.keys():
            raise ValueError(f"{variant['name']}: incomplete routed/core inventory")
        serialized = json.dumps(keep, sort_keys=True, separators=(",", ":")).encode()
        results[variant["name"]] = dict(retained_nonexpert_tensors=len(keep), core_tensors=len(variant["core_tensors"]),
                                        retained_mapping_sha256=hashlib.sha256(serialized).hexdigest(),
                                        source_view_fingerprint=variant["fingerprint"])
    return results


def mappings(index):
    for layer in range(1, LAYERS + 1):
        for expert in range(EXPERTS):
            for projection, target in PROJECTIONS:
                prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.{target}"
                names = [prefix + "." + s for s in ("trellis", "suh", "svh", "mcg")]
                shards = {index[name] for name in names}
                if len(shards) != 1:
                    raise ValueError(f"unreviewed split in pinned MC expert {prefix}")
                yield dict(layer=layer, expert=expert, projection=projection, k=2,
                           units=INTERMEDIATE // 128, target_prefix=prefix, mc_shard=shards.pop())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--mc-snapshot", type=Path, required=True)
    p.add_argument("--hf-release", type=Path)
    p.add_argument("--release-lock", type=Path, help="write a proposed trust manifest for review")
    p.add_argument("--mapping", type=Path)
    p.add_argument("--source-names", type=Path, help="independently reviewed tensor_prefix and expert_names JSON")
    args = p.parse_args()
    if args.release_lock and not args.hf_release:
        p.error("--release-lock needs --hf-release")
    if args.hf_release and not args.source_names:
        p.error("--hf-release needs --source-names")
    outputs = [path for path in (args.mapping, args.release_lock) if path]
    for path in outputs:
        checked_parent(path, [args.mc_snapshot])
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if len(set(path.resolve() for path in outputs)) != len(outputs):
        p.error("mapping and release lock need distinct destinations")
    with regular_file(args.jobs) as stream:
        jobs_data = stream.read()
    job = community_job(parse_json(jobs_data))
    raw = (args.mc_snapshot / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MC_INDEX_SHA256:
        raise ValueError("target index differs from the pinned Kimi K3.1 MC")
    index = json.loads(raw)["weight_map"]
    result = dict(job=JOB, mc_revision=MC_REVISION, source_revision=REVISION,
                  release=job.get("release"), uploaded_slots=job["uploaded"], slots=job["slots"],
                  jobs_response=dict(path=str(args.jobs), sha256=hashlib.sha256(jobs_data).hexdigest()),
                  name_to_shard_inventory=name_to_shard_inventory(args.mc_snapshot, index),
                  selected_remote_files=2*LAYERS)
    lock = None
    if args.hf_release:
        with regular_file(args.hf_release) as stream:
            remote = stream.read()
        with regular_file(args.source_names) as stream:
            mapping = parse_json(stream.read())
        lock = release_lock(job, parse_json(remote), mapping)
        lock["evidence"] = dict(jobs=result["jobs_response"], hf_release=dict(
            path=str(args.hf_release), sha256=hashlib.sha256(remote).hexdigest()))
        result["remote_stage_bytes"] = sum(lock["sizes"].values())

    digest = hashlib.sha256()
    count = 0
    with ExitStack() as outputs:
        temp = outputs.enter_context(atomic_output(args.mapping, [args.mc_snapshot])) if args.mapping else None
        with (temp.open("xb") if temp else open("/dev/null", "wb")) as out:
            for row in mappings(index):
                data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                out.write(data)
                digest.update(data)
                count += 1
        if count != LAYERS * EXPERTS * len(PROJECTIONS):
            raise ValueError("incomplete projection mapping")
        if args.release_lock:
            manifest = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
            outputs.enter_context(atomic_output(args.release_lock, [args.mc_snapshot])).write_bytes(manifest)
            result["proposed_release_manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    result.update(routed_projections=count, retired_mcg_expert_tensors=4*count,
                  indexed_nonexpert_names=len(index)-4*count,
                  mapping_sha256=digest.hexdigest(), projected_k2_tile_bytes=count*HIDDEN*INTERMEDIATE//4,
                  source_units=count*INTERMEDIATE//128)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
