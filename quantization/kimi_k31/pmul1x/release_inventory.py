"""Plan a lossless community K2 expert transfer into the pinned Kimi MC.

Reads the existing MC index and Campfire /api/jobs JSON. Once Campfire names a
release, supply its immutable HF /api/models/REPO/revision/COMMIT?blobs=true
metadata to record the index and K2 file sizes and SHA256s. It never downloads
payloads or writes checkpoints. --mapping emits every routed projection as JSONL.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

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


def release_lock(job, remote):
    repo = (job.get("release") or {}).get("hf")
    if not repo or remote.get("id") != repo or not re.fullmatch("[0-9a-f]{40}", remote.get("sha", "")):
        raise ValueError("HF inventory is not the immutable release identified by Campfire")
    siblings = {item["rfilename"]: item for item in remote["siblings"]}
    shas, sizes = {}, {}
    for path in selected_files():
        entry = siblings[path]
        blob = entry.get("lfs", {})
        if not re.fullmatch("[0-9a-f]{64}", blob.get("sha256", "")) or blob.get("size", 0) <= 0:
            raise ValueError(f"missing HF LFS digest/size: {path}")
        shas[path], sizes[path] = blob["sha256"], blob["size"]
    return dict(job=JOB, source_repo=SOURCE, source_revision=REVISION, weights_id=WEIGHTS_ID,
                release_repo=repo, release_revision=remote["sha"], sha256=shas, sizes=sizes)


def preserved_views(snapshot, original):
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
    args = p.parse_args()
    job = community_job(json.loads(args.jobs.read_text()))
    raw = (args.mc_snapshot / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MC_INDEX_SHA256:
        raise ValueError("target index differs from the pinned Kimi K3.1 MC")
    index = json.loads(raw)["weight_map"]
    digest = hashlib.sha256()
    count = 0
    with (args.mapping.open("xb") if args.mapping else open("/dev/null", "wb")) as out:
        for row in mappings(index):
            data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            out.write(data)
            digest.update(data)
            count += 1
    result = dict(job=JOB, mc_revision=MC_REVISION, source_revision=REVISION,
                  release=job.get("release"), uploaded_slots=job["uploaded"], slots=job["slots"],
                  routed_projections=count, retired_mcg_expert_tensors=4*count,
                  preserved_indexed_mc_tensors=len(index)-4*count,
                  physical_mc_views=preserved_views(args.mc_snapshot, index),
                  mapping_sha256=digest.hexdigest(), selected_remote_files=2*LAYERS,
                  projected_k2_tile_bytes=count*HIDDEN*INTERMEDIATE//4,
                  source_units=count*INTERMEDIATE//128)
    if args.release_lock and not args.hf_release:
        p.error("--release-lock needs --hf-release")
    if args.hf_release:
        lock = release_lock(job, json.loads(args.hf_release.read_text()))
        result["remote_stage_bytes"] = sum(lock["sizes"].values())
        if args.release_lock:
            manifest = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
            with args.release_lock.open("xb") as f:
                f.write(manifest)
            result["proposed_release_manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
