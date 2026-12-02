"""Qualify native dense, local MoE, global MoE and post-window Ergo paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ergo.forward import load_family, qualify_forward
from ergo.recipe import SOURCE_REPO, SOURCE_REVISION
from kimi_k3.uniform_k2.storage import atomic_json, sha256_file
from panel_corpus import load_token_records


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.corpus / "manifest.json").read_text())
    if (manifest["source"]["repo_id"], manifest["source"]["revision"]) != (SOURCE_REPO, SOURCE_REVISION):
        raise ValueError("preflight corpus did not use the pinned Ergo source")
    records = load_token_records(args.corpus, "heldout", full=True)
    # The longer real prompt crosses the 512-token local window; the second
    # exercises an independent routing distribution. Keep their actual tails.
    selected = []
    for count, component in ((545, "agentic"), (73, "long_context")):
        record = next((r for r in records if r["component"] == component and len(r["input_ids"]) >= count), None)
        if record is None:
            raise ValueError(f"no heldout {component} record with at least {count} tokens")
        selected.append((record["id"], record["input_ids"][-count:]))
    family = load_family(args.reference, args.snapshot, "cuda:0")
    hidden = [family.embed(ids) for _, ids in selected]
    family.release_outer()
    checks = []
    for i in range(4):
        block = family.load_layer(i)
        for j, state in enumerate(hidden):
            hidden[j], check = qualify_forward(family, block, i, state)
            checks.append(check | {"record": selected[j][0]})
        family.release_layer(block)
        del block
    result = dict(source=SOURCE_REPO, revision=SOURCE_REVISION,
                  corpus_sha256=sha256_file(args.corpus / "manifest.json"), checks=checks,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    atomic_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
