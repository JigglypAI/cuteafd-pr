#!/usr/bin/env python3
"""Score pinned text with the resident LiquidAI BF16 model and its full-sequence head."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from families.lfm3.model import CHECKPOINT, SOURCE_HASHES, load_model
from fidelity_windows import canonical, finish_golden, load_set, validate_reference, verify_snapshot, write_scored_logits


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_set(args.windows, "lfm3")
    if manifest["checkpoint"] != CHECKPOINT:
        raise ValueError("expected the official BF16 reference set")
    identity = verify_snapshot(manifest, args.snapshot)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.snapshot)
    start = time.monotonic()
    entries = []
    layout = {}
    with torch.inference_mode():
        for window in manifest["windows"]:
            tokens = window["tokens"]
            ids = torch.tensor([tokens], dtype=torch.long, device=model.device)
            output = model(input_ids=ids, use_cache=False).logits
            if tuple(output.shape) != (1, len(tokens), model.config.vocab_size):
                raise ValueError("vendor head did not compute one full-vocabulary row per position")
            values = output[0, window["score_from"] - 1:-1].float().cpu().numpy()
            del output
            entry = write_scored_logits(args.out, window, values)
            (args.out / entry["path"] / "meta.json").write_bytes(canonical(entry) + b"\n")
            entries.append(entry)
            layout[window["id"]] = {"tokens": len(tokens), "tokens_sha256": hashlib.sha256(canonical(tokens)).hexdigest()}
            print(f"{entry['id']}: {len(tokens)} tokens, {entry['scored_tokens']} scored", flush=True)
    layers = model.config.num_hidden_layers
    proof = {"schema": "cuteafd.reference.official-full/1", "family": "lfm3", "set_sha256": manifest["set_sha256"],
             "snapshot_identity": identity, "tiling": False, "head": "full-length",
             "layers": layers, "completed_layers": layers, "windows": layout}
    count = sum(e["scored_tokens"] for e in entries)
    meta = dict(snapshot=str(args.snapshot), snapshot_identity=identity, reference="LiquidAI Lfm3ForCausalLM",
                source_pin=SOURCE_HASHES, geometry="official-full", official_full=proof, use_cache=False,
                mtp=False, attention="eager", dtype="bf16", transformers=transformers.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, seconds=time.monotonic() - start,
                scored_tokens=count, nll=sum(e["nll"] * e["scored_tokens"] for e in entries) / count)
    validate_reference({**meta, "windows": entries}, manifest)
    finish_golden(args.out, manifest, entries, **meta)


if __name__ == "__main__":
    main()
