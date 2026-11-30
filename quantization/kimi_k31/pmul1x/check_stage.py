"""Exercise unit re-layout and atomic output verification on real K2 fixture bytes."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from extract_expert import publish_stage, signed_side, unit_grid, unit_stream
from probe import CODEBOOK, load_oracle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    args = p.parse_args()
    load_oracle(args.oracle)
    sys.path.insert(0, str(args.oracle))
    from exlr8writer.api import _tile_halves  # Public writer, pinned with loader.
    with np.load(args.fixture, allow_pickle=False) as f:
        meta = json.loads(str(f["identity"]))
        raw = np.ascontiguousarray(f["raw"])
        if meta["codebook"] != CODEBOOK or meta["raw_sha256"] != hashlib.sha256(raw.tobytes()).hexdigest():
            raise ValueError("invalid source-backed K2 fixture")
        su, sv = torch.from_numpy(f["su"]).half(), torch.from_numpy(f["sv"]).half()
    k, n = len(su), len(sv)
    if k % 128 or n % 128 or min(k, n) < 256:
        raise ValueError("both dimensions must contain at least two Hadamard blocks")
    grid = raw.view("<i2").reshape(k//16, n//16, 32)
    # This witness uses real signed block scales from the official MXFP4 slice.
    signs = torch.sign(su).to(torch.int8)
    block = su.abs()[::128]
    if not torch.equal(signed_side(signs, block).view(torch.int16), su.view(torch.int16)):
        raise ValueError("source FP16 block sign expansion differs")
    with tempfile.TemporaryDirectory() as tmp:
        for proj in ("gate", "up", "down"):
            h, i = (n, k) if proj == "down" else (k, n)
            streams = _tile_halves(proj, grid, h, i)
            parts = [unit_grid(torch.frombuffer(bytearray(data), dtype=torch.uint8), proj, h) for data in streams]
            packed = torch.cat(parts, dim=0 if proj == "down" else 1)
            if packed.numpy().tobytes() != raw.tobytes():
                raise ValueError(f"original {proj} tile grid differs from public writer round-trip")
            expected = {"tiles": (proj, [hashlib.sha256(data).digest() for data in streams])}
            fields = {"tiles": packed.view(torch.int16), "su": su, "sv": sv}
            target = Path(tmp) / (proj + ".safetensors")
            identity = {"kind": "source-backed layout witness", "projection": proj}
            publish_stage(target, fields, expected, identity)
            try:
                publish_stage(target, fields, expected, identity)
            except FileExistsError:
                pass
            else:
                raise ValueError("concurrent stage clobbered existing destination")
            corrupt = dict(fields, tiles=fields["tiles"].clone())
            corrupt["tiles"][0, 0, 0] ^= 1
            invalid = target.with_suffix(".invalid")
            try:
                publish_stage(invalid, corrupt, expected, identity)
            except ValueError as e:
                if "differs from community bytes" not in str(e) or invalid.exists():
                    raise
            else:
                raise ValueError("failed to reject mismatched unit")
            print(json.dumps(dict(projection=proj, units=len(streams), bytes=raw.nbytes,
                                  hash=hashlib.sha256(packed.numpy().tobytes()).hexdigest())))


if __name__ == "__main__":
    main()
