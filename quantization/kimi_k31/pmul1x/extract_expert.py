"""Stage one routed Kimi expert from a pinned EXLR8 K2 release without decoding.

The output is a standalone safetensors staging artifact for the packed expert
ABI. It contains only W1/W3/W2 tile grids and signed FP16 side vectors. It is
never written into an MC snapshot. The trust manifest comes from an independently
approved release inventory. Only the combined signed FP16 side values are kept.
Use a separate output volume with room for private copies of one input layer.
--all-experts publishes individually verified experts. Completed outputs remain
usable if a later expert fails. Resume remaining experts with --expert.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from public_oracle import load_oracle
from release_inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, PROJECTIONS
from transfer_io import atomic_output, checked_parent
from verified_release import verified_layer

CODEBOOK = "pmul1x-f16"


def unit_grid(raw, projection, hidden):
    # One unit covers 128 channels of the expert's intermediate dimension.
    # Gate/up runs are already in tile-grid order; down runs group output
    # blocks before input tiles. Preserve all 64 bytes of every tile.
    if raw.dtype != torch.uint8 or raw.numel() != 32 * hidden or hidden % 128:
        raise ValueError("invalid K2 unit geometry")
    if projection == "down":
        return raw.reshape(hidden // 128, 8, 8, 64).permute(1, 0, 2, 3).reshape(8, hidden // 16, 64)
    if projection in ("gate", "up"):
        return raw.reshape(hidden // 16, 8, 64)
    raise ValueError(f"unknown projection {projection}")


def unit_stream(grid, projection, unit):
    if projection == "down":
        return grid[8*unit:8*(unit+1)].reshape(8, -1, 8, 64).permute(1, 0, 2, 3).contiguous().flatten()
    return grid[:, 8*unit:8*(unit+1)].contiguous().flatten()


def signed_side(sign, block):
    if sign.dtype != torch.int8 or (sign.abs() != 1).any() or sign.numel() != 128 * block.numel():
        raise ValueError("invalid hidden-side sign vector")
    if block.dtype != torch.float16 or not torch.isfinite(block).all():
        raise ValueError("invalid hidden-side FP16 block scale")
    # Flip just the sign bit, including for signed zero.
    flips = (sign < 0).to(torch.int16) << 15
    return (block.repeat_interleave(128).contiguous().view(torch.int16) ^ flips).view(torch.float16)


def extract(layer, ref, expert):
    if not 0 <= expert < layer.E:
        raise ValueError("expert outside verified layer")
    f, cb, mixed = layer.trellis_file(2)
    indices, checksums = layer.t["k2.index"], layer.t["k2.checksum"]
    shape = (layer.E, 3, layer.U)
    if (indices.dtype != torch.int64 or indices.shape != (*shape, 2)
            or layer.index.header["k2.checksum"]["dtype"] != "U64" or checksums.shape != shape):
        raise ValueError("invalid K2 index or checksum geometry")
    extra = []
    if mixed:
        code = mixed[""][expert:expert+1]
        if (mixed[""].shape != (layer.E,) or code.dtype != torch.uint8
                or len(set(mixed["names"])) != len(mixed["names"])):
            raise ValueError("invalid mixed-codebook id representation")
        resolved = mixed["names"][int(code.item())]
        extra = [code]
    else:
        resolved = cb
    if resolved != CODEBOOK:
        raise ValueError(f"expert selects {resolved}, expected {CODEBOOK}")

    tensors, expected = {}, {}
    for proj, hf in PROJECTIONS:
        p = f"k2.{proj}."
        if proj == "down":
            sign, block, channel = (layer.t["signs.out"], layer.t[p+"sv_block"][expert],
                                    layer.t[p+"suh"][expert])
        else:
            sign, block, channel = (layer.t["signs.in"], layer.t[p+"su_block"][expert],
                                    layer.t[p+"svh"][expert])
        if (sign.shape != (HIDDEN,) or block.shape != (HIDDEN // 128,) or
                channel.shape != (INTERMEDIATE,) or channel.dtype != torch.float16
                or not torch.isfinite(channel).all()):
            raise ValueError(f"invalid {proj} side vector")
        hidden_side = signed_side(sign, block)
        prefix = f"language_model.model.layers.{layer.L}.block_sparse_moe.experts.{expert}.{hf}"
        tensors[prefix+".suh"], tensors[prefix+".svh"] = (
            (channel, hidden_side) if proj == "down" else (hidden_side, channel))
        projection = ref.PROJS.index(proj)
        bounds = f.header[f"trellis.{proj}.{cb}"]
        if bounds["dtype"] != "U8":
            raise ValueError(f"{proj} trellis is not uint8")
        lo, hi = (f.start + off for off in bounds["data_offsets"])
        size = HIDDEN * 32
        stride = ((size + 65535) // 65536) * 65536 if f.meta["pad_halves"] == "true" else size
        if hi - lo != layer.E * layer.U * stride or bounds["shape"] != [hi-lo]:
            raise ValueError(f"{proj}: unexpected trellis extent")
        parts, digests = [], []
        for u in range(layer.U):
            off, length = layer.t["k2.index"][expert, projection, u].tolist()
            if length != size or off != lo + (expert * layer.U + u) * stride:
                raise ValueError(f"{proj} unit {u} outside its K2 store")
            data = f.read(off, length)
            want = int(layer.t["k2.checksum"][expert, projection, u]) % (1 << 64)
            if ref.xxh64(data, channel[128*u:128*(u+1)], block, *extra) != want:
                raise ValueError(f"{proj} unit {u}: original XXH64 mismatch")
            parts.append(unit_grid(data, proj, HIDDEN))
            digests.append(hashlib.sha256(data.numpy().tobytes()).digest())
        name = prefix + ".trellis"
        tensors[name] = torch.cat(parts, dim=0 if proj == "down" else 1).contiguous().view(torch.int16)
        expected[name] = (proj, digests)
    return tensors, expected


def publish_stage(path, tensors, expected, metadata):
    # Same-filesystem link publishes a fully verified file without replacing
    # another writer's result. Exceptions cannot expose a partial destination.
    with atomic_output(path) as tmp:
        save_file(tensors, str(tmp), metadata=metadata)
        with safe_open(str(tmp), framework="pt", device="cpu") as sf:
            if set(sf.keys()) != set(tensors) or sf.metadata() != metadata:
                raise ValueError("staged file inventory or metadata changed")
            for name, tensor in tensors.items():
                stored = sf.get_tensor(name)
                if stored.dtype != tensor.dtype or stored.shape != tensor.shape:
                    raise ValueError(f"{name}: staged dtype or shape changed")
                if name not in expected:
                    if not torch.equal(stored.view(torch.int16), tensor.view(torch.int16)):
                        raise ValueError(f"{name}: signed FP16 side bytes changed")
                    continue
                proj, unit_digests = expected[name]
                grid = stored.view(torch.uint8)
                for u, want in enumerate(unit_digests):
                    got = hashlib.sha256(unit_stream(grid, proj, u).numpy().tobytes()).digest()
                    if got != want:
                        raise ValueError(f"{name}: staged unit {u} differs from community bytes")
        with tmp.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", required=True, type=Path)
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--release-manifest", required=True, type=Path)
    p.add_argument("--release-manifest-sha256", required=True)
    p.add_argument("--layer", required=True, type=int, choices=range(1, LAYERS+1), metavar="1..92")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--expert", type=int, choices=range(EXPERTS), metavar="0..895")
    selection.add_argument("--all-experts", action="store_true", help="verify layer once, stage each expert into --output directory")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--format-witness", action="store_true", help="require the generated two-expert fixture schema and mark every output as test data")
    args = p.parse_args()
    torch.set_num_threads(1)
    output = args.output
    protected = [args.release, args.oracle]
    parent = checked_parent(output / "stage" if args.all_experts else output, protected)
    if not args.all_experts and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    ref = load_oracle(args.oracle)
    with verified_layer(args, ref, parent) as (layer, origin):
        for expert in range(layer.E) if args.all_experts else (args.expert,):
            path = output / f"layer-{args.layer:03d}-expert-{expert:03d}.safetensors" if args.all_experts else output
            tensors, expected = extract(layer, ref, expert)
            stage_format = "cuteafd.generated-k2-stage/1" if args.format_witness else "cuteafd.pmul1x-k2-expert-stage/1"
            metadata = dict(format=stage_format, codebook=CODEBOOK,
                            layer=str(args.layer), expert=str(expert), k="2",
                            source=json.dumps(origin, sort_keys=True), release_manifest_sha256=args.release_manifest_sha256)
            checksum = publish_stage(path, tensors, expected, metadata)
            print(json.dumps(dict(path=str(path), sha256=checksum, tensors=len(tensors),
                                  verified_units=sum(len(v[1]) for v in expected.values()))))


if __name__ == "__main__":
    main()
