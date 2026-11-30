"""Prepare a K2 probe on CPU, or run its native single-device projection.

source encodes a 128-output slice of one official Kimi MXFP4
routed projection with a small greedy search. Its residual is diagnostic only.
release reads one checksum-verified PMUL1x-F16 K2 unit from a v4 release.
piece reads one routed K2 unit directly from a Campfire encoder piece.
All three compare against the public kindlingai/exlr8 loader. Input rows may
come from a captured routed projection (--activations, --activation-key).
The default uses embedding slices for arithmetic checks.

Build the host library with g++ -std=c++17 -O2 -shared -fPIC conformance.cpp.
Build the device library with nvcc -O3 -arch=sm_120 --shared -Xcompiler=-fPIC k2.cu.
Use -o to place each library in the build cache. Pass its path via --library
to conformance (CPU) or check (one CUDA device). check --repeat N also times
N identical projections per graph replay against a resident dense FP32 matrix.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import re
from functools import cache
from pathlib import Path

import numpy as np
import torch


CODEBOOK = "pmul1x-f16"
ORACLE_REVISION = "94f7b9e887f505b40afa16499cab475ad9ad99da"
KIMI_REVISION = "6d0a0202956796543364d666ab19c6ad1a494ee1"
HIDDEN, INTERMEDIATE, EXPERTS = 3584, 3072, 896


def load_oracle(root):
    import subprocess

    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision != ORACLE_REVISION or subprocess.run(
        ["git", "-C", root, "diff", "--quiet", "HEAD", "--", "loader/exlr8.py"]
    ).returncode:
        raise ValueError(f"expected unmodified public EXLR8 loader at {ORACLE_REVISION}")
    spec = importlib.util.spec_from_file_location("exlr8_oracle", root / "loader/exlr8.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@cache
def source_shards(snapshot):
    # Authenticate the 96 LFS object IDs of the pinned HF revision before using
    # any of them as an expected digest. The filenames come from its HF cache.
    names = {p.name: p.readlink().name for p in snapshot.glob("model-*.safetensors")}
    packed = json.dumps(names, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(packed).hexdigest() != "97ebc92f6cc0cd8b58f9bd9cd50b9439ae82ce874098f2a80a8edec29f031f98":
        raise ValueError("Kimi snapshot LFS manifest differs from the pinned revision")
    return names


@cache
def verify_source_shard(snapshot, name):
    if digest(snapshot / name) != source_shards(snapshot)[name]:
        raise ValueError(f"Kimi source shard hash mismatch: {name}")


def checkpoint_slice(snapshot, weights, name, rows, columns):
    from safetensors import safe_open

    verify_source_shard(snapshot, weights[name])
    with safe_open(snapshot / weights[name], framework="pt", device="cpu") as shard:
        return shard.get_slice(name)[rows, columns].contiguous()


def encode_probe(target, ref, table):
    # Greedy fixture search only. Tail-biting decode defines the final weights,
    # including the first four pair windows that take history from the ring end.
    k, n = target.shape
    tiles = target.reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)
    pairs = tiles[:, ref.tile_perm()].reshape(-1, 128, 2)
    states = torch.zeros(len(tiles), dtype=torch.long)
    steps = torch.arange(16)
    symbols = torch.empty(len(tiles), 128, dtype=torch.long)
    for _ in range(2):
        for pair in range(128):
            candidates = ((states[:, None] << 4) & 0xfffff) | steps
            error = (table[candidates] - pairs[:, pair, None]).square().sum(-1)
            symbols[:, pair] = error.argmin(-1)
            states = ((states << 4) & 0xfffff) | symbols[:, pair]
    # Eight MSB-first nibbles per little-endian 32-bit word.
    words = (symbols.reshape(-1, 16, 8) << torch.arange(28, -1, -4)).sum(-1)
    return words.numpy().astype("<u4").view(np.uint8).reshape(-1, 64)


def source_weight(args, ref, weights, k, n, input_start, output_start):
    name = f"language_model.model.layers.{args.layer}.block_sparse_moe.experts.{args.expert}.{args.proj}"
    rows = slice(output_start, output_start + n)
    def read(suffix, stride):
        cols = slice(input_start // stride, (input_start + k) // stride)
        value = checkpoint_slice(args.snapshot, weights, name + suffix, rows, cols)
        if value.dtype != torch.uint8 or value.shape != (n, k // stride):
            raise ValueError("requested slice exceeds Kimi MXFP4 projection")
        return value
    codes, scales = read(".weight_packed", 2), read(".weight_scale", 32)
    if (scales == 255).any():
        raise ValueError("invalid E8M0 scale")
    w = ref.decode_native(codes, scales, "mxfp4").T.contiguous()
    identity = dict(tensor=name, comparison_source_revision=KIMI_REVISION, input_start=input_start, output_start=output_start,
                    source_slice_sha256=hashlib.sha256(codes.numpy().tobytes() + scales.numpy().tobytes()).hexdigest())
    return w, identity


def source_probe(w, ref):
    k, n = w.shape
    # Normalize channels and include both signs in the side vectors. Derive
    # every scale from the source matrix and round it as a stored F16 scale.
    su = (w.square().mean(1).sqrt().reshape(-1, 128).mean(1).repeat_interleave(128)
          * torch.where(w.sum(1) < 0, -1, 1)).half().float()
    if (su == 0).any():
        raise ValueError("zero input scale")
    normalized = w / su[:, None]
    sv = (normalized.square().mean(0).sqrt() * torch.where(w.sum(0) < 0, -1, 1)).half().float()
    if (sv == 0).any():
        raise ValueError("zero output scale")
    h = ref.hadamard()
    left = h @ (normalized / sv).reshape(-1, 128, n)
    target = (left.reshape(k, -1, 128) @ h).reshape(k, n)
    table = ref.codebook(torch.arange(1 << 20), CODEBOOK)
    # Split along whole input tile rows to bound CPU encoding and oracle memory.
    raw = torch.cat([torch.from_numpy(encode_probe(block, ref, table)) for block in target.split(128)])
    grid = torch.cat([ref.decode_tiles(block, 2, CODEBOOK) for block in raw.split(512)])
    grid = grid.reshape(k // 16, n // 16, 16, 16)
    decoded = ref.reconstruct(grid.permute(0, 2, 1, 3).reshape(k, n), su, sv)
    return raw, su, sv, decoded, dict(kind="greedy MXFP4 source slice")


def verify_release(args):
    # The approved digest is supplied independently of the downloaded files.
    # Geometry, a directory name, and an unpinned adjacent manifest cannot bind
    # the same-shaped Kimi K3 and K3.1 checkpoints to a particular release.
    if digest(args.release_manifest) != args.release_manifest_sha256:
        raise ValueError("untrusted Kimi release manifest digest")
    manifest = json.loads(args.release_manifest.read_text())
    expected = {"job": "kimi-k31-pmul1x-f16", "source_repo": "moonshotai/Kimi-K3.1-Pro",
                "source_revision": "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
                "weights_id": "fd60deec1f24953995872744cf085c3cdae261e73fd203046e5f74f6ee9d9c79"}
    if (any(manifest.get(key) != value for key, value in expected.items())
            or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("release_revision", ""))
            or not manifest.get("release_repo")):
        raise ValueError("manifest origin differs from the Kimi K3.1 Campfire job")
    for suffix in ("index", "k2"):
        file = f"experts/exlr8-layer-{args.layer:03d}.{suffix}.safetensors"
        if digest(args.release / file) != manifest["sha256"][file]:
            raise ValueError(f"Kimi release file differs from trusted manifest: {file}")
    return {key: manifest[key] for key in ("release_repo", "release_revision", *expected)}


def release_probe(args, ref):
    origin = verify_release(args)
    layer = ref.ExpertLayer(str(args.release), args.layer, "cpu")
    if (layer.H, layer.U * 128, layer.E) != (HIDDEN, INTERMEDIATE, EXPERTS):
        raise ValueError("unexpected Kimi routed expert geometry")
    if layer.index.meta.get("layer") != str(args.layer):
        raise ValueError("requested layer differs from release metadata")
    if not 0 <= args.unit < layer.U or not 0 <= args.expert < layer.E:
        raise ValueError("expert/unit outside release")
    f, book, mix = layer.trellis_file(2)
    if mix:
        book = mix["names"][int(mix[""][args.expert])]
    if f.meta["format"] != "exlr8-v4" or book != CODEBOOK:
        raise ValueError(f"expected exlr8-v4 {CODEBOOK}, found {f.meta['format']} {book}")
    p = {"w1": "gate", "w3": "up", "w2": "down"}[args.proj]
    e, u, h = args.expert, args.unit, layer.H
    decoded = layer.half(e, p, u, 2, verify=True)
    if not torch.isfinite(decoded).all():
        raise ValueError("non-finite decoded release weights")
    off, size = layer.t["k2.index"][e, ref.PROJS.index(p), u].tolist()
    raw = f.read(off, size).reshape(-1, 64)
    if p == "down":
        # Release units order tiles by output block, input tile, output tile.
        raw = raw.reshape(h // 128, 8, 8, 64).permute(1, 0, 2, 3).contiguous().reshape(-1, 64)
        su = layer.t["k2.down.suh"][e, 128*u:128*(u+1)]
        sv = layer.t["signs.out"] * layer.t["k2.down.sv_block"][e].repeat_interleave(128)
    else:
        su = layer.t["signs.in"] * layer.t[f"k2.{p}.su_block"][e].repeat_interleave(128)
        sv = layer.t[f"k2.{p}.svh"][e, 128*u:128*(u+1)]
    identity = dict(kind="checksum-verified release unit", origin=origin, layer=args.layer, expert=e, unit=u,
                    projection=p, index_checksum=int(layer.t["k2.checksum"][e, ref.PROJS.index(p), u].item()) % (1 << 64))
    return raw, su.float(), sv.float(), decoded, identity


def piece_probe(args, ref):
    from safetensors import safe_open

    # Campfire's public job identity binds its Moonshot source revision.
    weights_id = "fd60deec1f24953995872744cf085c3cdae261e73fd203046e5f74f6ee9d9c79"
    p = {"w1": "gate", "w3": "up", "w2": "down"}[args.proj]
    hidden, intermediate = HIDDEN, INTERMEDIATE
    if not 0 <= args.unit < intermediate // 128:
        raise ValueError("unit outside Kimi expert")
    channels = slice(128 * args.unit, 128 * (args.unit + 1))
    tiles = slice(8 * args.unit, 8 * (args.unit + 1))
    with safe_open(args.piece, framework="pt", device="cpu") as f:
        m = f.metadata() or {}
        fields = dict(format="exlr8-v2-job", weights_id=weights_id, shared="false",
                      layer=str(args.layer), experts=str(args.expert))
        if any(m.get(k) != v for k, v in fields.items()) or "2" not in m.get("widths", "").split(","):
            raise ValueError("piece does not identify this routed Kimi K2 slot and source")
        ref.check_codebook_text(CODEBOOK, m.get("codebook_k2", m.get("codebook", "")))
        trellis = f.get_slice(f"k2.{p}.trellis")
        k, n = (intermediate, hidden) if p == "down" else (hidden, intermediate)
        if trellis.get_shape() != [1, k // 16, n // 16, 32] or trellis.get_dtype() != "I16":
            raise ValueError("invalid Kimi K2 piece tile shape or dtype")
        signs = f.get_tensor("signs.out" if p == "down" else "signs.in")
        block_suffix, channel_suffix = ("sv_block", "suh") if p == "down" else ("su_block", "svh")
        block = f.get_tensor(f"k2.{p}.{block_suffix}")
        chan = f.get_tensor(f"k2.{p}.{channel_suffix}")
        if (signs.shape != (hidden,) or signs.dtype != torch.int8 or (signs.abs() != 1).any()
                or block.shape != (1, hidden // 128) or chan.shape != (1, intermediate)
                or block.dtype != torch.half or chan.dtype != torch.half
                or not torch.isfinite(block).all() or not torch.isfinite(chan).all()):
            raise ValueError("invalid Kimi K2 piece side vectors")
        scaled = signs.float() * block[0].float().repeat_interleave(128)
        chan = chan[0, channels].float()
        if p == "down":
            raw = trellis[0, tiles, :, :]
            su, sv = chan, scaled
        else:
            raw = trellis[0, :, tiles, :]
            su, sv = scaled, chan
    raw = raw.contiguous().view(torch.uint8).reshape(-1, 64)
    k, n = len(su), len(sv)
    grid = ref.decode_tiles(raw, 2, CODEBOOK).reshape(k // 16, n // 16, 16, 16)
    w = ref.reconstruct(grid.permute(0, 2, 1, 3).reshape(k, n), su, sv)
    with args.piece.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    identity = dict(kind="encoder piece", layer=args.layer, expert=args.expert, unit=args.unit,
                    projection=p, piece_sha256=sha, weights_id=weights_id,
                    encoder_commit=m.get("encoder_commit"))
    return raw, su, sv, w, identity


def prepare(args):
    if args.snapshot.resolve().name != KIMI_REVISION:
        raise ValueError(f"expected Kimi source snapshot {KIMI_REVISION}")
    ref = load_oracle(args.oracle)
    index = args.snapshot / "model.safetensors.index.json"
    if digest(index) != "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925":
        raise ValueError("wrong Kimi source index")
    weights = json.loads(index.read_text())["weight_map"]
    start = 0 if args.command == "source" else 128 * args.unit
    input_start, output_start = (start, 0) if args.proj == "w2" else (0, start)
    if args.command == "source":
        source, trace = source_weight(args, ref, weights, args.inputs, args.outputs, 0, 0)
        raw, su, sv, w, identity = source_probe(source, ref)
    else:
        prepare_unit = piece_probe if args.command == "piece" else release_probe
        raw, su, sv, w, identity = prepare_unit(args, ref)
        source, trace = source_weight(args, ref, weights, len(su), len(sv), input_start, output_start)
    cols = slice(input_start, input_start + len(su))
    if args.activations is None:
        x = checkpoint_slice(args.snapshot, weights, "language_model.model.embed_tokens.weight",
                             slice(1, 34), cols).float()
        witness = dict(kind="embedding slice", revision=KIMI_REVISION, token_ids_half_open=[1, 34])
    else:
        from safetensors import safe_open
        with safe_open(args.activations, framework="pt", device="cpu") as f:
            provenance = dict(layer=str(args.layer), expert=str(args.expert), projection=args.proj,
                              source_revision=KIMI_REVISION)
            if any((f.metadata() or {}).get(key) != value for key, value in provenance.items()):
                raise ValueError("routed activation capture provenance differs from requested slot")
            rows = f.get_slice(args.activation_key)
            if (len(rows.get_shape()) != 2 or rows.get_dtype() not in ("BF16", "F16", "F32")
                    or rows.get_shape()[1] != (INTERMEDIATE if args.proj == "w2" else HIDDEN)):
                raise ValueError("expected floating routed pre-projection rows at full Kimi input width")
            x = rows[:33, cols].float().contiguous()
        witness = dict(kind="provided projection input", tensor=args.activation_key, rows_half_open=[0, 33])
    if x.shape != (33, len(su)) or not torch.isfinite(x).all():
        raise ValueError("invalid projection input rows")
    expected = x @ w
    source_y = x @ source
    if (not torch.isfinite(expected).all() or not torch.isfinite(source_y).all()
            or expected.norm() == 0 or source_y.norm() == 0):
        raise ValueError("degenerate projection witness")
    witness["input_sha256"] = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    identity.update(**trace, oracle=ORACLE_REVISION, codebook=CODEBOOK, width=2, witness=witness,
                    relative_weight_error=float((w - source).norm() / source.norm()),
                    raw_sha256=hashlib.sha256(raw.numpy().tobytes()).hexdigest())
    metric = "embedding_smoke_output_error" if args.activations is None else "routed_activation_output_error"
    identity[metric] = float((expected - source_y).norm() / source_y.norm())
    with args.output.open("xb") as f:
        np.savez(f, raw=raw.numpy(), su=su.numpy(), sv=sv.numpy(), x=x.numpy(),
                 expected=expected.numpy(), oracle_weight=w.numpy(), identity=json.dumps(identity, sort_keys=True))
    print(json.dumps(identity, sort_keys=True))


def conformance(args):
    lib = ctypes.CDLL(str(args.library.resolve()))
    lib.pmul1x_centered_table.argtypes = [ctypes.c_void_p]
    lib.pmul1x_centered_table.restype = None
    lib.pmul1x_decode_tiles.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.pmul1x_decode_tiles.restype = None
    table = np.empty((1 << 20, 2), np.int16)
    lib.pmul1x_centered_table(table.ctypes.data)
    digest = hashlib.sha256(table.astype("<i2", copy=False).tobytes()).hexdigest()
    if digest != "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8":
        raise ValueError(f"codebook differs from EXLR8 FORMAT.md: {digest}")
    ref = load_oracle(args.oracle)
    with np.load(args.fixture, allow_pickle=False) as f:
        raw = np.ascontiguousarray(f["raw"])
    if raw.ndim != 2 or raw.shape[1] != 64 or raw.dtype != np.uint8 or not raw.shape[0]:
        raise ValueError("invalid K2 tiles")
    for batch in range(0, len(raw), 256):
        tiles = raw[batch:batch+256]
        actual = np.empty((len(tiles), 16, 16), np.float32)
        lib.pmul1x_decode_tiles(tiles.ctypes.data, len(tiles), actual.ctypes.data)
        expected = ref.decode_tiles(torch.from_numpy(tiles), 2, CODEBOOK).numpy()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    print(json.dumps(dict(states=len(table), table_sha256=digest, bit_exact_tiles=len(raw))))


def native(args):
    lib = ctypes.CDLL(str(args.library.resolve()))
    split = args.kernel != "scalar"
    project = getattr(lib, f"pmul1x_k2_project_{args.kernel}") if split else lib.pmul1x_k2_project
    size_arg = [ctypes.c_size_t] if split else []
    project.argtypes = [ctypes.c_void_p] * 6 + size_arg + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    project.restype = ctypes.c_int
    baseline = None
    with np.load(args.fixture, allow_pickle=False) as f:
        if args.repeat:
            baseline = torch.from_numpy(f["oracle_weight"]).contiguous().cuda()
        identity = json.loads(str(f["identity"]))
        if (identity.get("codebook") != CODEBOOK or identity.get("width") != 2
                or hashlib.sha256(f["raw"].tobytes()).hexdigest() != identity["raw_sha256"]):
            raise ValueError("wrong codebook, width or tile digest")
        raw, su, sv, x, expected = [torch.from_numpy(f[key]).contiguous().cuda()
                                    for key in ("raw", "su", "sv", "x", "expected")]
    k, n = su.numel(), sv.numel()
    if (su.ndim != 1 or sv.ndim != 1 or not k or not n or k % 128 or n % 128
            or raw.shape != (k * n // 256, 64) or raw.dtype != torch.uint8
            or x.shape != (33, k) or expected.shape != (33, n)
            or any(t.dtype != torch.float32 for t in (su, sv, x, expected))):
        raise ValueError("invalid K2 projection buffers")
    scratch = torch.empty(x.shape[0] * ((k // 128) * n if split else k + n), device=x.device)
    y = torch.empty((len(expected) + 1, n), device=x.device)
    stream = torch.cuda.current_stream()
    args_ptr = [t.data_ptr() for t in (x, raw, su, sv, scratch, y)]
    if split:
        args_ptr.append(scratch.numel())
    torch.set_float32_matmul_precision("highest")
    prefix = None
    for rows in (1, 8, 33):
        def launch():
            code = project(*args_ptr, rows, k, n, torch.cuda.current_stream().cuda_stream)
            if code:
                raise RuntimeError(f"projection launch returned CUDA error {code}")
        y.fill_(float("inf"))
        launch()
        if not torch.isposinf(y[rows:]).all():
            raise ValueError("native projection overwrote output guard rows")
        ref = expected[:rows]
        actual = y[:rows]
        if prefix is not None and not torch.equal(actual[:len(prefix)].view(torch.int32), prefix):
            raise ValueError("native output changed with row count")
        prefix = actual.clone().view(torch.int32)
        if rows > 1:
            original = x[:rows].clone()
            x[:rows].copy_(original.flip(0))
            launch()
            if not torch.equal(actual.flip(0).view(torch.int32), prefix):
                raise ValueError("native projection depends on neighboring rows or row index")
            x[:rows].copy_(original)
            launch()
        error = (actual - ref).norm() / ref.norm()
        if not math.isfinite(error.item()) or error.item() > 2e-5:
            raise ValueError(f"{rows} rows: relative output error {error.item()}")
        result = dict(rows=rows, inputs=k, outputs=n, relative_l2=error.item(),
                      max_abs=(actual - ref).abs().max().item())
        if args.repeat:
            dense_y = torch.empty_like(actual)
            def dense():
                torch.mm(x[:rows], baseline, out=dense_y)
            dense()
            torch.testing.assert_close(dense_y, ref, atol=2e-6, rtol=2e-5)
            for name, op in (("native", launch), ("dense_fp32", dense)):
                # One untimed replay and one timed graph for each arm. Capture
                # the same repeat count to remove Python launch gaps.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(args.repeat):
                        op()
                observed = actual if name == "native" else dense_y
                observed.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(observed, ref, atol=2e-6, rtol=2e-5)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                graph.replay()
                end.record(stream)
                end.synchronize()
                result[name + "_us"] = 1000 * start.elapsed_time(end) / args.repeat
        print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("source", "release", "piece"):
        p = commands.add_parser(name)
        p.add_argument("--oracle", required=True, type=Path)
        p.add_argument("--snapshot", required=True, type=Path)
        p.add_argument("--activations", type=Path, help="captured rows for this routed expert and projection")
        p.add_argument("--activation-key", default="x", help="safetensors key for [rows, full projection input]")
        p.add_argument("--layer", type=int, default=1)
        p.add_argument("--expert", type=int, default=0)
        p.add_argument("--proj", choices=("w1", "w2", "w3"), default="w1")
        p.add_argument("--output", type=Path, required=True)
        if name == "source":
            p.add_argument("--inputs", type=int, choices=(128, 256, 3072, 3584), default=256)
            p.add_argument("--outputs", type=int, choices=(128, 256, 3072, 3584), default=128)
        if name == "release":
            p.add_argument("--release", type=Path, required=True)
            p.add_argument("--release-manifest", type=Path, required=True)
            p.add_argument("--release-manifest-sha256", required=True)
        if name == "piece":
            p.add_argument("--piece", type=Path, required=True)
        if name in ("piece", "release"):
            p.add_argument("--unit", type=int, default=0)
    host = commands.add_parser("conformance")
    host.add_argument("--oracle", required=True, type=Path)
    host.add_argument("--library", required=True, type=Path)
    host.add_argument("--fixture", required=True, type=Path)
    check = commands.add_parser("check")
    check.add_argument("--library", required=True, type=Path)
    check.add_argument("--fixture", required=True, type=Path)
    check.add_argument("--kernel", choices=("scalar", "split", "mma"), default="scalar")
    check.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "conformance":
        conformance(args)
    elif args.command == "check":
        if args.repeat < 0:
            parser.error("--repeat must be nonnegative")
        native(args)
    else:
        if not 0 <= args.expert < EXPERTS or not 1 <= args.layer <= 92:
            parser.error("routed Kimi slot must lie in layers 1..92 and experts 0..895")
        prepare(args)


if __name__ == "__main__":
    main()
