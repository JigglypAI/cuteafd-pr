"""Snapshot retained Kimi MC and shipping dSpark assets, or compare a candidate.

Supply both local snapshot directories. Snapshot writes a proposed baseline. Compare
requires its independently retained SHA-256. Run against immutable snapshots with
a C++17 compiler, e.g. inside scripts/build/cuteafd-dev.sh cpu. The checker seeks
over retired routed tensors, hashes kept ranges once per shard across views, and
runs the engine's FP8 arithmetic while original BF16 bytes are in memory.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from release_inventory import MC_REVISION
from transfer_io import atomic_output, checked_parent, parse_json, regular_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/lib"))
import mc_manifest

MC_MANIFEST_HASH = "7a44b5e07de0bc6166b3a5420bca99efe4454e5e421951afe03c176636f5f31d"
DRAFT_REVISION = "c197a09072916cf63172df2d9d4baef0b77ed83a"
DRAFT_FILES = {
    "config.json": "9f1317c5767d909b7a558a28e67b0ae418e512925eb26ca9c615217283bbb9c0",
    "config.py": "2f4381ff2eb9de506c6ba09bc17f83d0aee871f75651f6303b2e4b581e9b4ca1",
    "model.safetensors": "83a4f35d3a68fe69275b548a0658f687b5bddaf48f8201f999ef81b538f1fb5f",
}
FP8_HEADER = ROOT / "native/shared/cuda/fp8_load_quant.h"
FP8_HEADER_HASH = "8e3bc62e0be5a2d7f8e1d6840d52a2ea81f92a2dbdf4856a91f44a5b36ed3332"
FP8_RECIPE = "row-major-e4m3-f32-block128-rne-amax448-qualified-mtp-v3"
CHUNK = 8 << 20
WIDTH = {"BOOL": 1, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
         "BF16": 2, "F16": 2, "I16": 2, "U16": 2, "F32": 4, "I32": 4,
         "U32": 4, "F64": 8, "I64": 8, "U64": 8}


def verify(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, found {actual}")


@contextmanager
def snapshot_file(path):
    # HF snapshots deliberately contain symlinks to shared, immutable blobs.
    # Open the resolved regular file once and bind its identity throughout use.
    with regular_file(path.resolve(strict=True)) as stream:
        def identity(st):
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        initial = identity(os.fstat(stream.fileno()))
        yield stream
        verify(identity(path.stat()), initial, path)


def metadata(root, filename, expected=None, decode=False):
    with snapshot_file(root / filename) as stream:
        if decode:
            if os.fstat(stream.fileno()).st_size > mc_manifest.MAX_JSON_BYTES:
                raise ValueError(f"oversized metadata: {filename}")
            raw = stream.read()
            digest = hashlib.sha256(raw).hexdigest()
        else:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is not None:
            verify(digest, expected, filename)
        return digest, (parse_json(raw) if decode else None)


@contextmanager
def fp8_converter():
    """Compile the CPU entry of the same arithmetic header as the GPU load kernel."""
    if sys.byteorder != "little":
        raise ValueError("FP8 digest requires a little-endian host")
    header = FP8_HEADER.read_bytes()
    verify(hashlib.sha256(header).hexdigest(), FP8_HEADER_HASH, FP8_HEADER.name)
    wrapper = b"""
extern "C" void convert(const uint16_t* src, uint8_t* dst, float* scales, int rows, int cols) {
    using namespace cuteafd_load_quant;
    quantize_unit(src, dst, scales, rows, cols, kBlock, kAmax);
}
"""
    with tempfile.TemporaryDirectory(prefix="pmul-fp8-") as directory:
        library = Path(directory) / "recipe.so"
        (Path(directory) / "fp8_load_quant.h").write_bytes(header)
        subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                        "-I", directory, "-x", "c++", "-", "-o", str(library)],
                       input=b'#include "fp8_load_quant.h"\n' + wrapper, check=True)
        convert = ctypes.CDLL(str(library)).convert
        convert.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        convert.restype = None
        yield convert


def exact_read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated safetensors data")
    return data


def read_header(stream):
    prefix = exact_read(stream, 8)
    size = int.from_bytes(prefix, "little")
    if not 2 <= size <= 64 << 20:
        raise ValueError("invalid safetensors header length")
    raw = exact_read(stream, size)
    header = parse_json(raw)
    header.pop("__metadata__", None)
    ordered = []
    for name, spec in header.items():
        start, end = spec["data_offsets"]
        shape = spec["shape"]
        if (set(spec) != {"shape", "dtype", "data_offsets"} or type(start) != int or type(end) != int
                or not isinstance(shape, list) or any(type(d) != int or d < 0 for d in shape)
                or end - start != math.prod(shape) * WIDTH[spec["dtype"]]):
            raise ValueError(f"bad tensor descriptor: {name}")
        ordered.append((start, end, name))
    cursor = 0
    for start, end, name in sorted(ordered):
        verify(start, cursor, f"{name} offset")
        cursor = end
    verify(stream.tell() + cursor, os.fstat(stream.fileno()).st_size, "shard extent")
    return header, prefix + raw


def tensor_hash(stream, name, spec, convert, file_hash):
    start, end = spec["data_offsets"]
    source = hashlib.sha256()
    def read(size):
        block = exact_read(stream, size)
        source.update(block)
        if file_hash is not None:
            file_hash.update(block)
        return block

    result = dict(dtype=spec["dtype"], shape=spec["shape"], bytes=end-start)
    if convert is None:
        for position in range(start, end, CHUNK):
            read(min(CHUNK, end - position))
    else:
        rows, cols = spec["shape"]
        padded_rows = (rows + 127) // 128 * 128
        if (spec["dtype"] != "BF16" or not 0 < cols <= 65536 or cols % 128 or rows <= 0
                or (rows != padded_rows and not name.endswith(".self_attn.kv_a_proj_with_mqa.weight"))):
            raise ValueError(f"incompatible Kimi FP8 core geometry: {name}")
        codes = ctypes.create_string_buffer(128 * cols)
        grid = (ctypes.c_float * (cols // 128))()
        values, scales = hashlib.sha256(), hashlib.sha256()
        for row in range(0, rows, 128):
            count = min(128, rows - row)
            convert(read(count * cols * 2), codes, grid, count, cols)
            values.update(memoryview(codes).cast("B")[:count * cols])
            scales.update(grid)
        values.update(bytes((padded_rows - rows) * cols))
        result["fp8_compact"] = dict(shape=[padded_rows, cols], values_sha256=values.hexdigest(),
                                     scale_shape=[padded_rows//128, cols//128], scales_sha256=scales.hexdigest())
    result["sha256"] = source.hexdigest()
    return result


def measure_shard(path, names, derived, convert, expected_file_hash=None):
    with snapshot_file(path) as stream:
        header, preamble = read_header(stream)
        base = len(preamble)
        if names is None:
            names = set(header)
        if not names or not names <= header.keys():
            raise ValueError(f"missing retained tensors in {path.name}: {sorted(names - header.keys())[:3]}")
        whole = hashlib.sha256(preamble) if expected_file_hash is not None else None
        if whole is not None and names != header.keys():
            raise ValueError("whole-file digest requires every tensor")
        kept = {}
        for name in sorted(names, key=lambda n: (*header[n]["data_offsets"], n)):
            spec = header[name]
            stream.seek(base + spec["data_offsets"][0])
            kept[name] = tensor_hash(stream, name, spec, convert if name in derived else None, whole)
        if whole is not None:
            verify(whole.hexdigest(), expected_file_hash, path.name)
        return kept


def collect(mc, draft, convert):
    manifest_hash, manifest = metadata(mc, mc_manifest.MANIFEST, MC_MANIFEST_HASH, decode=True)
    mc_manifest.validate(manifest)
    meta = {mc_manifest.MANIFEST: manifest_hash}
    views, shards, derived = {}, defaultdict(set), set()
    for variant in manifest["variants"]:
        index = variant["index"]
        for name, expected in variant["metadata_sha256"].items():
            if name != index:
                meta[name], _ = metadata(mc, name, expected)
        meta[index], parsed = metadata(mc, index, variant["metadata_sha256"][index], decode=True)
        kept = {n: shard for n, shard in parsed["weight_map"].items() if ".block_sparse_moe.experts." not in n}
        del parsed
        views[variant["name"]] = kept
        for name, shard in kept.items():
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"unexpected shard: {shard}")
            shards[shard].add(name)
        if variant["name"] == "original":
            derived = set(variant["core_tensors"])
            if not derived or not derived <= kept.keys():
                raise ValueError("missing runtime FP8 inputs")
    verify(sorted(views), sorted(mc_manifest.FILES), "stored MC views")
    for path in sorted(mc.iterdir()):
        if path.name not in meta and (path.suffix in {".json", ".py", ".model"}):
            meta[path.name], _ = metadata(mc, path.name)

    draft_files = {path.name for path in draft.iterdir() if path.name not in {"README.md", "LICENSE", ".gitattributes"}}
    verify(sorted(draft_files), sorted(DRAFT_FILES), "shipping drafter files")
    draft_meta = {name: metadata(draft, name, digest)[0] for name, digest in DRAFT_FILES.items()
                  if name != "model.safetensors"}
    draft_tensors = measure_shard(draft / "model.safetensors", None, set(), None, DRAFT_FILES["model.safetensors"])

    original = views["original"]
    tensors = {shard: measure_shard(mc / shard, names, {n for n in names & derived if original[n] == shard}, convert)
               for shard, names in sorted(shards.items())}
    return dict(schema="kimi-pmul1x-preservation-v1", mc_revision=MC_REVISION,
                metadata_sha256=meta, views=views, tensors=tensors, fp8_recipe=FP8_RECIPE,
                fp8_recipe_header_sha256=FP8_HEADER_HASH, drafter=dict(repo="Inferact/Kimi-K3.1-Pro-DSpark",
                revision=DRAFT_REVISION, metadata_sha256=draft_meta, shard="model.safetensors",
                shard_sha256=DRAFT_FILES["model.safetensors"], tensors=draft_tensors))


def baseline(path, expected):
    with regular_file(path) as stream:
        raw = stream.read(64 << 20)
        if stream.read(1):
            raise ValueError("oversized baseline")
    verify(hashlib.sha256(raw).hexdigest(), expected, "independent baseline SHA-256")
    return parse_json(raw)


def compare(expected, actual, label="preservation"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{label}: differing keys {sorted(expected.keys() ^ actual.keys())[:3]}")
        for key in expected:
            compare(expected[key], actual[key], f"{label}/{key}")
    elif type(expected) != type(actual) or expected != actual:
        raise ValueError(f"{label}: differs from pinned baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    snapshot = modes.add_parser("snapshot")
    check = modes.add_parser("compare")
    for mode in (snapshot, check):
        mode.add_argument("--mc-snapshot", required=True, type=Path)
        mode.add_argument("--drafter-snapshot", required=True, type=Path)
    snapshot.add_argument("--output", required=True, type=Path)
    check.add_argument("--baseline", required=True, type=Path)
    check.add_argument("--baseline-sha256", required=True, help="independently approved digest")
    args = parser.parse_args()
    roots = (args.mc_snapshot, args.drafter_snapshot)
    if args.mode == "compare":
        expected = baseline(args.baseline, args.baseline_sha256)
    else:
        checked_parent(args.output, roots)
    with fp8_converter() as converter:
        result = collect(*roots, converter)
    if args.mode == "compare":
        compare(expected, result)
        print("All retained tensors, FP8 planes, metadata, and drafter match the pinned baseline.")
    else:
        data = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
        with atomic_output(args.output, roots) as pending:
            pending.write_bytes(data)
        print(f"Proposed preservation baseline SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
