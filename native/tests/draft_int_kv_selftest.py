"""Focused native K1 integer GQA drafter-plane selftest.

Compile the companion test-only library inside the matching CUDA dev image:
  nvcc -std=c++17 -O3 -arch=sm_120 -shared -Xcompiler=-fPIC \
      native/tests/draft_int_kv_selftest.cu -o /path/to/libdraft_int_kv_test.so
Then, under a GPU lease:
  python native/tests/draft_int_kv_selftest.py LIBRARY --b12x-root FROZEN_K1_TREE

Use sm_121 for an ARM64 Spark build. The K1 tree is the exact fixture commit,
not the current shipping submodule. No production ABI or format is enabled.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--b12x-root", required=True, type=Path)
    args = parser.parse_args()
    fixture = json.loads((ROOT / "scripts/fixtures/kv-int-records.json").read_text())
    spec = importlib.util.spec_from_file_location(
        "kv_int_record_fixture", ROOT / "python/tools/kv_int_record_fixture.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    kvq, groups, test_path = gen.load(args.b12x_root)
    assert hashlib.sha256(Path(kvq.__file__).read_bytes()).hexdigest() == fixture["kv_int_quant_sha256"]
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == fixture["inputs_sha256"]
    assert kvq.KV_INT_LAYOUT_VERSION == fixture["layout_version"]

    lib = C.CDLL(str(args.library.resolve()))
    test = lib.draft_int_kv_test
    test.argtypes = [C.c_int] * 4 + [C.c_void_p, C.c_void_p, C.c_int,
                                    C.c_void_p, C.POINTER(C.c_uint64)]
    test.restype = C.c_int
    stream = torch.cuda.current_stream().cuda_stream
    device = torch.device("cuda")
    table = groups(torch.device("cpu"), 256)
    recorded = {(r["kv_heads"], r["dim"], r["fmt"]): r for r in fixture["gqa_plane_records"]}

    def launch(dim, bits, rows, heads, source, target, write):
        rc = test(dim, bits, rows, heads, source.data_ptr(), target.data_ptr(), write, stream, None)
        assert rc == 0, (dim, bits, heads, write, rc)

    for case in fixture["gqa_plane_layouts"]:
        heads, dim, fmt = case["kv_heads"], case["dim"], case["fmt"]
        bits = int(fmt[1:])
        row_bytes = case["record_bytes"]
        params = (C.c_uint64 * 7)()
        assert test(dim, bits, 0, heads, None, None, 0, None, params) == 0
        assert list(params) == [
            case["head_payload_bytes"], case["groups_per_head"], case["zp_bytes_per_head"],
            case["scales"][0], case["zps"][0], case["unaligned_bytes"], row_bytes
        ], (heads, dim, fmt, list(params))

        # The exact source groups used by the repository fixture. For the
        # other fixture layouts, exercise the same repository input generator.
        count = 2 * heads * dim // 64
        first = gen.SMALL_SET_FIRST_GROUP if dim == 64 else 0
        x = table[first:first+count].reshape(2, heads, dim).contiguous()
        lay = kvq.gqa_record_layout(heads, dim, 0, fmt)
        want = kvq.pack_gqa_record_torch(x, None, lay)
        decoded, _ = kvq.unpack_gqa_record_torch(want, lay)
        entry = recorded.get((heads, dim, fmt))
        if entry is not None:
            assert gen.hexbytes(want) == entry["records"], (heads, dim, fmt, "fixture writer oracle")
            assert gen.digest(decoded) == entry["values_sha256"], (heads, dim, fmt, "fixture reader oracle")

        packed = torch.empty((2, row_bytes), dtype=torch.uint8, device=device)
        result = torch.empty(x.shape, dtype=torch.bfloat16, device=device)
        x_dev = x.to(device)
        want_dev = want.to(device)
        launch(dim, bits, 2, heads, x_dev, packed, 1)
        launch(dim, bits, 2, heads, want_dev, result, 0)
        torch.cuda.synchronize()
        assert torch.equal(packed.cpu(), want), (heads, dim, fmt, "native writer bytes")
        assert torch.equal(result.cpu().view(torch.int16), decoded.view(torch.int16)), (
            heads, dim, fmt, "native reader BF16 bits")
        launch(dim, bits, 2, heads, packed, result, 0)
        torch.cuda.synchronize()
        assert torch.equal(result.cpu().view(torch.int16), decoded.view(torch.int16)), (
            heads, dim, fmt, "native roundtrip")
        print(f"PASS H{heads} D{dim} {fmt}: layout, writer bytes, reader BF16, roundtrip")

    print(f"{len(fixture['gqa_plane_layouts'])} native layouts; {len(recorded)} frozen fixture record sets passed")


if __name__ == "__main__":
    main()
