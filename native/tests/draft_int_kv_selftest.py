"""Focused native K1 integer GQA drafter-plane selftest.

Compile the companion test-only library inside the matching CUDA dev image:
  nvcc -std=c++17 -O3 -arch=sm_120 -shared -Xcompiler=-fPIC \
      native/tests/draft_int_kv_selftest.cu -o /path/to/libdraft_int_kv_test.so
On CPU, run this script with LIBRARY --host-only to check the compiled unpacker.
Then, under a GPU lease:
  python native/tests/draft_int_kv_selftest.py LIBRARY --b12x-root FROZEN_K1_TREE

Use sm_121 for an ARM64 Spark build. The K1 tree is the exact fixture commit,
not the current shipping submodule. Add --serving-library LIBCUTEAFD to gate the
production block and recurrent i8 writers plus paged and ring attention.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
import mmap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def check_serving(path, kvq, groups):
    import torch

    lib = C.CDLL(str(path.resolve()))
    ptr, integer, real = C.c_void_p, C.c_int32, C.c_float
    def symbol(name, signature):
        fn = getattr(lib, "cuteafd_block_dspark_" + name)
        fn.argtypes, fn.restype = signature, integer
        return fn

    rope = {fmt: symbol("qk_rope" + fmt, [ptr] * 9 + [integer] * 4 + [real] * 3 + [ptr])
            for fmt in ("", "_i8")}
    pack = {dtype: symbol("kv_pack_i8" + suffix, [ptr] * 5 + [integer] * 3 + [ptr])
            for dtype, suffix in ((torch.int32, ""), (torch.int64, "_i64"))}
    attend = {(fmt, paged): symbol("attention" + ("_paged" if paged else "") + fmt,
                                   [ptr] * (10 + paged) + [integer] * (9 + paged) + [real, ptr])
              for fmt in ("", "_i8") for paged in (False, True)}
    workspace = symbol("attention_workspace", [integer] * 6)
    workspace.restype = C.c_uint64
    stream = torch.cuda.current_stream().cuda_stream
    heads = kv_heads = 2
    block, capacity = 4, 1088
    width = capacity // 64

    # K1's generated finite asymmetric ranges include codes AND zero points above 127.
    source = groups[11:].flatten()
    def inputs(*shape):
        import math
        count = math.prod(shape)
        return source.repeat((count + source.numel() - 1) // source.numel())[:count].reshape(shape)

    for dim in (64, 128):
        layout = kvq.gqa_record_layout(kv_heads, dim, 0, "i8")
        def encode(x):
            return kvq.pack_gqa_record_torch(x.cpu(), None, layout)

        slots = torch.tensor([2, -1, 0, 3], dtype=torch.int32, device="cuda")
        rows = slots.numel()
        k_input = inputs(rows, kv_heads, dim)
        v_input = k_input.flip([0]).contiguous()
        kg, vg = k_input.cuda(), v_input.cuda()
        expected = (encode(k_input), encode(v_input))
        codes = expected[0][:, :layout.k_payload_bytes]
        zps = expected[0][:, layout.k_zps_offset:layout.k_zps_offset + layout.k_zps_bytes]
        assert codes.max() > 127 and zps.max() > 127
        def planes():
            k = torch.full((rows, layout.record_bytes), 0xA5, dtype=torch.uint8, device="cuda")
            return k, torch.full_like(k, 0xA5)
        for dtype, fn in pack.items():
            dest = slots.to(dtype)
            ck, cv = planes()
            assert fn(kg.data_ptr(), vg.data_ptr(), dest.data_ptr(), ck.data_ptr(), cv.data_ptr(),
                      rows, kv_heads, dim, stream) == 0
            for got, want in zip((ck.cpu(), cv.cpu()), expected):
                for row, slot in enumerate(slots.tolist()):
                    if slot >= 0:
                        assert torch.equal(got[slot], want[row]), (dim, dtype, slot)
                assert torch.all(got[1] == 0xA5)

        qkv = inputs(rows, heads + 2 * kv_heads, dim).cuda()
        norm = inputs(dim).cuda()
        positions = torch.tensor([0, 64, 8191, 8192], device="cuda", dtype=torch.int64)
        inv = 10000.0 ** (-2 * torch.arange(dim // 2, device="cuda", dtype=torch.float32) / dim)
        args = [qkv.data_ptr(), norm.data_ptr(), norm.data_ptr(), positions.data_ptr(), slots.data_ptr(),
                inv.data_ptr() if dim == 128 else None]
        k, v = torch.empty_like(kg), torch.empty_like(vg)
        q = torch.empty_like(kg)
        cq = torch.empty_like(q)
        ck, cv = planes()
        for fmt, tensors in (("", (q, k, v)), ("_i8", (cq, ck, cv))):
            assert rope[fmt](*args, *[x.data_ptr() for x in tensors], rows, heads, kv_heads,
                             dim, 10000., 1., 1e-6, stream) == 0
        assert torch.equal(q, cq)
        for got, bf16 in ((ck, k), (cv, v)):
            for slot in (0, 2, 3):
                assert torch.equal(got[slot:slot + 1].cpu(), encode(bf16[slot:slot + 1]))
            assert torch.all(got[1] == 0xA5)

        lengths = torch.tensor([64, 1025], device="cuda", dtype=torch.int32)
        slots = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
        # Reverse all physical page numbers to catch table-index vs physical-row confusion.
        page_ids = torch.arange(2 * width - 1, -1, -1, device="cuda", dtype=torch.int32)
        tables = page_ids.reshape(2, width)[slots.long()].contiguous()
        records = []
        for x in (inputs(2 * capacity, kv_heads, dim), inputs(2 * capacity, kv_heads, dim).flip([0])):
            packed = encode(x.contiguous())
            decoded, _ = kvq.unpack_gqa_record_torch(packed, layout)
            packed = packed.cuda()
            physical = packed.reshape(2 * width, 64, -1)[page_ids.long()].contiguous()
            records.append((decoded.cuda(), packed, physical))
        query = inputs(2, block, heads, dim).cuda()
        key = inputs(2, block, kv_heads, dim).cuda()
        value = key.flip([1]).contiguous()
        size = workspace(2, heads, kv_heads, block, 1025 + block, dim)
        assert size > 0
        scratch = torch.full((size + 256,), 0xA5, device="cuda", dtype=torch.uint8)

        def run(begin, end, fmt, paged):
            subset = slice(begin, end)
            out = torch.empty_like(query[subset])
            idx = 2 if paged else int(fmt == "_i8")
            pointers = [x[subset].data_ptr() for x in (query, key, value)]
            pointers += [record[idx].data_ptr() for record in records]
            pointers += [x[subset].data_ptr() for x in (slots, lengths, lengths)]
            if paged:
                pointers.append(tables[subset].data_ptr())
            limit = int(lengths[subset].max()) + block
            geometry = [end - begin, block, heads, kv_heads, capacity, limit, 0, 1, dim]
            if paged:
                geometry.append(width)
            assert attend[fmt, paged](*pointers, out.data_ptr(), scratch.data_ptr(), *geometry,
                                      dim ** -0.5, stream) == 0
            return out

        # BF16 reference serves each K1-decoded request at its own scalar/WMMA threshold.
        baseline = torch.cat([run(i, i + 1, "", False) for i in (0, 1)])
        for paged in (False, True):
            assert torch.equal(run(0, 2, "_i8", paged), baseline), (dim, paged, "mixed length")
            assert torch.equal(run(0, 1, "_i8", paged), baseline[:1]), (dim, paged, "short singleton")
            assert torch.equal(run(1, 2, "_i8", paged), baseline[1:]), (dim, paged, "long singleton")
        assert torch.all(scratch[size:] == 0xA5)
        print(f"PASS production i8 D{dim}: fused rotary, signed 32/64-bit slots, paged/ring mixed-length attention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--b12x-root", type=Path)
    parser.add_argument("--serving-library", type=Path)
    parser.add_argument("--host-only", action="store_true",
                        help="Check compiled i8 decode on CPU against the frozen record digests")
    args = parser.parse_args()
    fixture = json.loads((ROOT / "scripts/fixtures/kv-int-records.json").read_text())
    lib = C.CDLL(str(args.library.resolve()))
    if args.host_only:
        unpack = lib.draft_i8_unpack_host
        unpack.argtypes = [C.c_int, C.c_uint64, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
        unpack.restype = C.c_int
        for entry in fixture["gqa_plane_records"]:
            dim, heads, rows = entry["dim"], entry["kv_heads"], entry["tokens"]
            if entry["fmt"] != "i8" or dim not in (64, 128):
                continue
            packed = bytes.fromhex(entry["records"])
            row_bytes = len(packed) // rows
            first_row = (1 << 32) // row_bytes + 1
            offset = first_row * row_bytes
            # Only the frozen rows get physical backing. A truncated byte offset
            # reads an untouched zero-filled page and fails the BF16 digest.
            with mmap.mmap(-1, offset + len(packed), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as plane:
                plane[offset:] = packed
                base = C.addressof(C.c_char.from_buffer(plane))
                result = C.create_string_buffer(rows * heads * dim * 2)
                assert unpack(dim, first_row, rows, heads, base, result) == 0
                assert hashlib.sha256(result.raw).hexdigest() == entry["values_sha256"]
            print(f"PASS compiled i8 reader D{dim} H{heads} R{rows} byte offset {offset}: frozen BF16 digest")
        return
    if args.b12x_root is None:
        parser.error("--b12x-root is required for CUDA tests")
    import torch

    spec = importlib.util.spec_from_file_location(
        "kv_int_record_fixture", ROOT / "python/tools/kv_int_record_fixture.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    kvq, groups, test_path = gen.load(args.b12x_root)
    assert hashlib.sha256(Path(kvq.__file__).read_bytes()).hexdigest() == fixture["kv_int_quant_sha256"]
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == fixture["inputs_sha256"]
    assert kvq.KV_INT_LAYOUT_VERSION == fixture["layout_version"]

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

    if args.serving_library:
        check_serving(args.serving_library, kvq, table)

    print(f"{len(fixture['gqa_plane_layouts'])} native layouts; {len(recorded)} frozen fixture record sets passed")


if __name__ == "__main__":
    main()
