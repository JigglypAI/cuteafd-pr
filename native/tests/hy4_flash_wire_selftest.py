"""Compare the Hy4-Flash live wire decoder with exact decode on a generated FP8 K32 input."""
import argparse
import ctypes as ct
from pathlib import Path

import torch


def check(library: Path, wire_path: Path):
    lib = ct.CDLL(str(library.resolve()))
    ptr, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
    lib.cuteafd_set_expert_hidden.argtypes = [u32]
    lib.cuteafd_exl3_wire_initialize.argtypes = [ct.POINTER(ptr)]
    lib.cuteafd_exl3_wire_destroy.argtypes = [ptr]
    lib.cuteafd_exl3_wire_destroy.restype = None
    exact = lib.cuteafd_exl3_wire_decode
    live = lib.cuteafd_exl3_wire_decode_live
    exact.argtypes = [ptr, ptr, u64, ptr, u64, u32, ptr]
    live.argtypes = [ptr, ptr, u64, ptr, u64, u32, ptr, ptr]
    wire = torch.frombuffer(bytearray(wire_path.read_bytes()), dtype=torch.uint8).cuda()
    assert wire.numel() >= 80 * 1584
    stream = torch.cuda.current_stream()
    reference = torch.empty((80, 1536), dtype=torch.int16, device='cuda')
    output = torch.empty_like(reference)
    header = torch.empty(4, dtype=torch.int32, device='cuda')
    handle = ptr()
    assert lib.cuteafd_set_expert_hidden(1536) == 0
    assert lib.cuteafd_exl3_wire_initialize(ct.byref(handle)) == 0
    try:
        assert exact(handle, wire.data_ptr(), wire.nbytes, reference.data_ptr(), reference.nbytes,
                     80, stream.cuda_stream) == 0
        cases = 0
        for bucket in (2, 4, 8, 16, 32, 48, 64, 80):
            def launch(address):
                return live(handle, wire.data_ptr(), wire.nbytes, output.data_ptr(), output.nbytes,
                            bucket, address, stream.cuda_stream)

            for address in (0, header.data_ptr() + 4, (1 << 64) - 16,
                            wire.data_ptr(), wire.data_ptr() + bucket * 1584 - 16,
                            output.data_ptr(), output.data_ptr() + bucket * 3072 - 16):
                assert launch(address) == 1, (bucket, address)
            for raw in (-(1 << 31), -1, 0, 1, bucket - 1, bucket, bucket + 1, (1 << 31) - 1):
                header.copy_(torch.tensor([raw, bucket, 0, 0], dtype=torch.int32))
                output.fill_(0x7fc1)
                assert launch(header.data_ptr()) == 0
                rows = min(bucket, max(raw, 0))
                assert torch.equal(output[:rows], reference[:rows]), (bucket, raw)
                assert torch.all(output[rows:] == 0x7fc1), (bucket, raw)
                cases += 1
        print(f'Wire decode passed {cases} signed bounds and 56 invalid header checks')
    finally:
        stream.synchronize()
        lib.cuteafd_exl3_wire_destroy(handle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('wire', type=Path, help='80 or more FP8 K32 rows from the pinned expert input generator')
    args = parser.parse_args()
    check(args.library, args.wire)
