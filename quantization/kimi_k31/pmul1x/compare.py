"""Interleave native K2 arms on identical real inputs, including both rotations.

An --arm takes NAME LIBRARY SYMBOL FIXTURE. All split/MMA ABI symbols take
pointers x, codes, su, sv, scratch, y, scratch_floats, rows, k, n, stream.
Each fixture supplies its own decoded oracle weight and expected FP32 output.
"""
import argparse
import ctypes
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch


def cuda(t):
    return torch.from_numpy(t).contiguous().cuda()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Arm:
    def __init__(self, spec, x):
        self.name, library, symbol, fixture = spec
        self.fn = getattr(ctypes.CDLL(str(Path(library).resolve())), symbol)
        self.fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        with np.load(fixture, allow_pickle=False) as f:
            if not torch.equal(cuda(f["x"]), x):
                raise ValueError(f"{self.name}: input rows differ across arms")
            self.raw, self.su, self.sv = [cuda(f[key]) for key in ("raw", "su", "sv")]
            self.expected = cuda(f["expected"])
            ident = json.loads(str(f["identity"]))
            if ident["raw_sha256"] != hashlib.sha256(f["raw"].tobytes()).hexdigest():
                raise ValueError("wrong input payload digest")
        self.k, self.n = self.su.numel(), self.sv.numel()
        if (self.k % 128 or self.n % 128 or self.raw.dtype != torch.uint8 or
                self.k != x.shape[1] or self.expected.shape != (len(x), self.n) or
                self.raw.numel() != self.k * self.n // 4 or x.dtype != torch.float32 or
                any(t.dtype != torch.float32 for t in (self.su, self.sv, self.expected))):
            raise ValueError("incompatible projection fixture")
        self.y = torch.empty_like(self.expected)
        self.scratch = torch.empty(len(x) * (self.k // 128) * self.n, device=x.device)
        self.ptrs = [t.data_ptr() for t in (x, self.raw, self.su, self.sv, self.scratch, self.y)]
        self.prefix = None
        print(json.dumps(dict(arm=self.name, symbol=symbol, library_sha256=sha(library),
                              fixture_sha256=sha(fixture), codebook=ident.get("codebook"))), flush=True)

    def launch(self, rows):
        status = self.fn(*self.ptrs, self.scratch.numel(), rows, self.k, self.n, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"{self.name} CUDA error {status}")

    def capture(self, rows, repeat):
        self.launch(rows)
        ref, actual = self.expected[:rows], self.y[:rows]
        rel = ((actual - ref).norm() / ref.norm()).item()
        if not np.isfinite(rel) or rel > 2e-5:
            raise ValueError(f"{self.name} oracle error {rel}")
        if self.prefix is not None and not torch.equal(actual[:len(self.prefix)].view(torch.int32), self.prefix):
            raise ValueError(f"{self.name}: row counts change projection bits")
        self.prefix = actual.clone().view(torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeat):
                self.launch(rows)
        actual.fill_(float("nan"))
        graph.replay()
        if not torch.equal(actual.view(torch.int32), self.prefix):
            raise RuntimeError(f"{self.name}: graph replay or row consistency failed")
        return graph, rel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", nargs=4, action="append", required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 8, 33])
    p.add_argument("--repeat", type=int, default=100)
    args = p.parse_args()
    with np.load(args.arm[0][-1], allow_pickle=False) as f:
        x = cuda(f["x"])
    if sorted(set(args.rows)) != args.rows or not 0 < args.rows[0] <= args.rows[-1] <= len(x) or args.repeat <= 0:
        p.error("need increasing positive row counts covered by the fixture and a positive repeat count")
    arms = [Arm(s, x) for s in args.arm]
    if len({a.name for a in arms}) != len(arms) or len({a.n for a in arms}) != 1:
        p.error("need distinct arm names and matching output dimensions")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), load=os.getloadavg(), torch=torch.__version__)))
    for rows in args.rows:
        captured = {a.name: a.capture(rows, args.repeat) for a in arms}
        times = {a.name: [] for a in arms}
        measurements = []
        for order in (arms, arms[::-1], arms):
            for arm in order:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                wall_start = time.monotonic_ns()
                start.record()
                captured[arm.name][0].replay()
                stop.record()
                stop.synchronize()
                duration = 1000 * start.elapsed_time(stop) / args.repeat
                measurements.append((arm.name, wall_start, round(duration, 4)))
                times[arm.name].append(duration)
        reference = arms[0].name
        paired = {n: statistics.median(v / w for v, w in zip(values, times[reference])) for n, values in times.items()}
        print(json.dumps(dict(rows=rows, median_us={n: statistics.median(v) for n, v in times.items()},
                              paired_ratio_vs_first=paired, relative_l2={n: r for n, (_, r) in captured.items()},
                              arm_start_ns_us=measurements)), flush=True)


if __name__ == "__main__":
    main()
