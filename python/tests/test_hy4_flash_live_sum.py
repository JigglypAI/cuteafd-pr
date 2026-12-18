"""CPU-only Hy4-Flash sum replay with pinned CuTe source and installed ABIs."""
import copy
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import FunctionType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = os.getenv('CUTEAFD_DEV_ARTIFACTS')


def manifest(tp, cap):
    path = Path(ARTIFACTS)/'exl3/exl3-hy4f-k45-mul1'/f'rtx-tp{tp}'/f'm{cap}'/'v41_exl3.json'
    return json.loads(path.read_bytes())


# Same host-only CUDA control surface as test_exl3_bridge_grid.
CUDA = r"""#pragma once
#include <cstdint>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaLibrary_t = void*;
enum {cudaSuccess, cudaErrorInvalidValue, cudaErrorMemoryAllocation, cudaErrorInvalidDevice};
enum cudaDeviceAttr {cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrMultiProcessorCount};
static int cudaGetDevice(int* out) { *out=0; return 0; }
static int cudaDeviceGetAttribute(int* out,cudaDeviceAttr attr,int) {
    *out=attr==cudaDevAttrComputeCapabilityMajor ? 12 : attr==cudaDevAttrComputeCapabilityMinor ? 0 : 170;
    return 0;
}
static int cudaLibraryUnload(void*) { return 0; }
"""


def observer(entry):
    label = entry['label']
    params = ', '.join(entry['parameters'])
    tensors = re.findall(r'(cuteafd_v41_exl3_(?:header)?core_Tensor_\w+_t) \*', params)
    typedefs = ''.join('typedef struct { void *data; } '+name+';\n' for name in tensors)
    return f"""#include "stub.h"
{typedefs}
struct cuteafd_{label}_Kernel_Module_t {{ void* module=nullptr; }};
static void _mlir_cuteafd_{label}_cuda_init(void**) {{}}
static void _mlir_cuteafd_{label}_cuda_load_to_device(void**) {{}}
static int32_t {entry['wrapper']}({params}) {{ return 0; }}
"""


class SumCPU:
    """Interpret the pinned SM120 legacy PDL branch, including its CTA guard.

    Each Python warp uses lane zero for the scalar map/weight reads. Its
    32 lanes of four FP32 values travel together in NumPy arrays. Schedule
    warp zero last to implement the barrier before its ordered reduction.
    """

    def __init__(self, source, options):
        import numpy as np
        from b12x._lib.live_rows import load_live_rows
        config = {k: v for k, v in options.items() if k != 'm'}
        self.op = source.W4A16TopKSumKernel(**config, sm120_pdl=True)
        lanes = np.arange(32)
        smem = {}
        arch = NS(thread_idx=lambda: (self.tid, 0, 0), block_idx=lambda: (self.unit, 0, 0),
                  shuffle_sync=lambda value, src: value, griddepcontrol_wait=lambda: None,
                  make_warp_uniform=lambda x: x, sync_threads=lambda: None,
                  shuffle_sync_bfly=lambda x, offset: x[lanes ^ offset])
        alloc = NS(allocate=lambda _: NS(words=NS(data_ptr=lambda: 0)))
        cute = NS(arch=arch, struct=lambda cls: cls, make_layout=lambda *a, **kw: None,
                  make_tensor=lambda ptr, layout: ptr)
        cutlass = NS(const_expr=bool, range_constexpr=range, Float32=np.float32,
                     utils=NS(SmemAllocator=lambda: alloc))

        def load(pair, *unused):
            data, base = pair
            assert 0 <= base and base + 128 <= data.size
            v = data[base:base + 128].astype(np.float32).reshape(32, 4).T
            assert np.isfinite(v).all(), 'read a masked expert'
            return (v[0], v[1]), (v[2], v[3])

        def store(pair, *values):
            data, base = pair
            for i, v in enumerate(values):
                data[base+i:base+128:4] = v

        env = dict(cute=cute, cutlass=cutlass, Int32=int, Int64=int, Uint32=int,
                   ld_global_u32_coherent=lambda addr: self.count,
                   create_l2_evict_first_policy=lambda: None, shared_ptr_to_u32=int,
                   st_shared_f32=smem.__setitem__, ld_shared_f32=smem.__getitem__,
                   st_shared_v4_f32=lambda i, *v: smem.__setitem__(i, v),
                   ld_shared_v4_f32=smem.__getitem__, st_global_v4_f32=store,
                   get_ptr_as_int64=lambda a, b: (a, b), f16x2_to_f32x2=lambda x: x,
                   ld_global_nc_v2_u32=load, _ld_global_nc_v2_u32_evict_first=load,
                   _lane_bit_sign_f32=lambda _, bit: np.where(lanes & bit, -1, 1).astype(np.float32),
                   _had_bfly_quad_fma=lambda *a: tuple(a[i]*a[8]+a[i+4] for i in range(4)))

        def interpret(fn):
            orig = inspect.unwrap(fn)
            return FunctionType(orig.__code__, env, orig.__name__, orig.__defaults__)

        env['load_live_rows'] = interpret(load_live_rows)
        cls = type(self.op)
        for name in ('_run_sm120_pdl_legacy', '_had128_quad', '_had128_quad_branchless'):
            setattr(self.op, name, interpret(getattr(cls, name)).__get__(self.op))
        body = interpret(cls.kernel)

        def dispatch(*args):
            def launch(grid, block, use_pdl, stream):
                assert grid == (12*self.cap, 1, 1) and use_pdl
                assert block == [32*self.op.pdl_route_stride, 1, 1]
                for self.unit in range(grid[0]):
                    smem.clear()
                    for warp in reversed(range(self.op.pdl_route_stride)):
                        self.tid = warp*32
                        body(self.op, *args)
            return NS(launch=launch)

        self.op.kernel = dispatch
        self.invoke = interpret(cls.__call__)

    def run(self, inputs, cap, header=None):
        import numpy as np
        self.cap = cap
        self.count = None if header is None else header[0]
        fc2, weights, ids, mapping, scales = inputs
        # Expose only active input rows. Masking a store after reading a
        # padded row would otherwise produce an apparently correct output.
        if header is not None:
            bound = min(cap, max(0, self.count))
            fc2 = fc2[:bound*16*1536]
            weights = weights[:bound*16]
            ids = ids[:bound*16]
        output = np.full(cap * 1536, 0x7fc0abcd, dtype=np.uint32).view(np.float32)

        class Flat:
            def __init__(self, data):
                self.data = data

            def __getitem__(self, i):
                assert 0 <= i < self.data.size
                value = self.data[i]
                assert np.isfinite(value)
                return NS(to=lambda dtype: dtype(value))

        live = None if header is None else NS(toint=lambda: 16)
        self.invoke(self.op, fc2, output, Flat(weights), Flat(ids), Flat(mapping), scales,
                    1024, 512, cap, object(), live)
        return output.reshape(cap, 1536)


def inputs_from_pin(cap, route=None):
    """Use test_sm120_k4_decode's direct top-k sum generator on CPU."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(716980)
    fc2 = (torch.randn((cap, 16, 1536), generator=g)*0.25).half()
    weights = torch.softmax(torch.randn((cap, 16), generator=g), dim=-1)
    ids = torch.stack([torch.randperm(512, generator=g)[:16] for _ in range(cap)]).int()
    mag = 0.75 + 0.5*torch.rand((1024, 1536), generator=g)
    sign = torch.where(torch.rand(mag.shape, generator=g) < 0.5, -1.0, 1.0)
    scales = (mag*sign).half()
    mapping = torch.arange(512, dtype=torch.int32)
    # Invalid raw and mapped IDs must skip both the weight and FC2 loads.
    # Keep a valid second-tier route and one entirely masked token.
    ids[:, :5] = torch.tensor([-1, 512, 0, 1, 2])
    mapping[:3] = torch.tensor([-1, 1024, 1023])
    ids[1] = -1
    if route is not None:
        ids, mapping = route
    mapped = mapping[ids.clamp(0, 511)]
    invalid = (ids < 0) | (ids >= 512) | (mapped < 0) | (mapped >= 1024)
    fc2[invalid] = float('nan')
    weights[invalid] = float('nan')
    return tuple(t.numpy().reshape(-1) for t in (fc2, weights, ids, mapping, scales))


@unittest.skipUnless(ARTIFACTS, 'requires pinned CPU dev container and installed manifests')
class LiveSumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT/'python/tools/aot'))
        import export_b12x_exl3_aot as tool
        import torch
        from b12x.moe._shared.kernels.w4a16 import kernel
        cls.tool = tool
        cls.kernel = kernel
        if torch.cuda.is_initialized():
            raise RuntimeError('expected CPU-only interpreter')

    def test_interpreted_sum(self):
        import numpy as np
        import torch
        for cap in (16, 80, 128):
            inputs = inputs_from_pin(cap)
            options = self.tool._hy4_flash_sum_options(cap)
            live = SumCPU(self.kernel, options)
            exact = SumCPU(self.kernel, dict(options, live_rows=False))
            reference = exact.run(inputs, cap)
            self.assertTrue(np.isfinite(reference).all())
            self.assertTrue((reference[1] == 0).all())
            self.assertTrue((reference[0] != 0).any())
            cases = [[raw, cap, 0, max(0, raw-64)] for raw in range(-1, cap+2)]
            for words in cases:
                rows = min(cap, max(0, words[0]))
                result = live.run(inputs, cap, words)
                np.testing.assert_array_equal(result[:rows].view(np.int32), reference[:rows].view(np.int32))
                self.assertTrue((result[rows:].view(np.uint32) == 0x7fc0abcd).all())
            print(f'm{cap} verified {len(cases)} count bounds with masked lanes')
        self.assertFalse(torch.cuda.is_initialized())

    def test_optional_link(self):
        # Exercise the actual package worker through the linker boundary.
        # No object or cubin is created in this CPU test.
        import package_exl3_aot as package
        args = NS(cxx='c++', cuda_include='include', cuda_libdir='lib',
                  cuda_driver='cuda', runtime=Path('runtime/lib.so'), bits=[4, 5])
        meta = manifest(2, 80)
        with patch.object(self.tool, 'export', return_value=meta), \
                patch.object(package, 'verify_object_target') as verify, \
                patch.object(package.subprocess, 'run') as run:
            for requested in (False, True):
                if requested:
                    meta['header_sum'] = dict(label='v41_exl3_headersum')
                run.reset_mock()
                verify.reset_mock()
                package._compile_exl3_variant(args, (12, 0), Path('raw'), 768, 512,
                                             80, 16, 'fp32', 'packed', dict(live_sum=requested))
                obj = Path('raw/v41_exl3_headersum.o')
                self.assertEqual(str(obj) in run.call_args_list[0].args[0], requested)
                self.assertEqual(any(call.args[0] == obj for call in verify.call_args_list), requested)

    def test_bridge(self):
        signature = list(inspect.signature(self.kernel.W4A16TopKSumKernel.__call__).parameters)[1:]
        self.assertEqual(signature[-2:], ['stream', 'live_rows_ptr'])
        for tp in (1, 2):
            for cap in (16, 80, 128):
                meta = manifest(tp, cap)
                self.assertEqual(meta['sparkinfer_revision'], self.tool._pinned_sparkinfer.REVISION)
                exact = meta['objects'][1]
                names = [re.search(r'\w+$', arg)[0] for arg in exact['parameters'][1:]]
                self.assertEqual(names, signature[:-1])
                twin = dict(label='v41_exl3_headersum', wrapper='cute_dsl_cuteafd_v41_exl3_headersum_wrapper',
                            parameters=[exact['parameters'][0].replace('_sum_', '_headersum_'),
                                        *exact['parameters'][1:], 'void *'+signature[-1]])
                for paired in (False, True):
                    entries = list(meta['objects'])
                    if paired:
                        entries.append(twin)
                        meta['header_sum'] = twin
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp)
                        (root/'stub.h').write_text(CUDA)
                        for entry in entries:
                            (root/(entry['label']+'.h')).write_text(observer(entry))
                        self.tool.write_bridge(root, meta)
                        subprocess.run(['c++', '-shared', '-fPIC', '-std=c++17',
                                        str(root/'v41_exl3_bridge.cc'), '-o',
                                        str(root/f'tp{tp}-m{cap}-{int(paired)}.so')], check=True)
                for change in [dict(compute=[12, 1]), dict(top_k=8), dict(hidden=3072),
                               dict(capacity=1), dict(output_dtype='bf16'), dict(codebook='fitq'),
                               dict(direct=True), dict(fc2_dtype='bf16'), dict(activations='a8')]:
                    with self.assertRaises(ValueError):
                        self.tool.write_bridge(Path('/unused'), {**meta, **change})
                bad = copy.deepcopy(meta)
                params = bad['header_sum']['parameters']
                params[-1], params[-2] = params[-2], params[-1]
                with self.assertRaisesRegex(ValueError, 'ABI'):
                    self.tool.write_bridge(Path('/unused'), bad)


if __name__ == '__main__':
    unittest.main()
