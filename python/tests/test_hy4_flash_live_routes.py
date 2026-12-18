"""Exercise the pinned W4A16 route programs without exporting or loading CUDA code."""
import importlib.util
import json
import os
import subprocess
import tempfile
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.getenv('TRITON_INTERPRET') == '1', 'run alone with the CPU Triton interpreter')
class FlashRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('routes', ROOT/'python/tools/aot/export_b12x_exl3_routes_aot.py')
        cls.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tool)
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError('route replay requires a CPU process')

    def test_host_launch_abi(self):
        """Compile only the driver call site and assert the actual argument order."""
        from b12x.moe._shared.kernels.w4a16 import route_pack as rp
        twins = self.tool._hy4_flash_live_stages((12, 0), 80, 512, 16, 8)
        n, packed, blocks = rp.route_pack_capacity(80*16, 8, 512, topk=16)
        plan = rp.W4A16RoutePackLaunches(n, 8, 512, packed, blocks, True, twins)
        slots = dict(enumerate([80*16, 512, packed, blocks, 1, 513, 512]))
        exact, live = [], []
        for name, indices, scalar, grid in self.tool._stages(plan):
            obj = dict(stage=name, pointer_slots=indices, live_numel=scalar, grid_x=grid,
                       threads=twins[name][1]['num_warps']*32, shared_bytes=0)
            exact.append(obj)
            live.append(dict(obj, stage=name+'_live', live_rows=True, live_numel=False))
        generate = lambda objects: '\n'.join(self.tool._launch_source(80, 16, 512, slots, True, exact, objects))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            generate(live[:1])
        self.assertNotIn('header', generate([]))
        driver = r"""
#include <cstdint>
#include <cassert>
using CUcontext = int;
using CUresult = int;
using CUdeviceptr = uintptr_t;
using CUstream = void*;
enum { CUDA_SUCCESS, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_INVALID_CONTEXT };
struct Context { CUcontext owner = 1; int functions[4] = {0,1,2,3}; };
static int cuCtxGetCurrent(CUcontext* ctx) { *ctx=1; return 0; }
static unsigned calls = 0;
alignas(16) static uint32_t header[4];
alignas(16) static uint32_t buffers[7][8192];
static int cuLaunchKernel(int fn, unsigned grid, int, int, int threads, int, int, int,
                          CUstream, void** args, void*) {
    assert(fn == calls++);
    const int sort = fn % 2;
    assert(grid == (sort ? 3 : 1) && threads == (sort ? 128 : 256));
    int i=0;
    for (; i<(sort ? 4 : 7); ++i) {
        const int index = sort && i == 3 ? 5 : i;
        assert(*static_cast<uintptr_t*>(args[i]) == uintptr_t(buffers[index]));
    }
    if (fn >= 2) assert(*static_cast<const uint32_t**>(args[i++]) == header);
    assert(*static_cast<int32_t*>(args[i++]) == (fn >= 2 ? 37 : 37*16));
    assert(*static_cast<uintptr_t*>(args[i++]) == 0);
    assert(*static_cast<uintptr_t*>(args[i]) == 0);
    return 0;
}
"""
        main = r"""
int main() {
    Context ctx;
    void* p[7]; uint64_t bytes[7];
    for (int i=0; i<7; ++i) { p[i]=buffers[i]; bytes[i]=sizeof(buffers[i]); }
    bytes[0]=37*16*4;
    auto launch_live = [&](const uint32_t* h, int rows=37) {
        return cuteafd_exl3_routes_launch_header_cap(&ctx,p,bytes,rows,h,nullptr);
    };
    assert(cuteafd_exl3_routes_launch(&ctx,p,bytes,37,nullptr)==0);
    assert(launch_live(header)==0);
    assert(launch_live(nullptr)==1 && launch_live(header+1)==1);
    for (auto& buffer: buffers) assert(launch_live(buffer)==1);
    assert(launch_live(header,0)==1 && launch_live(header,81)==1);
    bytes[0]--;
    assert(launch_live(header)==1);
    assert(calls==4);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'host'
            subprocess.run(['c++','-x','c++','-std=c++17','-o',str(exe),'-'],
                           input=driver+generate(live)+main, text=True, check=True)
            subprocess.run([exe], check=True)

    def test_unsupported_shapes(self):
        for args in [((12, 1), 80, 512, 16, 8), ((12, 0), 80, 512, 8, 8),
                     ((12, 0), 80, 384, 16, 8), ((12, 0), 80, 512, 16, 16),
                     ((12, 0), 1, 512, 16, 8), ((12, 0), 256, 512, 16, 8)]:
            with self.assertRaisesRegex(ValueError, 'Hy4-Flash'):
                self.tool._hy4_flash_live_stages(*args)

    @unittest.skipUnless(os.getenv('CUTEAFD_DEV_ARTIFACTS'), 'requires installed EXL3 manifests')
    def test_installed_decode(self):
        import torch
        from b12x.moe._shared.kernels.w4a16 import route_pack as rp
        package = Path(os.environ['CUTEAFD_DEV_ARTIFACTS'])/'exl3/exl3-hy4f-k45-mul1'
        names = ['packed_route_indices', 'block_expert_ids', 'packed_route_count', 'expert_offsets', 'expert_counts']
        exact = {'small_prefix': rp._pack_topk_routes_small_prefix_kernel,
                 'sort': rp._pack_topk_routes_sort_kernel}
        for tp in (1, 2):
            for cap in (16, 80, 128):
                meta = json.loads((package/f'rtx-tp{tp}'/f'm{cap}/v41_exl3.json').read_bytes())
                self.assertEqual(meta['sparkinfer_revision'], self.tool._pinned_sparkinfer.REVISION)
                self.assertEqual((meta['intermediate'], meta['capacity'], meta['decode_capacity']), (1536//tp, cap, True))
                self.assertFalse(meta['direct'])
                k, experts = meta['top_k'], meta['experts']
                stages = self.tool._hy4_flash_live_stages(tuple(meta['compute']), cap, experts, k, meta.get('route_block', 8))
                sizes = [meta['buffers'][name]['bytes']//4 for name in names]
                prefix = stages['small_prefix'][1]
                self.assertEqual(sizes, [prefix['MAX_PACKED_ROUTES'], prefix['MAX_ROUTE_BLOCKS'], 1, experts+1, experts])
                # Use the pinned test_w4a16_route_pack input generator. References
                # are always the exact pinned kernels on the same compressed map.
                gen = torch.Generator().manual_seed(20260514 + cap + k + 8)
                ids = torch.randint(0, experts, (cap, k), dtype=torch.int32, generator=gen)
                mapping = torch.randperm(experts, dtype=torch.int32, generator=gen)
                ids[0, :2] = torch.tensor([-1, experts])
                mapping[ids[0, 2]] = -1

                def run(header, rows):
                    buffers = [ids, mapping, *(torch.empty(n, dtype=torch.int32) for n in sizes)]
                    for name, (kernel, kwargs) in stages.items():
                        options = kwargs.copy()
                        grid = options.pop('grid')
                        if name == 'sort':
                            grid = (max(1, (rows*k + 255)//256), 1, 1)
                        operands = buffers if name == 'small_prefix' else [buffers[i] for i in (0, 1, 2, 5)]
                        if header is None:
                            options.pop('TOP_K')
                            exact[name][grid](*operands, rows*k, **options)
                        else:
                            kernel[grid](*operands, header, rows, **options)
                    return buffers[2:]

                for raw in range(-1, cap+2):
                    rows = min(cap, max(0, raw))
                    expected = run(None, rows)
                    header = torch.tensor([raw, cap, 0, 0], dtype=torch.int32)
                    actual = run(header, cap)
                    for name, left, right in zip(names, expected, actual, strict=True):
                        self.assertTrue(torch.equal(left, right), (tp, cap, raw, name))
                print(f'TP{tp} m{cap} exact and header-bounded routes agree')
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
