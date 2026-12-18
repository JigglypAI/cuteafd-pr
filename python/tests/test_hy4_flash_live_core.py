"""Exercise the pinned Hy4-Flash K4 selector and row guards without GPU compilation."""
import ast
import copy
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import FunctionType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_hy4_flash_live_sum import ROOT, ARTIFACTS, CUDA, manifest, observer



def options(meta, torch):
    return dict(size_m=meta['capacity'], hidden_size=meta['hidden'], intermediate_size=meta['intermediate'],
                tier0_num_experts=512, tier1_num_experts=512, top_k=16, route_num_experts=512,
                max_m_blocks=meta['route_blocks'], sms=188, workspace_sms=188, max_shared_mem=101376,
                force_tile_config=tuple(meta['tile']), tier0_bits=4, tier1_bits=5, trellis_codebook='mul1',
                swiglu_limit=meta['swiglu_limit'], moe_block_size=8, rotation_input_dtype='bf16',
                full_rotation_output_dtype='fp32', route_ids_dtype=torch.int32,
                direct_topk_routes=False, force_blocks_per_sm=meta['blocks_per_sm'])


def select(tool, tp):
    """Pin test_sm120_k4_decode_cpu's compile boundary, retaining the real selector."""
    import torch
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
    with patch.multiple(mt, _CACHE={}, current_cuda_stream=lambda: 0,
                        _trellis256_execution_lut=lambda *a: None,
                        compile_w4a16_topk_sum=lambda **kw: NS(**kw),
                        b12x_compile=lambda kernel, *a, **kw: kernel), \
            patch.multiple(torch.cuda, is_available=lambda: True, current_device=lambda: 0,
                           get_device_capability=lambda *a: (12, 0),
                           get_device_properties=lambda _: NS(multi_processor_count=188,
                                                             shared_memory_per_block_optin=101376)):
        for cap in (1, 16, 128, 80):
            meta = manifest(tp, cap)
            kw = options(meta, torch)
            exact = mt.compile_mixed_trellis(**kw)
            if cap != 80:
                with unittest.TestCase().assertRaisesRegex(ValueError, 'canonical'):
                    tool._hy4_flash_header_core(exact, kw)
                if cap == 128:
                    with unittest.TestCase().assertRaisesRegex(ValueError, 'not supported'):
                        mt.compile_mixed_trellis(**kw, live_rows=True)
                continue
            twin = tool._hy4_flash_header_core(exact, kw)
            assert type(twin.compiled).__name__ == 'W4A16MixedTrellisSM120K4Decode'
            assert twin.shared_memory_bytes == meta['shared_memory_bytes']
            assert twin.compiled.pack_two_blocks_per_word
            assert not exact.compiled.live_rows and twin.compiled.live_rows
            return exact.compiled, twin.compiled


class CoreWork:
    """Execute the pinned host dispatch and scheduler through work assignment.

    No CuTe GPU compiler runs. Slice the pinned body's control statements
    before CUDA shared-memory and atomic operations and vectorize the three
    lane predicates across the actual packed route blocks.
    """

    def __init__(self, op):
        from b12x._lib.live_rows import load_live_rows
        from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4 import _WS_HEADER
        self.op = copy.copy(op)
        cls = type(op)
        self.env = dict(Int32=int, Int64=int, _WS_HEADER=_WS_HEADER,
                        cutlass=NS(Int64=int, const_expr=bool),
                        cute=NS(make_tensor=lambda p, layout: p, make_layout=lambda *a, **k: None,
                                arch=NS(make_warp_uniform=lambda n: n)),
                        ld_global_u32_coherent=lambda _: self.raw)

        def cpu(f):
            src = inspect.unwrap(f)
            return FunctionType(src.__code__, self.env, src.__name__, src.__defaults__)

        self.invoke = cpu(cls.__call__)
        self.env['load_live_rows'] = cpu(load_live_rows)
        name = 'persistent_decode_kernel' + ('_live' if op.live_rows else '')
        wrapper = cpu(getattr(cls, name))

        def dispatch(*args):
            def launch(**config):
                assert config['grid'][0] == self.sms*op.persistent_ctas_per_sm
                wrapper(self.op, *args)
            return NS(launch=launch)

        setattr(self.op, name, dispatch)
        self.body = inspect.signature(cls._persistent_decode_body)
        self.op._persistent_decode_body = self.schedule
        src = textwrap.dedent(inspect.getsource(cls._persistent_decode_body))
        statements = ast.parse(src).body[0].body

        def start(key):
            return next(i for i, stmt in enumerate(statements)
                        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == key)

        work = next(stmt for stmt in statements if isinstance(stmt, ast.If)
                    and ast.unparse(stmt.test) == 'actual_blocks > Int32(0)')
        end = next(i for i, stmt in enumerate(work.body) if isinstance(stmt, ast.If)
                   and ast.unparse(stmt.test) == 'cta < active_ctas')
        controls = statements[start('eff_m'):start('ws_base')]
        controls.append(statements[start('active_ctas')])
        guards = [node for node in ast.walk(work) if isinstance(node, ast.Assign)
                  and ast.unparse(node.targets[0]) == 'is_valid']
        assert len(guards) == 3 and len({ast.dump(node.value) for node in guards}) == 1
        predicate = guards[0].value.func.value
        assert isinstance(predicate.op, ast.And)
        self.tests = [compile(ast.Expression(term), '<pinned lane>', 'eval') for term in predicate.values]
        work.body = work.body[:end]
        self.scheduler = compile(ast.Module(body=[*controls, work], type_ignores=[]), '<pinned scheduler>', 'exec')

    def schedule(self, *args):
        import torch
        state = self.body.bind(self.op, *args).arguments
        op = self.op
        state.update(fc1_tile_n=op.persistent_fc1_tile_n, fc2_tile_n=op.persistent_fc2_tile_n,
                     rot_splits=op.rot_splits)
        exec(self.scheduler, self.env, state)
        blocks = int(state['actual_blocks'])
        if not blocks:
            self.result = ((), [], [])
            return
        state.update(lane=torch.arange(8), r_lane=state['packed_route_indices'][:8*blocks].view(blocks, 8))
        mask = torch.stack([eval(term, self.env, state).expand(blocks, 8) for term in self.tests]).all(0)
        valid = mask.sum(1)
        # Packed block consumers use warp/lane < valid_rows. No sparse holes.
        assert torch.equal(state['lane'] < valid[:, None], mask)
        tasks = tuple(int(state[key]) for key in ('actual_blocks', 'total_rot_tasks', 'total_fc1_tasks',
                      'total_fc2_tasks', 'fc1_chunk', 'fc2_chunk', 'active_ctas'))
        self.result = tasks, state['r_lane'][mask].tolist(), valid.tolist()

    def run(self, cap, packed, count, raw, sms):
        import torch
        self.raw, self.sms = raw, sms
        args = {name: object() for name in list(inspect.signature(self.invoke).parameters)[1:]}
        args.update(active_m=torch.tensor(cap), packed_route_indices=packed, packed_route_count=count,
                    grid_x=sms, route_num_experts=torch.tensor(512),
                    live_rows_ptr=NS(toint=lambda: 16) if self.op.live_rows else None)
        for name in args:
            if name.startswith('tier'):
                args[name] = 512
        self.result = None
        self.invoke(self.op, **args)
        assert self.result is not None
        return self.result


def packer(meta):
    import torch
    from b12x.moe._shared.kernels.w4a16 import route_pack as rp
    from export_b12x_exl3_routes_aot import _hy4_flash_live_stages
    stages = _hy4_flash_live_stages((12, 0), 80, 512, 16, 8)
    sizes = [meta['buffers'][name]['bytes']//4 for name in
             ('packed_route_indices', 'block_expert_ids', 'packed_route_count', 'expert_offsets', 'expert_counts')]
    # Same generator as the pinned route pack tests. Force a fully absent
    # token plus invalid raw and mapped expert IDs among otherwise live rows.
    g = torch.Generator().manual_seed(20260514 + 80 + 16 + 8)
    ids = torch.randint(0, 512, (80, 16), dtype=torch.int32, generator=g)
    mapping = torch.randperm(512, dtype=torch.int32, generator=g)
    mapping[ids[2, 3]] = -1
    ids[0] = -1
    ids[1, 2] = 512

    def run(rows, header=None):
        buffers = [ids, mapping, *(torch.empty(n, dtype=torch.int32) for n in sizes)]
        for name, (kernel, options) in stages.items():
            kw = options.copy()
            grid = kw.pop('grid')
            if name == 'sort':
                grid = (max(1, (rows+15)//16), 1, 1)
            args = buffers if name == 'small_prefix' else [buffers[i] for i in (0, 1, 2, 5)]
            if header is not None:
                kernel[grid](*args, torch.tensor(header, dtype=torch.int32), rows, **kw)
            else:
                kw.pop('TOP_K')
                getattr(rp, f'_pack_topk_routes_{name}_kernel')[grid](*args, rows*16, **kw)
        return buffers[2], buffers[4]

    raw = ids.flatten()
    expected = torch.where((raw >= 0) & (raw < 512) & (mapping[raw.clamp(0, 511)] >= 0))[0].tolist()
    return run, expected, ids, mapping


@unittest.skipUnless(ARTIFACTS, 'requires installed CPU dev environment')
class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT/'python/tools/aot'))
        import export_b12x_exl3_aot as tool
        cls.tool = tool

    @unittest.skipUnless(os.getenv('TRITON_INTERPRET') == '1', 'needs CPU route interpreter')
    def test_work(self):
        for tp in (1, 2):
            exact, live = map(CoreWork, select(self.tool, tp))
            pack, expected, _, _ = packer(manifest(tp, 80))
            steps = [[n, next(k for k in (4, 8, 16, 32, 48, 64, 80) if k >= n), 0, max(0, n-64)] for n in range(2, 81)]
            # Untrusted raw counts test device clamps. The host production
            # path admits only nonempty, in-range live counts.
            steps += [[raw, 80, 0, 0] for raw in (-1, 0, 1, 81)]
            for words in steps:
                raw, cap = words[:2]
                n = max(0, min(raw, cap))
                bounded = pack(cap, words)
                reference = pack(n)
                for sms in (170, 188):
                    observed = live.run(cap, *bounded, raw, sms)
                    wanted = exact.run(max(1, n), *reference, None, sms)
                    self.assertEqual(observed, wanted, (tp, words, sms))
                    self.assertEqual(sorted(observed[1]), [i for i in expected if i < 16*n])
            print(f'TP{tp} matched exact work and valid routes for {len(steps)} counts at 170 and 188 SMs')

    @unittest.skipUnless(os.getenv('TRITON_INTERPRET') == '1', 'needs CPU route interpreter')
    def test_chain(self):
        """Exercise every count with identical route and sum operands."""
        import numpy as np
        from test_hy4_flash_live_sum import SumCPU, inputs_from_pin
        from b12x.moe._shared.kernels.w4a16 import kernel
        for tp in (1, 2):
            steps = [[n, next(k for k in (4, 8, 16, 32, 48, 64, 80) if k >= n), 0, max(0, n-64)] for n in range(2, 81)]
            meta = manifest(tp, 80)
            pack, expected, ids, mapping = packer(meta)
            exact, live = map(CoreWork, select(self.tool, tp))
            options = self.tool._hy4_flash_sum_options(80)
            exact_sum = SumCPU(kernel, dict(options, live_rows=False))
            live_sum = SumCPU(kernel, options)
            # Use the pin's FC2 and weight generator with the very same IDs
            # and map that the two Triton stages consume.
            fc2, weights, ids, mapping, scales = inputs_from_pin(80, (ids, mapping))
            reference = exact_sum.run((fc2, weights, ids, mapping, scales), 80)
            self.assertTrue(np.isfinite(reference).all())
            for words in steps:
                n, cap, _, _ = words
                scheduled = live.run(cap, *pack(cap, words), n, 170)
                self.assertEqual(scheduled, exact.run(n, *pack(n), None, 170))
                active = sorted(scheduled[1])
                self.assertEqual(active, [i for i in expected if i < n*16])
                # Expose FC2 only for rows the interpreted core wrote. Any
                # use of an invalid lane now poisons a live output.
                sparse = np.full_like(fc2, np.nan).reshape(-1, 1536)
                sparse[active] = fc2.reshape(-1, 1536)[active]
                result = live_sum.run((sparse.reshape(-1), weights, ids, mapping, scales), cap, words)
                np.testing.assert_array_equal(result[:n].view(np.uint32), reference[:n].view(np.uint32))
                self.assertTrue((result[n:].view(np.uint32) == 0x7fc0abcd).all())
            print(f'TP{tp} combined {len(steps)} live headers with exact work, sparse FC2 and poisoned tails')

    def test_bridge(self):
        import package_exl3_aot as package
        for tp in (1, 2):
            meta = manifest(tp, 80)
            self.assertEqual(meta['sparkinfer_revision'], self.tool._pinned_sparkinfer.REVISION)
            _, twin = select(self.tool, tp)
            signature = list(inspect.signature(type(twin).__call__).parameters)[1:]
            for entry, role in zip(meta['objects'], ('core', 'sum')):
                header = 'header'+role
                args = [s.replace('exl3_'+role+'_', 'exl3_'+header+'_') for s in entry['parameters']]
                args.append('void *live_rows_ptr')
                meta['header_'+role] = dict(label='v41_exl3_'+header,
                    wrapper='cute_dsl_cuteafd_v41_exl3_'+header+'_wrapper', parameters=args)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root/'stub.h').write_text(CUDA)
                for entry in (*meta['objects'], meta['header_sum'], meta['header_core']):
                    (root/(entry['label']+'.h')).write_text(observer(entry))
                self.tool.write_bridge(root, meta)
                subprocess.run(['c++', '-shared', '-fPIC', '-std=c++17', str(root/'v41_exl3_bridge.cc'),
                                '-o', str(root/f'core{tp}.so')], check=True)
            names = [s.split()[-1].lstrip('*') for s in meta['header_core']['parameters'][1:]]
            self.assertEqual(names, signature)
            for slot in ('pointer_slots', 'scalar_slots'):
                self.assertEqual(meta['header_core'][slot], meta['objects'][0][slot])
            bad = copy.deepcopy(meta)
            bad['header_core']['parameters'].pop()
            with self.assertRaisesRegex(ValueError, 'core ABI'):
                self.tool.write_bridge(Path('/unused'), bad)
            del bad['header_sum']
            with self.assertRaisesRegex(ValueError, 'canonical m80'):
                self.tool.write_bridge(Path('/unused'), bad)
            args = NS(cxx='c++', cuda_include='include', cuda_libdir='lib', cuda_driver='cuda',
                      runtime=Path('runtime/lib.so'), bits=[4, 5])
            with patch.object(self.tool, 'export', return_value=meta), \
                    patch.object(package, 'verify_object_target'), patch.object(package.subprocess, 'run') as run:
                package._compile_exl3_variant(args, (12, 0), Path('raw'), meta['intermediate'], 512,
                                             80, 16, 'fp32', 'packed', dict(live_core=True))
                for label in ('core', 'sum', 'headercore', 'headersum'):
                    self.assertIn(f'raw/v41_exl3_{label}.o', run.call_args_list[0].args[0])


if __name__ == '__main__':
    unittest.main()
