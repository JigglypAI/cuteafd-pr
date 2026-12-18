#!/usr/bin/env python3
"""Export B12x route packing as a native, stream-ordered CUDA driver bridge.

Uses the pinned B12x metadata kernels and capacity policy. Callers own seven
distinct, aligned int32 device buffers in manifest order through completion.
Create/destroy happen outside graph capture, on the owning CUDA context.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs

import argparse
import hashlib
import json
from pathlib import Path
import re

import _pinned_sparkinfer


def _hy4_flash_live_stages(compute, capacity, experts, topk, block_size):
    """Pinned device-count kernels for the mapped int32 small-prefix route ABI.

    The prepared launch compiler accepts only scalar counts. Its exact kernels
    stay intact. The device-count kernels take a header pointer *before* a
    scalar cap in rows, unlike the exact kernel's scalar count of routes.
    """
    if (compute, experts, topk, block_size) != ((12, 0), 512, 16, 8) or capacity not in (16, 80, 128):
        raise ValueError("live routes require Hy4-Flash SM120 decode m16/m80/m128")
    from b12x.moe._shared.kernels.w4a16 import route_pack as rp

    count, packed, blocks = rp.route_pack_capacity(capacity * topk, block_size, experts, topk=topk)
    if packed > rp._SMALL_PREFIX_MAX_PACKED_ROUTES or blocks > rp._SMALL_PREFIX_MAX_ROUTE_BLOCKS:
        raise ValueError("live routes require the small-prefix plan")
    block_e = rp._next_power_of_2(experts)
    common = dict(TOP_K=topk, NUM_EXPERTS=experts, HAS_EXPERT_MAP=True)
    prefix = dict(common, NUMEL_CAPACITY=count, BLOCK_SIZE=block_size,
        MAX_PACKED_ROUTES=packed, MAX_ROUTE_BLOCKS=blocks, BLOCK_E=block_e,
        BLOCK_T=rp._COUNT_BLOCK_T, SEARCH_STEPS=block_e.bit_length(),
        BLOCK_ROUTE_INIT=min(rp._next_power_of_2(packed), rp._SMALL_PREFIX_ROUTE_INIT_CHUNK),
        BLOCK_M=min(rp._next_power_of_2(blocks), rp._SMALL_PREFIX_BLOCK_M_CHUNK),
        COUNTS_ALIAS_PACKED=False, num_warps=8, grid=(1, 1, 1))
    sort = dict(common, BLOCK_T=rp._SORT_BLOCK_T, num_warps=4,
        grid=((capacity * topk + rp._SORT_BLOCK_T - 1) // rp._SORT_BLOCK_T, 1, 1))
    return dict(small_prefix=(rp._pack_topk_routes_small_prefix_live_kernel, prefix),
                sort=(rp._pack_topk_routes_sort_live_kernel, sort))


def _stages(plan):
    # stage, pointer indices, whether live_numel follows pointers, grid expression
    stages = ([('small_prefix', [0,1,2,3,4,5,6], True, '1')]
        if plan.use_small_prefix else [
            ('count', [0,1,6], True, '(live + 1023) / 1024'),
            ('prefix', [6,4,5], False, '1'),
            ('post_prefix', [2,3,5], True,
             str((max(plan.max_packed_routes, plan.max_route_blocks)+255)//256))])
    stages += [('sort', [0,1,2,5], True, '(live + 255) / 256')]
    return stages


def _launch_stage(index: int, obj: dict) -> list[str]:
    args = [f'&p[{j}]' for j in obj['pointer_slots']]
    if obj.get('live_rows'):
        args += ['&header', '&rows']
    elif obj['live_numel']:
        args.append('&live')
    args += ['&null_scratch', '&null_scratch']
    return ['{ void* args[] = {' + ','.join(args) + '};',
        f'error = cuLaunchKernel(ctx->functions[{index}], {obj["grid_x"]}, 1, 1, {obj["threads"]}, 1, 1, {obj["shared_bytes"]}, cuda_stream, args, nullptr);',
        'if (error) return error; }']


def _launch_source(capacity, topk, experts, slots, small_prefix, exact_objects, live_objects):
    if live_objects and (not small_prefix or [obj['stage'] for obj in live_objects] != ['small_prefix_live', 'sort_live']):
        raise ValueError('incomplete EXL3 live route stages')
    signature = 'void* opaque, void* const* pointers, const uint64_t* bytes, int32_t rows, '
    exact = f'extern "C" int cuteafd_exl3_routes_launch({signature}void* stream) {{'
    source = [
        f'static int launch({signature}const uint32_t* header, void* stream) {{' if live_objects else exact,
        f'if (!opaque || !pointers || !bytes || rows < 1 || rows > {capacity}) return CUDA_ERROR_INVALID_VALUE;',
        'auto* ctx = static_cast<Context*>(opaque); CUcontext current;',
        'CUresult error = cuCtxGetCurrent(&current); if (error) return error;',
        'if (current != ctx->owner) return CUDA_ERROR_INVALID_CONTEXT;',
        'CUdeviceptr p[7];']
    for i, count in enumerate(slots.values()):
        # Metadata kernels mask every ID read by live_numel. Router views expose
        # only live rows, even when a larger compiled capacity handles them.
        required = f'(uint64_t(rows) * {topk * 4})' if i == 0 else str(count * 4)
        source += [f'p[{i}] = reinterpret_cast<CUdeviceptr>(pointers[{i}]);',
            f'if (!p[{i}] || p[{i}] % 16 || bytes[{i}] < {required} || p[{i}] > UINT64_MAX - {required}) return CUDA_ERROR_INVALID_VALUE;']
    source += ['for (int i = 0; i < 7; ++i) for (int j = i+1; j < 7; ++j) {',
        'if (bytes[i] > UINT64_MAX-p[i] || bytes[j] > UINT64_MAX-p[j]) return CUDA_ERROR_INVALID_VALUE;',
        'if (p[i] < p[j]+bytes[j] && p[j] < p[i]+bytes[i]) return CUDA_ERROR_INVALID_VALUE; }',
        f'int32_t live = rows * {topk}; CUdeviceptr null_scratch = 0; auto cuda_stream = static_cast<CUstream>(stream);']
    if live_objects:
        source += ['if (header) {',
            'CUdeviceptr addr = reinterpret_cast<CUdeviceptr>(header);',
            'if (addr % 16 || addr > UINT64_MAX - 16) return CUDA_ERROR_INVALID_VALUE;',
            'for (int i = 0; i < 7; ++i) if (addr < p[i]+bytes[i] && p[i] < addr+16) return CUDA_ERROR_INVALID_VALUE; }']
    if not small_prefix:
        source += [f'error = cuMemsetD32Async(p[6], 0, {experts}, cuda_stream); if (error) return error;']
    if live_objects:
        source.append('if (header) {')
        for index, obj in enumerate(live_objects, len(exact_objects)):
            source += _launch_stage(index, obj)
        source.append('return CUDA_SUCCESS; }')
    for i, obj in enumerate(exact_objects):
        source += _launch_stage(i, obj)
    source += ['return CUDA_SUCCESS; }']
    if live_objects:
        source += [exact, 'return launch(opaque, pointers, bytes, rows, nullptr, stream); }',
            f'extern "C" int cuteafd_exl3_routes_header_capacity() {{ return {capacity}; }}',
            f'extern "C" int cuteafd_exl3_routes_launch_header_cap({signature}const uint32_t* header, void* stream) {{',
            'if (!header) return CUDA_ERROR_INVALID_VALUE;',
            'return launch(opaque, pointers, bytes, rows, header, stream); }']
    return source


def export(output: Path, capacity: int, experts: int, topk: int, block_size: int = 8,
           *, live_rows: bool = False) -> dict:
    import torch
    from b12x.moe._shared.kernels.w4a16.route_pack import compile_w4a16_route_pack_launches

    # 8256 rows is the widest compiled prefill extent: Kimi K3 merges three
    # 2752-row wave units into one expert unit, and each EXL3 cell embeds the
    # route table of its own capacity. Family ladders live in the packager.
    if not 1 <= capacity <= 8256 or not 1 <= topk <= min(experts, 16) or experts > 1024:
        raise ValueError('invalid EXL3 route capacity, top-k or expert count')
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) not in ((12, 0), (12, 1)):
        raise ValueError('requires SM120 or SM121')
    twins = _hy4_flash_live_stages((props.major, props.minor), capacity, experts, topk, block_size) if live_rows else {}
    plan = compile_w4a16_route_pack_launches(tokens=capacity, topk=topk,
        block_size=block_size, num_experts=experts, ordinal=0)
    if twins:
        prefix = twins['small_prefix'][1]
        if not plan.use_small_prefix or (plan.numel_capacity, plan.max_packed_routes, plan.max_route_blocks) != (
            prefix['NUMEL_CAPACITY'], prefix['MAX_PACKED_ROUTES'], prefix['MAX_ROUTE_BLOCKS']
        ):
            raise ValueError('EXL3 live route layout differs from exact')
    output.mkdir(parents=True, exist_ok=True)
    # The seven pointers follow the small-prefix ABI; larger plans reuse them.
    slots = dict(topk_ids=capacity*topk, expert_map=experts,
        packed_route_indices=plan.max_packed_routes,
        block_expert_ids=plan.max_route_blocks, packed_route_count=1,
        expert_offsets=experts+1, expert_counts=experts)
    stages = _stages(plan)
    source = ['#include <cuda.h>', '#include <cstdint>', '#include <new>']
    objects = []
    kernels = [(stage, False) for stage in stages]
    if twins:
        kernels.extend((stage, True) for stage in stages)
    for (name, indices, live, grid), header in kernels:
        if header:
            program, kwargs = twins[name]
            # All seven data views and the device header are 16-byte aligned.
            # 3 avoids value-one and divisibility specialization of the dynamic cap.
            with torch.cuda.device(0):
                kernel = program.warmup(*([torch.int32] * (len(indices) + 1)), 3, **kwargs)
            name += '_live'
        else:
            mapped = name not in ('prefix', 'post_prefix')
            kernel = plan.programs[name, torch.int32, mapped]
        if getattr(kernel.metadata, 'num_ctas', 1) != 1:
            raise ValueError('cluster launch ABI is not supported')
        for key in ('global_scratch_size', 'profile_scratch_size'):
            if getattr(kernel.metadata, key, 0):
                raise ValueError(f'unexpected {key}')
        cubin = kernel.asm['cubin']
        # Triton appends global/profile scratch pointers even when their sizes
        # are zero. They are real CUDA parameters, not Python launcher metadata.
        ptx = kernel.asm['ptx']
        entry = re.search(r'\.entry\s+' + re.escape(kernel.name) + r'\s*\((.*?)\)', ptx, re.S)
        if entry is None:
            raise ValueError('missing PTX entry parameter declaration')
        parameters = re.findall(r'\.param\s+\.(u\d+)\b', entry[1])
        expected = ['u64']*(len(indices) + int(header)) + (['u32'] if live else []) + ['u64','u64']
        if parameters != expected:
            raise ValueError(f'unexpected route kernel ABI: {parameters}, expected {expected}')
        (output / (name+'.cubin')).write_bytes(cubin)
        (output / (name+'.ptx')).write_text(ptx)
        source += [f'alignas(16) static const unsigned char code_{name}[] = {{',
            ',\n'.join(','.join(str(v) for v in cubin[i:i+24]) for i in range(0,len(cubin),24)), '};']
        objects.append(dict(stage=name, symbol=kernel.name,
            sha256=hashlib.sha256(cubin).hexdigest(), threads=kernel.metadata.num_warps*32,
            shared_bytes=kernel.metadata.shared, pointer_slots=indices,
            live_numel=live and not header, grid_x=grid, trailing_null_scratch_pointers=2))
        if header:
            objects[-1]['live_rows'] = True
    source += [f'struct Context {{ CUcontext owner; CUmodule modules[{len(objects)}]{{}}; CUfunction functions[{len(objects)}]{{}}; }};',
        'extern "C" int cuteafd_exl3_routes_destroy(void* opaque) {',
        'auto* ctx = static_cast<Context*>(opaque); if (!ctx) return CUDA_SUCCESS;',
        'CUcontext current; CUresult error = cuCtxGetCurrent(&current); if (error) return error;',
        'if (current != ctx->owner) return CUDA_ERROR_INVALID_CONTEXT;',
        'for (auto module : ctx->modules) if (module) cuModuleUnload(module); delete ctx; return CUDA_SUCCESS; }',
        'extern "C" int cuteafd_exl3_routes_create(void** output) {',
        'if (!output) return CUDA_ERROR_INVALID_VALUE; *output = nullptr;',
        'auto* ctx = new(std::nothrow) Context; if (!ctx) return CUDA_ERROR_OUT_OF_MEMORY;',
        'CUresult error = cuCtxGetCurrent(&ctx->owner);',
        'if (error || !ctx->owner) { delete ctx; return CUDA_ERROR_INVALID_CONTEXT; }',
        'CUdevice device; int major = 0, minor = 0;',
        'error = cuCtxGetDevice(&device);',
        'if (!error) error = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);',
        'if (!error) error = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);',
        f'if (!error && (major != {props.major} || minor != {props.minor})) error = CUDA_ERROR_INVALID_DEVICE;']
    for i, obj in enumerate(objects):
        source += [f'if (!error) error = cuModuleLoadData(&ctx->modules[{i}], code_{obj["stage"]});',
            f'if (!error) error = cuModuleGetFunction(&ctx->functions[{i}], ctx->modules[{i}], "{obj["symbol"]}");']
        if obj['shared_bytes'] > 49152:
            source += [f'if (!error) error = cuFuncSetAttribute(ctx->functions[{i}], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, {obj["shared_bytes"]});']
    source += ['if (error) { cuteafd_exl3_routes_destroy(ctx); return error; } *output = ctx; return CUDA_SUCCESS; }']
    exact_objects = objects[:len(stages)]
    live_objects = objects[len(stages):]
    source += _launch_source(capacity, topk, experts, slots, plan.use_small_prefix, exact_objects, live_objects)
    (output/'v41_exl3_routes.cc').write_text('\n'.join(source)+'\n')
    manifest = dict(schema='cuteafd.v41-exl3-routes-aot.v1',
        sparkinfer_revision=_pinned_sparkinfer.REVISION,
        compute=[props.major,props.minor], capacity=capacity, topk=topk,
        experts=experts, block_size=block_size, small_prefix=plan.use_small_prefix,
        buffers={k:dict(elements=v,bytes=v*4,dtype='int32') for k,v in slots.items()},
        objects=exact_objects)
    if twins:
        manifest.update(live_rows=True, live_route_abi='header_cap_rows', live_objects=live_objects)
    (output/'v41_exl3_routes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ('capacity','experts','small_prefix')}),flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--capacity', type=int, required=True)
    parser.add_argument('--experts', type=int, default=384)
    parser.add_argument('--topk', type=int, choices=range(1, 17), metavar='1..16', default=6)
    parser.add_argument('--block-size', type=int, choices=(8,16,32,64), default=8)
    parser.add_argument('--capability', type=int, choices=(120, 121), default=120)
    args = parser.parse_args()
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target(args.capability)
    export(args.output,args.capacity,args.experts,args.topk,args.block_size)
    if torch.cuda.is_initialized():
        raise RuntimeError('offline EXL3 route export initialized CUDA')
