#!/usr/bin/env python3
"""Export the pointer-only V4.1 FP4 overlay scorer; reject unexpected C ABIs."""

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs
import argparse, hashlib, json, os, re
from pathlib import Path
import _pinned_sparkinfer  # noqa: F401
from b12x._lib.aot_target import describe_target

# A cached runtime executable lacks the MLIR module required by export_to_c.
os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
describe_target('sm120')
import torch
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Int32, Int64, BFloat16, Float32
from b12x._lib.compiler import compile as compile_kernel, KernelCompileSpec
from b12x._lib.utils import make_ptr, current_cuda_stream
from b12x.attention.dsa_indexer._v41_overlay import V41OverlayScore

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--score-math', choices=('bf16', 'mxfp4'), default='bf16')
a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
types=[Uint8,Uint8,BFloat16,Uint8,Uint8,Uint32,Int64,Int64,Int64,Float32,Uint8,Uint8]
scorer = V41OverlayScore
if a.score_math == 'mxfp4':
    from b12x.attention.dsa_indexer import _v41_overlay
    scorer = getattr(_v41_overlay, 'V41OverlayScoreMXFP4Pilot', None)
    if scorer is None or not scorer.native_mxfp4:
        p.error('native MXFP4 overlay scoring requires a supporting verified SparkInfer revision')
raw=compile_kernel(scorer(),
    *[make_ptr(t,16,cute.AddressSpace.gmem,assumed_align=1) for t in types],
    Int32(1),Int32(1),Int32(1),Int32(1),Int64(256),Int64(1),current_cuda_stream(),
    compile_spec=KernelCompileSpec.from_key('attention.indexer.v41_overlay',1,(a.score_math,)))
raw.export_to_c(str(a.output_dir),'v41_index_score','cuteafd_v41_index_score')
h=(a.output_dir/'v41_index_score.h').read_text()
pointers='q qs weights keys ks pages lengths metadata positions output proposals ps'.split()
i32='rows width slots stride'.split();i64='capacity proposal_capacity'.split()
expected=['cuteafd_v41_index_score_Kernel_Module_t *module']
expected += ['void *'+x for x in pointers]+['int32_t '+x for x in i32]+['int64_t '+x for x in i64]+['cudaStream_t stream']
sig=re.search(r'static inline int32_t cute_dsl_cuteafd_v41_index_score_wrapper\(([^)]*)\)',h)
normalize=lambda x:re.sub(r'\s+','',x)
if not sig or normalize(sig[1])!=normalize(','.join(expected)):
    raise ValueError('unexpected V4.1 index generated signature')
args=re.search(r'void \*args\[20\] = \{([^}]*)\}',h)
if not args or normalize(args[1])!=','.join('&'+x for x in pointers+i32+i64+['stream','ret']):
    raise ValueError('unexpected V4.1 index generated dispatch order')
# Keep the packed load alignment contract attached to the exported object.
with (a.output_dir/'v41_index_score.h').open('a') as header:
    header.write(f'\n#define CUTEAFD_V41_INDEX_PACKED_ALIGNMENT {4 if a.score_math == "mxfp4" else 1}\n')
manifest=dict(score_math=a.score_math,pointers=pointers,i32=i32,i64=i64,artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.output_dir/'v41_index_score.h',a.output_dir/'v41_index_score.o']})
(a.output_dir/'v41_index_score.json').write_text(json.dumps(manifest,indent=2)+'\n')
if torch.cuda.is_initialized():
    raise RuntimeError('offline V4.1 index export initialized CUDA')
