#!/usr/bin/env bash
set -euo pipefail
if [[ $(hostname -s) != maxq ]]; then exit 2; fi
root=/home/tj/Developer/cuteafd/peerswarm.state/caches/ergo-mc-192
repo=$(cd "$(dirname "$0")/../.." && pwd)
snapshot=/mnt/sparknest/hf-home/hub/models--Amazon-FMR--Ergo-bf16/snapshots/f47e685ec4b5095a0880e05cc514a4026859f9ed
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export CUDA_HOME=/usr/local/cuda-13.4 TORCH_CUDA_ARCH_LIST=12.0
export PYTORCH_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.88,max_split_size_mb:512
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.88,max_split_size_mb:512
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=4
export PATH="$root/venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$root/vendor/site:$repo/quantization"
unit=$(basename "$(cut -d: -f3- /proc/self/cgroup | head -1)")
if [[ $unit != peerswarm-cuteafd-ergo192-*.service ]]; then
    echo "Expected the durable MaxQ Ergo production unit" >&2
    exit 2
fi
systemctl --user set-property --runtime "$unit" MemoryMax=80G MemorySwapMax=0
exec "$root/venv/bin/python" -m ergo.run --snapshot "$snapshot" --reference "$root/reference" \
    --corpus "$root/run/resplit-8315/corpus-80-20" --preflight "$root/run/resplit-8315/native-forward-preflight.json" \
    --down-qualification "$root/run/native121-normfit-v1/receipt.json" \
    --root "$root/run/production-stream-80-20-v1" --extension "$root/sm120-exl3/extension.json" \
    --remote-root /home/tj/Developer/cuteafd/peerswarm.state/caches/codex-ergo192-stage-80-20-v1 \
    --remote-checkout /home/tj/Developer/cuteafd/peerswarm.state/peers/codex/tasks/ergo192-random-split "$@"
