#!/usr/bin/env bash
set -euo pipefail
if [[ $(hostname -s) != maxq ]]; then exit 2; fi
root=/home/tj/Developer/cuteafd/peerswarm.state/caches/ergo-mc-192
repo=$(cd "$(dirname "$0")/../.." && pwd)
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export PYTHONPATH="$root/vendor/site:$repo/quantization"
snapshot=/mnt/sparknest/hf-home/hub/models--Amazon-FMR--Ergo-bf16/snapshots/f47e685ec4b5095a0880e05cc514a4026859f9ed
exec "$root/venv/bin/python" -m ergo.preflight --snapshot "$snapshot" --reference "$root/reference" --corpus "$root/run/resplit-8315/corpus-80-20" --output "$root/run/resplit-8315/native-forward-preflight.json"
