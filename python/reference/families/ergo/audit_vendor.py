#!/usr/bin/env python3
"""Audit installed official Ergo metadata/meta construction without any shard path.

The only model file this program accepts is a copied pinned config.json. Large
module parameters and assigned checkpoint-shaped placeholders live exclusively
on Torch's meta device. No reference forward, model acquisition, GPU or model
remote code occurs.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ergo import golden, sources


def audit(config_path):
    import torch
    import transformers
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    config_path = Path(config_path)
    if config_path.name != "config.json" or sources.digest(config_path) != sources.METADATA["config.json"]:
        raise ValueError("meta audit requires exact copied pinned config.json")
    raw = json.loads(config_path.read_bytes())
    config, vendor = golden.configured_vendor(raw)
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32}
    layers = []
    for index in (0, 1, 3, sources.LAYERS-1):
        prefix = f"layers.{index}."
        mapping = {}
        with torch.device("meta"):
            layer = vendor.ErgoDecoderLayer(config, index)
            original = layer.state_dict()
            # Simulate only the contract of native state loading; these tensors
            # have no backing storage and no values. Shapes/dtypes are reviewed
            # provisional metadata, not header/payload evidence.
            for full, (shape, dtype) in sources.tensor_contract(index).items():
                name = full.removeprefix(prefix)
                key, value = golden.native_state_entry(name, torch.empty(shape, dtype=dtype_map[dtype], device="meta"))
                expected_dtype = torch.float32 if name == "feed_forward.gate_kernel" else dtype_map[dtype]
                if value.dtype != expected_dtype:
                    raise ValueError(f"vendor conversion dtype differs: layer={index}, {key}")
                if key not in original or tuple(value.shape) != tuple(original[key].shape):
                    raise ValueError(f"vendor state shape differs: layer={index}, {key}")
                mapping[key] = value
            if set(mapping) != set(original):
                raise ValueError(f"vendor state names differ: layer={index}")
            layer.load_state_dict(mapping, strict=True, assign=True)
            assigned = layer.state_dict()
            for key, value in mapping.items():
                actual = assigned[key]
                if (actual.device.type != "meta" or actual.shape != value.shape
                        or actual.dtype != value.dtype):
                    raise ValueError(f"meta assignment did not preserve native contract: {key}")
            layers.append(dict(index=index, layer_type=config.layer_types[index],
                               mlp_type=config.mlp_layer_types[index],
                               state={key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                      for key, value in assigned.items()}))
        del layer, original, assigned, mapping
    with torch.device("meta"):
        rotary = vendor.ErgoRotaryEmbedding(config, device="meta")
        if rotary.rope_type != {"sliding_attention": "default"}:
            raise ValueError("vendor RotaryEmbedding does not skip full NoPE")
        if any(b.device.type != "meta" for b in rotary.buffers()):
            raise ValueError("rotary audit allocated physical tensor storage")
        norm = vendor.ErgoRMSNorm(sources.HIDDEN, config.rms_norm_eps)
        head = vendor.ErgoLinearWithFP32Output(sources.HIDDEN, sources.VOCAB,
                                             cast_input_to_weight_dtype=True)
        for module, name, shape, dtype in (
                (norm, "norm.weight", (sources.HIDDEN,), torch.float32),
                (head, "output.weight", (sources.VOCAB, sources.HIDDEN), torch.bfloat16)):
            module.load_state_dict({"weight": torch.empty(shape, dtype=dtype, device="meta")},
                                   strict=True, assign=True)
            if module.weight.device.type != "meta" or module.weight.dtype != dtype:
                raise ValueError(f"outer assignment did not preserve native metadata: {name}")
    # Check the called keyword interface against the pinned official functions;
    # signature binding only, never invoke a model forward or allocate scores.
    for fn in (create_causal_mask, create_sliding_window_causal_mask):
        inspect.signature(fn).bind(config=config, inputs_embeds=None, attention_mask=None,
                                   cache=None, position_ids=None)
    inspect.signature(vendor.ErgoDecoderLayer.forward).bind(
        None, None, position_embeddings=None, attention_mask=None, cache=None, position_ids=None)
    if torch.cuda.is_initialized():
        raise ValueError("meta audit initialized CUDA unexpectedly")
    return {"schema": "cuteafd-ergo-vendor-meta-v1", "status": "passed",
            "source_config_sha256": sources.METADATA["config.json"],
            "transformers_version": transformers.__version__,
            "transformers_revision": sources.TRANSFORMERS_REVISION,
            "transformers_files": sources.TRANSFORMERS_FILES,
            "torch_version": torch.__version__,
            "sources_sha256": sources.digest(Path(sources.__file__)),
            "runner_sha256": sources.digest(Path(golden.__file__)),
            "audit_sha256": sources.digest(Path(__file__)),
            "attention_layers": {k: config.layer_types.count(k) for k in set(config.layer_types)},
            "mlp_layers": {k: config.mlp_layer_types.count(k) for k in set(config.mlp_layer_types)},
            "rope_type": rotary.rope_type, "layers": layers,
            "outer_assignment": {"norm.weight": str(norm.weight.dtype), "output.weight": str(head.weight.dtype)},
            "checkpoint_header_read": False, "checkpoint_payload_read": False,
            "model_forward": False, "cuda_initialized": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.config_json)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}, sort_keys=True))


if __name__ == "__main__":
    main()
