"""Immutable source and checkpoint contract; metadata inspection reads no shard."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

CHECKPOINT = "Amazon-FMR/Ergo-bf16"
REVISION = "f47e685ec4b5095a0880e05cc514a4026859f9ed"
TRANSFORMERS_VERSION = "5.25.0"
TRANSFORMERS_REVISION = "100a003cfc8854ef2d743c259304ae05d4b97b1e"
TRANSFORMERS_FILES = {
    "models/ergo/configuration_ergo.py": "b168ae94cdbd82cc8e06d10e78b6f7b5c2bf726300596becaa0aecf2c75a1de5",
    "models/ergo/modeling_ergo.py": "66b912cc4ecb335f084195253c9a402552aa177e2eb42ba7510ebce67d92e9d3",
    "models/ergo/modular_ergo.py": "2335cbe7d9078145ff920e25a04c8830b7dc53c37f12daefef77730285af4a59",
    "masking_utils.py": "1ada512c7fa6f162bbc57f43c6263e32831c99133cf78902c5dfe6df8f2308f4",
    "integrations/moe.py": "fc7d77350019528fb830afb9cd683bf4f768ee0d9839cc70fadade32b281ea3f",
    "conversion_mapping.py": "a9773daad036f29bf546f34044cc098ca830945ccdccffafdd7c572bc8f130b8",
}
METADATA = {
    "chat_template.jinja": "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a",
    "config.json": "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b",
    "model.safetensors.index.json": "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e",
    "tokenizer_config.json": "de4a4da1aa15630d853359abaae977b0dc5c1566b97b0925eacdc03942e2b627",
    "tokenizer.json": "c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282",
    "generation_config.json": "b769a629ffad9bd136f50c70322ab3fa97c965d7d24712db7abc784e56db6356",
}
LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 64, 8192, 64, 8, 128
EXPERTS, TOPK, INTERMEDIATE, SHARED, DENSE = 256, 8, 4096, 8192, 32768
VOCAB, WINDOW = 262144, 512
TOTAL_BYTES, TENSORS, SHARDS = 2215668481024, 1149, 65
ROOT_ARITHMETIC = {
    "source": "Transformers v5.25.0 ErgoDecoderLayer and ErgoLinearWithFP32Output",
    "arithmetic": "Native BF16 branches and expert matrices, FP32 learned norms, residuals, router and "
                  "vocabulary outputs. Routed branches use learned expert RMS scales before the FP32 weighted sum.",
    "branch": "native BF16 weights/activations, FP32 residual stream and learned norms/gates",
    "attention": "eager; every fourth layer is global NoPE, otherwise 512-token local interleaved RoPE",
    "routing": "sigmoid, correction bias for selection only, top8 normalized weights rounded to branch dtype",
    "experts": "ReLU squared; learned per-route RMS normalization before FP32 weighted sum",
    "head": "official FP32-output linear with checkpoint branch dtype",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def outer_contract():
    return {
        "tok_embeddings.weight": ([VOCAB, HIDDEN], "F32"),
        "norm.weight": ([HIDDEN], "F32"),
        "output.weight": ([VOCAB, HIDDEN], "BF16"),
    }


def tensor_contract(index):
    """Expected native storage, independently checked against headers before loading.

    Layout comes from the pinned Transformers module and conversion mapping.
    Gate-kernel storage is BF16 (the model casts its runtime parameter to F32);
    the aggregate checkpoint index size independently matches that choice.
    Exact shape/dtype claims remain provisional until header validation.
    """
    if not 0 <= index < LAYERS:
        raise ValueError("Ergo layer out of range")
    result = {
        "attention.wqkv.weight": ([(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN], "BF16"),
        "attention.wo.weight": ([HIDDEN, HEADS * HEAD_DIM], "BF16"),
        "attention.q_norm.weight": ([HEAD_DIM], "F32"),
        "attention.k_norm.weight": ([HEAD_DIM], "F32"),
        **{f"{name}.weight": ([HIDDEN], "F32") for name in
           ("attention_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm")},
        **{f"{name}.scale": ([HIDDEN], "F32") for name in
           ("post_attention_residual", "post_ffn_residual")},
    }
    if index == 0:
        result.update({
            "feed_forward.up.weight": ([DENSE, HIDDEN], "BF16"),
            "feed_forward.down.weight": ([HIDDEN, DENSE], "BF16"),
        })
    else:
        result.update({
            "feed_forward.up_proj": ([EXPERTS, HIDDEN, INTERMEDIATE], "BF16"),
            "feed_forward.down_proj": ([EXPERTS, INTERMEDIATE, HIDDEN], "BF16"),
            "feed_forward.gate_kernel": ([HIDDEN, EXPERTS], "BF16"),
            "feed_forward.router_bias": ([EXPERTS], "F32"),
            "feed_forward.expert_output_norm.scale": ([EXPERTS, HIDDEN], "F32"),
            "feed_forward.shared_up_proj": ([HIDDEN, SHARED], "BF16"),
            "feed_forward.shared_down_proj": ([SHARED, HIDDEN], "BF16"),
            "feed_forward.shared_expert_output_norm.scale": ([HIDDEN], "F32"),
        })
    return {f"layers.{index}.{name}": entry for name, entry in result.items()}


def contract_bytes(contract):
    return sum(math.prod(shape) * {"BF16": 2, "F32": 4}[dtype]
               for shape, dtype in contract.values())


def expected_index():
    shards = {name: "model-00001-of-00065.safetensors" for name in outer_contract()}
    for layer in range(LAYERS):
        shards.update({name: f"model-{layer + 2:05d}-of-00065.safetensors"
                       for name in tensor_contract(layer)})
    return shards


def validate_metadata(snapshot):
    snapshot = Path(snapshot)
    if snapshot.name != REVISION:
        raise ValueError("Ergo reference requires the exact pinned BF16 snapshot")
    for name, expected in METADATA.items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"Ergo metadata differs: {name}")
    config = json.loads((snapshot / "config.json").read_bytes())
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())
    if index["weight_map"] != expected_index() or index["metadata"]["total_size"] != TOTAL_BYTES:
        raise ValueError("Ergo native index differs from expected layer/shard ownership")
    size = contract_bytes(outer_contract()) + sum(contract_bytes(tensor_contract(i)) for i in range(LAYERS))
    if size != TOTAL_BYTES or len(index["weight_map"]) != TENSORS or len(set(index["weight_map"].values())) != SHARDS:
        raise ValueError("Ergo native storage contract disagrees with the pinned index")
    return config


def validate_headers(snapshot):
    """Validate native storage after download, without importing Torch or reading payloads."""
    snapshot = Path(snapshot)
    validate_metadata(snapshot)
    index = expected_index()
    contract = outer_contract()
    for layer in range(LAYERS):
        contract.update(tensor_contract(layer))
    for shard in sorted(set(index.values())):
        path = snapshot / shard
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if not 2 <= size <= 64 * 2**20:
                raise ValueError(f"invalid Ergo header size: {shard}")
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError(f"short Ergo header: {shard}")
            header = json.loads(raw)
        header.pop("__metadata__", None)
        if set(header) != {key for key, value in index.items() if value == shard}:
            raise ValueError(f"Ergo shard inventory differs: {shard}")
        cursor = 0
        for name, descriptor in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            shape, dtype = contract[name]
            first, end = descriptor["data_offsets"]
            if (descriptor["shape"] != shape or descriptor["dtype"] != dtype
                    or first != cursor or end - first != contract_bytes({name: (shape, dtype)})):
                raise ValueError(f"Ergo native header differs: {name}")
            cursor = end
        if path.stat().st_size != 8 + size + cursor:
            raise ValueError(f"incomplete Ergo shard: {shard}")
    return TENSORS
