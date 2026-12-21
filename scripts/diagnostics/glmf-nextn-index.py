"""Prepare private CPU inputs for glmf_fitq2_sparse_device.

Run inside cuteafd-dev.sh cpu with the upstream Flash BF16 snapshot, the
glm5_flash fidelity windows.json and a private output directory as arguments.
This is a component input, not a full NextN forward. Feed the real token
embeddings directly to the NextN input norm, skipping target hidden fusion.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    windows = json.loads(args.windows.read_text())
    if windows["family"] != "glm5_flash":
        raise ValueError("expected GLM Flash fidelity windows")
    tokens = next(w["tokens"] for w in windows["windows"] if w["id"] == "a08")
    cfg = json.loads((args.snapshot / "config.json").read_text())
    text = cfg["text_config"]
    if text["num_hidden_layers"] != 45 or text["num_nextn_predict_layers"] != 1:
        raise ValueError("expected GLM 5.3 Flash with layer 45 NextN")
    shards = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        key = "model.language_model." + name
        with safe_open(args.snapshot / shards[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"expected BF16 {key}")
            return tensor

    def norm(x, name):
        x = x.float()
        return (x * (x.square().mean(-1, keepdim=True) + text["rms_norm_eps"]).rsqrt()
                * read("layers.45." + name)).bfloat16()

    def index(name):
        return read("layers.45.self_attn.indexer." + name)

    # Use a disjoint continuation after rolling back the last two tokens.
    ids = tokens[:2056] + tokens[2304:2307]
    if len(ids) != 2059 or ids[2054:2056] == ids[2056:2058]:
        raise ValueError("expected distinct rollback tokens")
    x = norm(read("embed_tokens.weight")[ids], "input_layernorm.weight")
    q = norm(torch.nn.functional.linear(x, read("layers.45.self_attn.q_a_proj.weight")),
             "self_attn.q_a_layernorm.weight")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, tensor in {
        "x": x,
        "q": q,
        "iq": index("wq_b.weight"),
        "ik": torch.cat([index("wk.weight"), index("weights_proj.weight"),
                         index("index_kpool_compress_gate")]),
        "norm": index("k_norm.weight"),
        "bias": index("k_norm.bias"),
        "ape": index("index_kpool_compress_ape"),
    }.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite {name}")
        tensor.contiguous().view(torch.uint8).numpy().tofile(args.out / name)
    (args.out / "config.json").write_text(json.dumps(cfg))
    print(args.snapshot.name, windows["set_sha256"], "a08", args.out)


if __name__ == "__main__":
    main()
