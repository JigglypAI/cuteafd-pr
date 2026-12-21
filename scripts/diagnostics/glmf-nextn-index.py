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
import torch.nn.functional as F
from safetensors import safe_open


def producer_reference(out, x, q, iq, wk, weights, gate, norm, bias, ape):
    # Glm5NextTextIndexer.forward/get_pooled_states, without the native packed
    # projection. Accumulate in FP32 and round at the model's BF16 boundaries.
    def project(rows, matrix):
        return F.linear(rows.float(), matrix.float()).bfloat16()

    def encode(rows):
        rows = rows.float()
        scale = rows.abs().amax(-1) / 448
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError("degenerate index vector")
        return (rows / scale.unsqueeze(-1)).to(torch.float8_e4m3fn), scale

    # The native ABI folds both score factors and the FP8 query scale into
    # weights. Cover every query used by the initial and replacement batches.
    query, qscale = encode(project(q[2048:], iq).reshape(-1, 32, 128))
    heads = project(x[2048:], weights).float() * (32 * 128)**-0.5 * qscale

    # Page 7, pools 512 and 513, then pool 513 after replacing two rows.
    rows = torch.cat([x[1792:2056], x[2052:2054], x[2056:2058]])
    keys = F.layer_norm(project(rows, wk).float(), (128,), norm.float(), bias.float(),
                        eps=1e-6).bfloat16()
    logits = project(rows, gate).reshape(-1, 4, 128).float() + ape.float()
    probs = logits.softmax(dim=1).bfloat16()
    pools, scales = encode((probs * keys.reshape(-1, 4, 128)).sum(dim=1))
    for name, tensor in {"query": query, "heads": heads, "pools": pools, "scales": scales}.items():
        if not torch.isfinite(tensor.float()).all():
            raise ValueError(f"nonfinite reference {name}")
        tensor.contiguous().view(torch.uint8).numpy().tofile(out / f"ref-{name}")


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
    q = norm(F.linear(x, read("layers.45.self_attn.q_a_proj.weight")),
             "self_attn.q_a_layernorm.weight")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    iq = index("wq_b.weight")
    wk = index("wk.weight")
    weights = index("weights_proj.weight")
    gate = index("index_kpool_compress_gate")
    norm_w = index("k_norm.weight")
    bias = index("k_norm.bias")
    ape = index("index_kpool_compress_ape")
    producer_reference(args.out, x, q, iq, wk, weights, gate, norm_w, bias, ape)
    for name, tensor in {
        "x": x,
        "q": q,
        "iq": iq,
        "ik": torch.cat([wk, weights, gate]),
        "norm": norm_w,
        "bias": bias,
        "ape": ape,
    }.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite {name}")
        tensor.contiguous().view(torch.uint8).numpy().tofile(args.out / name)
    (args.out / "config.json").write_text(json.dumps(cfg))
    print(args.snapshot.name, windows["set_sha256"], "a08", args.out)


if __name__ == "__main__":
    main()
