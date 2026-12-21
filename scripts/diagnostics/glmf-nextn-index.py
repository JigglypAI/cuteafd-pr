"""Prepare private CPU inputs for glmf_fitq2_sparse_device.

Run inside cuteafd-dev.sh cpu with the upstream Flash BF16 snapshot, the
glm5_flash fidelity windows.json and a private output directory as arguments.
By default feed embeddings directly to the NextN input norm. For
glmf_fitq2_paired_sparse_device, pass --capture pointing at a completed
two-window target capture. Both modes stop at the index component.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def paired_hidden(root, ids):
    # The capture writes absolute filenames. Use its original directory
    # only to look up hashes, always reading from the requested directory.
    combined = Path("oracle-rows-1-2058.bf16")
    manifest = {}
    for line in (root / "complete.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if path in manifest:
            raise ValueError(f"duplicate capture file {path}")
        manifest[path] = digest
    directories = [path.parent for path in manifest if path.name == combined.name]
    if len(directories) != 1:
        raise ValueError("expected one combined hidden file in capture")

    def checked(path):
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest.get(directories[0] / path):
            raise ValueError(f"incorrect or missing capture digest for {path}")
        return data

    def window(name, tokens):
        directory = Path("windows") / name
        packed = struct.pack(f"<{len(tokens)}I", *tokens)
        if (checked(directory / "tokens.bin") != packed
                or checked(directory / "next.u32") != packed[4:]):
            raise ValueError(f"misaligned {name} tokens")
        data = checked(directory / "hidden.bf16")
        if len(data) != (len(tokens) - 1) * 8192:
            raise ValueError(f"bad {name} hidden shape")
        return data

    original = window("original", ids[:2056])
    rollback = window("rollback", ids[:2054] + ids[2056:])
    # The first replacement uses the same predecessor as the rejected token.
    if original[:2054 * 8192] != rollback[:2054 * 8192]:
        raise ValueError("target prefix differs after rollback")
    raw = checked(combined)
    if raw != original + rollback[2053 * 8192:]:
        raise ValueError("misaligned paired hidden rows")
    target = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, 4096)
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite paired hidden rows")
    return target


def producer_reference(out, x, q, iq, wk, weights, gate, norm, bias, ape, paired):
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

    # Page 7 and every completed version of pools 512 and 513.
    if paired:
        # Positions 1..2055 produce only 2055 pairs. Pool 513 completes
        # for the first time after retaining 2053 and appending three.
        rows = torch.cat([x[1792:2053], x[2055:2058]])
    else:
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
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    paired = args.capture is not None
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
        normalized = x * (x.square().mean(-1, keepdim=True) + text["rms_norm_eps"]).rsqrt()
        # Glm5NextTextRMSNorm rounds before applying the checkpoint weight.
        # Preserve the original component fixture's single rounding.
        if paired:
            normalized = normalized.bfloat16()
        return (normalized * read("layers.45." + name)).bfloat16()

    def index(name):
        return read("layers.45.self_attn.indexer." + name)

    # Use a disjoint continuation after rolling back the last two tokens.
    ids = tokens[:2056] + tokens[2304:2307]
    if len(ids) != 2059 or ids[2054:2056] == ids[2056:2058]:
        raise ValueError("expected distinct rollback tokens")
    if paired:
        target = paired_hidden(args.capture, ids)
        embedded = read("embed_tokens.weight")[ids[1:]]
        joined = torch.cat([norm(embedded, "enorm.weight"), norm(target, "hnorm.weight")], dim=-1)
        residual = F.linear(joined, read("layers.45.eh_proj.weight"))
    else:
        residual = read("embed_tokens.weight")[ids]
    x = norm(residual, "input_layernorm.weight")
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
    producer_reference(args.out, x, q, iq, wk, weights, gate, norm_w, bias, ape, paired)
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
