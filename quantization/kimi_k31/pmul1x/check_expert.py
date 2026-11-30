"""Check the native W1/W3/SiTU/W2 expert against independent FP32 math.

Use three real source-probe projection fixtures, or an authenticated packed
expert stage and an input tensor. The source-probe fixtures may cover a single
intermediate unit. The stage option consumes all units of one routed expert.
Outputs are unweighted rows in input route order.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from probe import CODEBOOK, HIDDEN, INTERMEDIATE, KIMI_REVISION, digest, load_oracle


def activation_params(config):
    data = config.read_bytes()
    if hashlib.sha256(data).hexdigest() != "d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202":
        raise ValueError("wrong Kimi config digest")
    cfg = json.loads(data)["text_config"]
    if cfg["hidden_act"] != "situ":
        raise ValueError("invalid checkpoint activation")
    return cfg["activation_situ_beta"], cfg["activation_situ_linear_beta"]


class Projection(ctypes.Structure):
    _fields_ = [(s, ctypes.c_void_p) for s in ("tiles", "su", "sv")]


def fixture_data(paths):
    packs, matrices, inputs, slot = [], [], None, None
    for path, field in zip(paths, ("w1", "w3", "w2")):
        with np.load(path, allow_pickle=False) as f:
            info = json.loads(str(f["identity"]))
            current, proj = info["tensor"].rsplit(".", 1)
            if (proj != field or (slot and current != slot) or info["codebook"] != CODEBOOK
                    or info["width"] != 2 or info["comparison_source_revision"] != KIMI_REVISION):
                raise ValueError("expected W1/W3/W2 of the same source-probe expert")
            if info["raw_sha256"] != hashlib.sha256(f["raw"].tobytes()).hexdigest():
                raise ValueError("fixture tile digest mismatch")
            slot = current
            if inputs is None:
                inputs = torch.from_numpy(f["x"]).float()
            elif field == "w3" and not np.array_equal(inputs.numpy(), f["x"]):
                raise ValueError("gate and up fixtures use different witnesses")
            packs.append(tuple(torch.from_numpy(f[key]).contiguous() for key in ("raw", "su", "sv")))
            matrices.append(torch.from_numpy(f["oracle_weight"]))
    return packs, matrices, inputs


def stage_data(args):
    if (not args.oracle or not args.input or not args.slot or not args.stage_sha256
            or not args.input_sha256 or digest(args.stage) != args.stage_sha256
            or digest(args.input) != args.input_sha256):
        raise ValueError("stage requires trusted stage/input SHA256, expected layer/expert and public oracle")
    ref = load_oracle(args.oracle)
    packs, matrices = [], []
    with safe_open(args.stage, framework="pt", device="cpu") as f:
        m = f.metadata()
        if (m["format"] != "cuteafd.pmul1x-k2-expert-stage/1" or m["codebook"] != CODEBOOK
                or (m["layer"],m["expert"]) != tuple(map(str,args.slot))):
            raise ValueError("wrong stage format or codebook")
        for field in ("w1", "w3", "w2"):
            prefix = f"language_model.model.layers.{m['layer']}.block_sparse_moe.experts.{m['expert']}.{field}"
            raw, su, sv = (f.get_tensor(prefix + "." + suffix) for suffix in ("trellis", "suh", "svh"))
            k, n = (INTERMEDIATE, HIDDEN) if field == "w2" else (HIDDEN, INTERMEDIATE)
            if (raw.shape != (k // 16, n // 16, 32) or raw.dtype != torch.int16
                    or su.shape != (k,) or sv.shape != (n,) or su.dtype != torch.float16 or sv.dtype != torch.float16):
                raise ValueError(f"invalid staged {field}")
            raw = raw.view(torch.uint8).reshape(-1, 64)
            packs.append((raw, su.float(), sv.float()))
            decoded = torch.cat([ref.decode_tiles(t, 2, CODEBOOK) for t in raw.split(256)])
            grid = decoded.view(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n)
            matrices.append(ref.reconstruct(grid, su, sv))
    with safe_open(args.input, framework="pt", device="cpu") as f:
        inputs = f.get_tensor(args.input_key).float()
    return packs, matrices, inputs


def run(args):
    packs, matrices, x = fixture_data(args.fixtures) if args.fixtures else stage_data(args)
    k, n = matrices[0].shape
    if (x.ndim != 2 or len(x) < 33 or x.shape[1] != k or k % 128 or n % 128
            or matrices[1].shape != (k, n) or matrices[2].shape != (n, k)):
        raise ValueError("incompatible two-projection expert geometry")
    # Exact K3.1 checkpoint params, used by the native Kimi SiTU paths.
    beta, linear_beta = activation_params(args.config)
    x = x[:33].contiguous()
    gate, up = x @ matrices[0], x @ matrices[1]
    z = (beta * torch.tanh(gate / beta) * torch.sigmoid(gate)) * (linear_beta * torch.tanh(up / linear_beta))
    expected = (z @ matrices[2]).cuda()
    for (raw, su, sv), matrix in zip(packs, matrices):
        a, b = matrix.shape
        if (raw.shape != (a*b//256, 64) or raw.dtype != torch.uint8
                or su.shape != (a,) or sv.shape != (b,) or su.dtype != torch.float32 or sv.dtype != torch.float32
                or not torch.isfinite(su).all() or not torch.isfinite(sv).all()):
            raise ValueError("invalid native packed projection buffers")
    dev_packs = [tuple(t.cuda() for t in pack) for pack in packs]
    desc = (Projection * 3)(*(Projection(*(t.data_ptr() for t in pack)) for pack in dev_packs))
    lib = ctypes.CDLL(str(args.library.resolve()))
    fn = lib.pmul1x_k2_expert
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(Projection), ctypes.c_void_p, ctypes.c_size_t,
                   ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    x = x.cuda()
    query = lib.pmul1x_k2_expert_workspace
    query.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    query.restype = ctypes.c_int
    capacity = ctypes.c_size_t()
    if query(33, k, n, ctypes.byref(capacity)):
        raise ValueError("invalid expert dimensions")
    guarded = torch.full((2 + capacity.value,), float("inf"), device=x.device)
    scratch = guarded[1:-1]
    y = torch.empty((34, k), device=x.device)
    prev = None
    for rows in (*range(1,10),15,16,17,33):
        def launch(capacity):
            return fn(x.data_ptr(), desc, scratch.data_ptr(), capacity, y.data_ptr(),
                      rows, k, n, beta, linear_beta, torch.cuda.current_stream().cuda_stream)
        y.fill_(float("inf"))
        if launch(rows * (2*n + (k//128)*n) - 1) == 0 or not torch.isposinf(y).all():
            raise ValueError("invalid workspace was accepted or wrote output")
        if (launch(scratch.numel()) != 0 or not torch.isposinf(y[rows:]).all()
                or not torch.isposinf(guarded[[0,-1]]).all()):
            raise RuntimeError("expert launch failure or guard corruption")
        current = y[:rows].clone()
        if prev is not None and not torch.equal(current[:len(prev)].view(torch.int32), prev.view(torch.int32)):
            raise ValueError("expert changed output bits with row count")
        prev = current
        # Reverse the real rows and poison one neighbour. Compare every
        # unaffected output bit, including across the 8-row MMA boundary.
        saved = x[:rows].clone()
        x[:rows].copy_(saved.flip(0))
        x[0].fill_(float("nan"))
        if launch(scratch.numel()) or not torch.equal(
                y[1:rows].view(torch.int32), current.flip(0)[1:].view(torch.int32)):
            raise ValueError("neighbouring routes affected output bits")
        x[:rows].copy_(saved)
        ref = expected[:rows]
        relative = ((current - ref).norm() / ref.norm()).item()
        if not np.isfinite(relative) or relative > 2e-5:
            raise ValueError(f"native W1/W3/SiTU/W2 error {relative}")
        print(json.dumps(dict(rows=rows, hidden=k, intermediate=n, relative_l2=relative,
                              max_abs=(current - ref).abs().max().item())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixtures", type=Path, nargs=3)
    group.add_argument("--stage", type=Path)
    parser.add_argument("--stage-sha256")
    parser.add_argument("--slot", type=int, nargs=2, metavar=("LAYER","EXPERT"))
    parser.add_argument("--input-sha256")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--input-key", default="x")
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
