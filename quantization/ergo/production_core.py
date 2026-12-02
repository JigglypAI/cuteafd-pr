"""Dual-width fits with one raw Hessian and a serialized K8 causal replay."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from hy4_flash.run import encode, raw
from inkling2 import numerical


SUFFIXES = ("trellis", "suh", "svh", "mul1")
BARS = {8: 1e-4, 6: 1e-3}


def restore(values, module, bits, weight):
    packed = {key: values[f"k{bits}.{module}.{key}"] for key in SUFFIXES}
    return numerical.reconstruct_projection(
        packed, list(weight.shape), device=str(weight.device), dtype=torch.bfloat16, codebook="mul1")


def project(rows, weight, head):
    rows = rows.reshape(-1, weight.shape[1]).to(weight.dtype)
    if head:
        return torch.mm(rows, weight.T, out_dtype=torch.float32)
    return F.linear(rows, weight).float()


def evaluate(rows, weight, restored, head):
    stats = torch.zeros(2, dtype=torch.float64, device=weight.device)
    for chunk in rows.split(128):
        expected = project(chunk, weight, head)
        actual = project(chunk, restored, head)
        stats[0].add_((expected - actual).square().sum(dtype=torch.float64))
        stats[1].add_(expected.square().sum(dtype=torch.float64))
    numerator, denominator = stats.tolist()
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("non-finite or zero held-out projection energy")
    return numerator / denominator


@torch.inference_mode()
def fit_core(stages, name, weight, row_stream, *, head=False):
    """row_stream(split) yields (ordinal, native projection input) in corpus order."""
    stage = "fit-" + name.replace(".", "-")
    manifest = stages.load(stage)
    if manifest is None:
        acc = numerical.covariance_accumulator(weight.shape[1], weight.device)
        for _, inputs in row_stream("calibration"):
            acc.add(inputs)
        covariance = raw(acc)
        del acc
        tails = [x.reshape(-1, weight.shape[1])[-16:].clone() for _, x in row_stream("heldout")]
        if not tails:
            raise ValueError(f"{name}: no held-out rows")
        witness = torch.cat(tails)
        del tails
        metrics = []
        packed = encode(name, weight, covariance, (8, 6), weight.device, metrics)
        del covariance
        for row in metrics:
            width = row["bits"]
            decoded = restore(packed, name, width, weight)
            nmse = evaluate(witness, weight, decoded, head)
            row.update(heldout_nmse=nmse, heldout_rows=len(witness), heldout_bar=BARS[width],
                       heldout_selection="last-16-native-inputs-per-heldout-prompt",
                       heldout_passed=nmse <= BARS[width])
            del decoded
            if not row["heldout_passed"]:
                raise ValueError(f"{name} K{width}: held-out NMSE {nmse} exceeds {BARS[width]}")
        manifest = stages.write_batches(stage, [(0, packed)], {"metrics": metrics})
    else:
        packed = stages.read_batch(stage, 0)
    metrics = manifest["metadata"]["metrics"]
    if [(r["module"], r["bits"], r["heldout_passed"]) for r in metrics] != [
            (name, 8, True), (name, 6, True)]:
        raise ValueError(f"{name}: packed core stage has different gate evidence")
    if not head:
        weight.copy_(restore(packed, name, 8, weight))
    refs = {width: {f"{name}.{suffix}": stages.reference(stage, 0, f"k{width}.{name}.{suffix}")
                    for suffix in SUFFIXES} for width in (8, 6)}
    return stage, refs, metrics
