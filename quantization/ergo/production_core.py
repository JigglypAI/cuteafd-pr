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


class ProjectionGate:
    """One gate workspace reused for both serialized widths and raw diagnostic."""

    def __init__(self, weight):
        self.scratch = torch.empty((128, weight.shape[0]), dtype=torch.float32, device=weight.device)
        self.stats = torch.empty((2, 2), dtype=torch.float64, device=weight.device)

    def add(self, which, actual, expected):
        tmp = self.scratch[:len(actual)]
        tmp.copy_(actual).sub_(expected).square_()
        self.stats[which, 0].add_(tmp.sum(dtype=torch.float64))
        tmp.copy_(expected).square_()
        self.stats[which, 1].add_(tmp.sum(dtype=torch.float64))

    def evaluate(self, rows, weight, restored, head, down_norm=None):
        self.stats.zero_()
        for chunk in rows.split(128):
            if down_norm is None:
                expected = project(chunk, weight, head)
                actual = project(chunk, restored, head)
                self.add(0, actual, expected)
            else:
                from .norm_objective import normalized_output
                expected = F.linear(chunk.to(weight.dtype), weight)
                actual = F.linear(chunk.to(restored.dtype), restored)
                self.add(1, actual.float(), expected.float())
                expected_norm = normalized_output(expected, down_norm.weight, down_norm.eps)
                actual_norm = normalized_output(actual, down_norm.weight, down_norm.eps)
                self.add(0, actual_norm.float(), expected_norm.float())
        ratios = []
        for numerator, denominator in self.stats.tolist()[:2 if down_norm is not None else 1]:
            if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
                raise ValueError("non-finite or zero held-out projection energy")
            ratios.append(numerator / denominator)
        return ratios


@torch.inference_mode()
def fit_core(stages, name, weight, row_stream, *, heldout_count, head=False, down_norm=None):
    """row_stream(split) yields (ordinal, native projection input) in corpus order."""
    stage = "fit-" + name.replace(".", "-")
    manifest = stages.load(stage)
    if manifest is None:
        acc = numerical.covariance_accumulator(weight.shape[1], weight.device)
        scaling = None
        for _, inputs in row_stream("calibration"):
            if down_norm is None:
                acc.add(inputs)
            else:
                from .norm_objective import inverse_rms
                flat = inputs.reshape(-1, weight.shape[1])
                # Unit route coefficient for the shared branch. Native output
                # norm is evaluated before either core encode from the same H.
                if scaling is None:
                    scaling = torch.empty((2048, weight.shape[1]), dtype=torch.float32, device=weight.device)
                if len(flat) > len(scaling):
                    raise ValueError("Ergo shared input exceeds frozen record width")
                native = F.linear(inputs, weight).reshape(-1, weight.shape[0])
                scaled = scaling[:len(flat)]
                scaled.copy_(flat).mul_(inverse_rms(native, down_norm.eps))
                acc.add(scaled)
        covariance = raw(acc)
        del acc, scaling
        if heldout_count <= 0:
            raise ValueError(f"{name}: no held-out rows")
        # Same last-16 witnesses and order, one allocation rather than a GPU
        # list plus duplicate cat. The final short slice is still evaluated.
        witness = torch.empty((heldout_count * 16, weight.shape[1]),
                              dtype=weight.dtype, device=weight.device)
        used = 0
        count = 0
        for ordinal, x in row_stream("heldout"):
            if ordinal != count or count >= heldout_count:
                raise ValueError("Ergo held-out witness record order changed")
            tail = x.reshape(-1, weight.shape[1])[-16:]
            witness[used:used + len(tail)].copy_(tail)
            used += len(tail)
            count += 1
        if count != heldout_count or not used:
            raise ValueError("incomplete Ergo held-out witness")
        witness = witness[:used]
        metrics = []
        packed = encode(name, weight, covariance, (8, 6), weight.device, metrics)
        del covariance
        gate = ProjectionGate(weight)
        for row in metrics:
            width = row["bits"]
            decoded = restore(packed, name, width, weight)
            scores = gate.evaluate(witness, weight, decoded, head, down_norm)
            nmse = scores[0]
            row.update(heldout_nmse=nmse, heldout_rows=len(witness), heldout_bar=BARS[width],
                       heldout_selection="last-16-native-inputs-per-heldout-prompt",
                       heldout_passed=nmse <= BARS[width])
            if down_norm is not None:
                row.update(heldout_raw_nmse=scores[1],
                           heldout_objective="native-shared-post-rmsnorm",
                           hessian_objective="unit-route-inverse-native-rms")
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
