"""Fit and install serialized K4 Ergo experts in a single resident vendor layer."""
from __future__ import annotations

import math
import sys

import torch

from ernie55_flash.routing import recovered_covariance
from hy4_flash.storage import HostExpertStaging
from inkling2 import numerical
from .routing import collect_routes


GROUP_SIZE = 8
SUFFIXES = ("trellis", "suh", "svh", "mul1")


def module_names(layer, expert):
    base = f"layers.{layer}.feed_forward.experts.{expert}."
    return base + "up_proj", base + "down_proj"


def decode(packed, native):
    # The fork consumes and returns [output, input]. The vendor stores both
    # matrices [input, output] and uses an ordinary (non-transposed) right operand.
    weight = numerical.reconstruct_projection(packed, list(reversed(native.shape)), device=native.device,
                                              dtype=torch.bfloat16, codebook="mul1")
    return weight.T.contiguous()


def fit_projection(name, native, covariance, evidence):
    packed, diagnostics, spec = numerical.quantize_projection(
        native.T, covariance, bits=4, seed=787, sigma=.025, device=native.device, codebook="mul1")
    if set(packed) != set(SUFFIXES) or spec["bits"] != 4:
        raise ValueError(f"invalid Ergo K4 encoding for {name}")
    size = sum(x.numel() * x.element_size() for x in packed.values())
    metric = dict(spec | diagnostics | evidence, module=name, bits=4,
                  effective_bits_per_weight=8 * size / native.numel())
    return {f"{name}.{k}": v for k, v in packed.items()}, decode(packed, native), metric


class ExpertFit:
    def __init__(self, mlp, row_stream, token_counts, chunk_rows, stage_bytes):
        self.experts = mlp.experts
        device = self.experts.up_proj.device
        self.train = collect_routes(mlp, row_stream("calibration"), token_counts["calibration"], calibration=True)
        self.held = collect_routes(mlp, row_stream("heldout"), token_counts["heldout"], calibration=False)
        self.train_bank = HostExpertStaging(self.train.latent, device, chunk_rows, stage_bytes)
        chunk_bytes = chunk_rows * self.held.latent.size(1) * self.held.latent.element_size()
        self.held_bank = HostExpertStaging(self.held.latent, device, chunk_rows, chunk_bytes)
        self.gains = torch.empty((chunk_rows, 1), device=device, dtype=torch.float32)
        self.energy = torch.empty((2, 2), device=device, dtype=torch.float64)

    def score(self, expert, native, restored, metrics):
        rows, gamma = self.held.expert(expert)
        natural = len(rows)
        if not natural:
            end = len(self.held.latent)
            rows = torch.arange(max(0, end - 128), end)
        self.energy.zero_()
        offset = 0
        for chunk in self.held_bank.select(rows)(len(rows)):
            x = chunk.bfloat16()
            ref_up = x @ native[0]
            quant_up = x @ restored[0]
            active = self.experts.act_fn(quant_up)
            for i, (actual, expected) in enumerate(((quant_up, ref_up), (active @ restored[1], active @ native[1]))):
                expected = expected.double()
                diff = actual.double() - expected
                if i == 1 and natural:
                    gain = self.gains[:len(x)].copy_(gamma[offset:offset + len(x), None])
                    diff.mul_(gain)
                    expected.mul_(gain)
                self.energy[i, 0].add_(diff.square().sum())
                self.energy[i, 1].add_(expected.square().sum())
            offset += len(x)
        for metric, (error, energy) in zip(metrics, self.energy.tolist(), strict=True):
            if not (math.isfinite(error) and math.isfinite(energy) and energy > 0 and error / energy <= .01):
                raise ValueError(f"Ergo K4 held-out gate failed for {metric['module']}: error={error}, energy={energy}")
            metric.update(heldout_nmse=error / energy, heldout_bar=.01, heldout_passed=True,
                          heldout_reference_energy=energy, heldout_rows=len(rows), heldout_natural_rows=natural,
                          heldout_selection="natural" if natural else "heldout-tail-no-natural-route")

    def encode(self, expert, names):
        native = self.experts.up_proj[expert], self.experts.down_proj[expert]
        rows, gamma, evidence = self.train.calibration(expert)
        chunks = self.train_bank.select(rows)
        acc = numerical.covariance_accumulator(native[0].shape[0], native[0].device)
        if len(rows):
            for x in chunks(len(rows)):
                acc.add(x)
        raw = recovered_covariance(acc, evidence)
        del acc
        up_values, up, up_metric = fit_projection(names[0], native[0], raw, evidence)
        del raw
        acc = numerical.covariance_accumulator(native[1].shape[0], native[1].device)
        offset = 0
        if len(rows):
            for x in chunks(len(rows)):
                active = self.experts.act_fn(x.bfloat16() @ up)
                gain = self.gains[:len(x)].copy_(gamma[offset:offset + len(x), None])
                acc.add(active.float().mul_(gain))
                offset += len(x)
        raw = recovered_covariance(acc, evidence)
        del acc
        down_values, down, down_metric = fit_projection(names[1], native[1], raw, evidence)
        del raw
        metrics = [up_metric, down_metric]
        self.score(expert, native, (up, down), metrics)
        native[0].copy_(up)
        native[1].copy_(down)
        return up_values | down_values, metrics


def replay_group(stages, name, layer, mlp, start, stop):
    for expert in range(start, stop):
        values = stages.read_batch(name, expert - start)
        names = module_names(layer, expert)
        if values.keys() != {f"{key}.{s}" for key in names for s in SUFFIXES}:
            raise ValueError(f"incomplete Ergo expert record at {name}/{expert}")
        for key, native in zip(names, (mlp.experts.up_proj[expert], mlp.experts.down_proj[expert]), strict=True):
            packed = {s: values[f"{key}.{s}"] for s in SUFFIXES}
            if packed["trellis"].shape[-1] != 4 * 16:
                raise ValueError(f"unexpected Ergo expert bitrate at {key}")
            native.copy_(decode(packed, native))


@torch.inference_mode()
def fit_experts(layer_id, mlp, row_stream, token_counts, stages, on_group, *, chunk_rows=2048, stage_bytes=8 << 30):
    """Call on_group(layer_id, start, stop, packed_refs, metrics) after each group commits.

    Input iterators yield ordered (ordinal, [tokens, hidden] BF16) pairs. Native
    weights must be loaded afresh on retry. The caller runs the vendor MoE on
    subsequent wavefront replay, including per-expert RMS, native route weights,
    slot reduction, output cast, and shared branch addition.
    """
    up, down = mlp.experts.up_proj, mlp.experts.down_proj
    if (up.ndim != 3 or down.shape != (up.shape[0], up.shape[2], up.shape[1]) or up.device != down.device
            or up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16 or not 1 <= layer_id <= 63):
        raise ValueError("invalid native Ergo expert geometry")
    worker = None
    completed = []
    for start in range(0, len(up), GROUP_SIZE):
        stop = min(start + GROUP_SIZE, len(up))
        stage = f"ergo-l{layer_id:02d}-experts-{start:03d}"
        manifest = stages.load(stage, checksum=True)
        if manifest is None:
            if worker is None:
                worker = ExpertFit(mlp, row_stream, token_counts, chunk_rows, stage_bytes)
            metrics = []
            metadata = {"metrics": metrics}

            def records():
                for expert in range(start, stop):
                    values, pair = worker.encode(expert, module_names(layer_id, expert))
                    metrics.extend(pair)
                    yield expert - start, values
                if up.is_cuda:
                    quant = sys.modules["gptqmodel.exllamav3.modules.quant.exl3_lib.quantize"]
                    metadata.update(cuda_allocated_bytes=torch.cuda.memory_allocated(up.device),
                                    cuda_reserved_bytes=torch.cuda.memory_reserved(up.device),
                                    trellis_workspace_count=len(quant._workspace_buffers))

            manifest = stages.write_batches(stage, records(), metadata, segment_batches=GROUP_SIZE, segment_bytes=256 << 20)
        else:
            if len(manifest["entries"]) != stop - start:
                raise ValueError(f"incomplete Ergo expert group {stage}")
            replay_group(stages, stage, layer_id, mlp, start, stop)
        refs = {f"{key}.{s}": stages.reference(stage, expert - start, f"{key}.{s}")
                for expert in range(start, stop) for key in module_names(layer_id, expert) for s in SUFFIXES}
        metrics = manifest["metadata"]["metrics"]
        expected = [key for expert in range(start, stop) for key in module_names(layer_id, expert)]
        if ([m["module"] for m in metrics] != expected or
                any(m["bits"] != 4 or m["heldout_passed"] is not True or not 0 <= m["heldout_nmse"] <= .01
                    for m in metrics)):
            raise ValueError(f"invalid committed Ergo expert metrics at {stage}")
        on_group(layer_id, start, stop, refs, metrics)
        completed.append(stage)
    return completed
