"""Bounded Ergo host inputs, source expert extents, and native-slot replay.

Source-native expert storage is a single reusable pair during fitting. Replay
owns a separate reconstructed-only layer arena after that pair and the Hessian
staging banks retire. The vendor reduces unsorted top-k *slots*, not ascending
expert ids: a bounded tile of weighted FP32 slots preserves that reduction.
No unsummed output is written to disk.
"""
from __future__ import annotations

import math
import os
import importlib

import torch

from . import recipe


class InputBank:
    """One CPU BF16 bank, immutable ordered record boundaries, reusable transfer."""

    def __init__(self, tokens, width):
        if tokens <= 0 or width <= 0:
            raise ValueError("empty Ergo input bank")
        self.latent = torch.empty((tokens, width), dtype=torch.bfloat16, device="cpu")
        self.offsets = [0]
        self._transfer = None

    def append(self, ordinal, x):
        start = self.offsets[-1]
        end = start + len(x)
        if ordinal != len(self.offsets) - 1 or x.ndim != 2 or x.shape[1] != self.latent.shape[1] or not len(x) or end > len(self.latent):
            raise ValueError("invalid Ergo input bank record")
        if x.dtype != torch.bfloat16:
            raise ValueError("Ergo input bank requires native BF16 rows")
        self.latent[start:end].copy_(x)
        self.offsets.append(end)

    def seal(self):
        if self.offsets[-1] != len(self.latent):
            raise ValueError("incomplete Ergo input bank")
        return self

    @classmethod
    def collect(cls, inputs, tokens, width):
        bank = cls(tokens, width)
        for ordinal, x in inputs:
            bank.append(ordinal, x)
        return bank.seal()

    def records(self, device, *, start=0):
        """Views remain valid until the next record; never retain a device view."""
        capacity = max(b - a for a, b in zip(self.offsets, self.offsets[1:]))
        if self._transfer is None:
            self._transfer = RowTransfer(capacity, self.latent.shape[1], device)
        if self._transfer.device != torch.device(device):
            raise ValueError("Ergo record stream device changed")
        for ordinal in range(start, len(self.offsets) - 1):
            first, last = self.offsets[ordinal:ordinal + 2]
            yield ordinal, self._transfer.copy(self.latent[first:last])

    def release_transfer(self):
        self._transfer = None

    def windows(self, capacity, *, start=0):
        """Whole original records in bounded contiguous windows."""
        ordinal = start
        while ordinal < len(self.offsets) - 1:
            first = self.offsets[ordinal]
            end = ordinal + 1
            if self.offsets[end] - first > capacity:
                raise ValueError("Ergo record exceeds replay tile capacity")
            while end < len(self.offsets) - 1 and self.offsets[end + 1] - first <= capacity:
                end += 1
            yield ordinal, end, first, self.offsets[end]
            ordinal = end


class RowTransfer:
    def __init__(self, capacity, width, device, *, chunk_rows=2048):
        self.device = torch.device(device)
        self.rows = torch.empty((capacity, width), dtype=torch.bfloat16, device=device)
        self.host = torch.empty((min(capacity, chunk_rows), width), dtype=torch.bfloat16,
                                device="cpu", pin_memory=self.device.type == "cuda")

    def copy(self, source):
        if len(source) > len(self.rows) or source.dtype != torch.bfloat16:
            raise ValueError("invalid Ergo transfer extent")
        chunk = len(self.host)
        for offset in range(0, len(source), chunk):
            part = source[offset:offset + chunk]
            pinned = self.host[:len(part)]
            pinned.copy_(part)
            # Blocking transfer: the host chunk may be reused immediately.
            self.rows[offset:offset + len(part)].copy_(pinned)
        return self.rows[:len(source)]


class ExpertSource:
    """Read the two contiguous native expert extents exactly once per fit.

    Checkpoint descriptors already verify the full source inventory. Pread
    directly into pinned reusable tensors: no 16-GiB source tensor, mmap
    materialization or transient bytearray of a whole expert pair.
    """

    def __init__(self, family, index):
        checkpoint = family.checkpoint
        self.device = torch.device(family.device)
        self.extents = []
        self.host = []
        self.gpu = []
        self.read_bytes = 0
        self.last = -1
        try:
            for leaf, shape in (("up_proj", (recipe.HIDDEN, 4096)), ("down_proj", (4096, recipe.HIDDEN))):
                key = f"layers.{index}.feed_forward.{leaf}"
                desc = checkpoint.descriptor(key)
                shard = checkpoint.index[key]
                first, last = desc["data_offsets"]
                nbytes = math.prod(shape) * 2
                if (desc["shape"] != [recipe.EXPERTS, *shape] or desc["dtype"] != "BF16"
                        or last - first != recipe.EXPERTS * nbytes):
                    raise ValueError(f"invalid Ergo native expert extent {key}")
                fd = os.open(checkpoint.snapshot / shard, os.O_RDONLY)
                self.extents.append((fd, checkpoint.header_offsets[shard] + first, nbytes))
                self.host.append(torch.empty(shape, dtype=torch.bfloat16, device="cpu",
                                             pin_memory=self.device.type == "cuda"))
                self.gpu.append(torch.empty(shape, dtype=torch.bfloat16, device=self.device))
        except BaseException:
            self.close()
            raise

    def __call__(self, expert):
        if not self.last < expert < recipe.EXPERTS:
            raise ValueError("native experts must be read once, in ascending order")
        for (fd, base, nbytes), host, gpu in zip(self.extents, self.host, self.gpu, strict=True):
            buffer = memoryview(host.view(torch.uint8).numpy()).cast("B")
            start = base + expert * nbytes
            read = 0
            while read < nbytes:
                end = min(read + (16 << 20), nbytes)
                length = os.preadv(fd, [buffer[read:end]], start + read)
                if length <= 0:
                    raise OSError("truncated Ergo native expert")
                read += length
            gpu.copy_(host)
            self.read_bytes += nbytes
        self.last = expert
        return tuple(self.gpu)

    def close(self):
        for fd, _, _ in self.extents:
            os.close(fd)
        self.extents.clear()
        self.host.clear()
        self.gpu.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_core_layer(family, index):
    """The pinned official mixed-dtype mapping, without resident routed weights."""
    if index == 0:
        return family.load_layer(index)
    native_state_entry = importlib.import_module(type(family).__module__).native_state_entry
    with torch.device("meta"):
        layer = family.vendor.ErgoDecoderLayer(family.config, index)
    state = {}
    prefix = f"layers.{index}."
    for key in family.tensors(index):
        name = key.removeprefix(prefix)
        if name in ("feed_forward.up_proj", "feed_forward.down_proj"):
            continue
        target, tensor = native_state_entry(name, family.checkpoint.load(key, native=True))
        state[target] = tensor
    missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"mlp.experts.up_proj", "mlp.experts.down_proj"} or unexpected:
        raise ValueError("Ergo core-only load differs from vendor state inventory")
    if not layer.mlp.experts.up_proj.is_meta or not layer.mlp.experts.down_proj.is_meta:
        raise ValueError("Ergo streamed fit must not allocate native expert matrices")
    # The reference explicitly constructs modules with default FP32. Give the
    # two omitted meta Parameters their checkpoint dtype without materializing
    # either stack. All remaining tensors took their native dtype from state.
    for name in ("up_proj", "down_proj"):
        param = getattr(layer.mlp.experts, name)
        setattr(layer.mlp.experts, name, torch.nn.Parameter(param.to(torch.bfloat16), requires_grad=False))
    return layer.eval()


REPLAY_ROWS = 32768
EXPERT_CHUNK_ROWS = 2048


def replay_owner_bytes(tile_rows=REPLAY_ROWS, chunk_rows=EXPERT_CHUNK_ROWS):
    """Named persistent allocations plus the single mandatory native RMS result."""
    h, i = recipe.HIDDEN, 4096
    return {
        "reconstructed_k4_bf16_layer": 2 * recipe.EXPERTS * h * i * 2,
        "native_slot_tile_fp32": tile_rows * 8 * h * 4,
        "sum_tile_fp32": tile_rows * h * 4,
        "sum_tile_bf16": tile_rows * h * 2,
        "input_transfer_tile_bf16": tile_rows * h * 2,
        "selected_rows_bf16": chunk_rows * h * 2,
        "relu2_rows_bf16": chunk_rows * i * 2,
        "down_rows_bf16": chunk_rows * h * 2,
        "norm_input_fp32": chunk_rows * h * 4,
        # Native torch.nn.functional.rms_norm has no out overload. Preserve
        # the actual pinned operation, charge exactly one bounded result
        # (the previous result is retired before the next chunk).
        "native_rms_result_fp32_peak_transient": chunk_rows * h * 4,
        "weighted_rows_fp32": chunk_rows * h * 4,
        "slot_position_indices": chunk_rows * 2 * 8,
        "slot_coefficients": chunk_rows * 4,
    }


class SlotReplay:
    """Bounded, native-order causal replay of serialized K4 expert matrices.

    All reconstructed matrices belong to this replay phase only. The source
    pair and expert calibration staging are already retired. Native top-k is
    unsorted; slot placement (not expert execution order) determines the
    vendor FP32 sum before the BF16 cast and shared branch addition.
    """

    def __init__(self, experts, stages, names, layer, *, device, tile_rows=REPLAY_ROWS, chunk_rows=EXPERT_CHUNK_ROWS):
        from .experts import GROUP_SIZE, SUFFIXES, decode, module_names
        if len(names) != math.ceil(recipe.EXPERTS / GROUP_SIZE):
            raise ValueError("incomplete Ergo replay expert inventory")
        self.experts = experts
        self.device = torch.device(device)
        self.tile_rows = tile_rows
        self.chunk_rows = chunk_rows
        h, i = recipe.HIDDEN, 4096
        self.owners = replay_owner_bytes(tile_rows, chunk_rows)
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            need = sum(self.owners.values())
            if need > free:
                raise MemoryError(f"Ergo replay needs {need} named resident bytes, device free={free}, total={total}")
        self.up = torch.empty((recipe.EXPERTS, h, i), dtype=torch.bfloat16, device=device)
        self.down = torch.empty((recipe.EXPERTS, i, h), dtype=torch.bfloat16, device=device)
        for start, name in zip(range(0, recipe.EXPERTS, GROUP_SIZE), names, strict=True):
            for e in range(start, min(start + GROUP_SIZE, recipe.EXPERTS)):
                values = stages.read_batch(name, e - start)
                keys = module_names(layer, e)
                if values.keys() != {f"{k}.{s}" for k in keys for s in SUFFIXES}:
                    raise ValueError(f"invalid Ergo replay record {name}/{e}")
                for key, target in zip(keys, (self.up[e], self.down[e]), strict=True):
                    packed = {suffix: values[f"{key}.{suffix}"] for suffix in SUFFIXES}
                    target.copy_(decode(packed, target))
        self.allocate_scratch()

    def allocate_scratch(self):
        h, i = self.up.shape[1:]
        tile_rows, chunk_rows, device = self.tile_rows, self.chunk_rows, self.device
        self.transfer = RowTransfer(tile_rows, h, device)
        self.slots = torch.empty((tile_rows, 8, h), dtype=torch.float32, device=device)
        self.summed = torch.empty((tile_rows, h), dtype=torch.float32, device=device)
        self.output = torch.empty((tile_rows, h), dtype=torch.bfloat16, device=device)
        self.selected = torch.empty((chunk_rows, h), dtype=torch.bfloat16, device=device)
        self.lifted = torch.empty((chunk_rows, i), dtype=torch.bfloat16, device=device)
        self.projected = torch.empty((chunk_rows, h), dtype=torch.bfloat16, device=device)
        self.norm_input = torch.empty((chunk_rows, h), dtype=torch.float32, device=device)
        self.weighted = torch.empty((chunk_rows, h), dtype=torch.float32, device=device)
        self.positions = torch.empty((chunk_rows,), dtype=torch.int64, device=device)
        self.rows = torch.empty_like(self.positions)
        self.coefficients = torch.empty((chunk_rows,), dtype=torch.float32, device=device)
        self.host_coefficients = torch.empty((chunk_rows,), dtype=torch.float32, device="cpu",
                                             pin_memory=self.device.type == "cuda")

    def window(self, inputs, ids, gamma):
        from torch.nn.functional import rms_norm
        if ids.shape != (len(inputs), 8) or gamma.shape != ids.shape:
            raise ValueError("invalid Ergo native slot tile")
        # Each flattened slot is written exactly once; stable argsort groups
        # native slot positions by expert without changing the reduction order.
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.up.shape[0]).tolist()
        if len(counts) != self.up.shape[0]:
            raise ValueError("invalid Ergo expert id in slot tile")
        weights = gamma.flatten()
        slots = self.slots[:len(inputs)].flatten(0, 1)
        offset = 0
        for expert, count in enumerate(counts):
            positions = order[offset:offset + count]
            offset += count
            for part in positions.split(self.chunk_rows):
                n = len(part)
                if not n:
                    continue
                position, rows, coefficients = self.positions[:n], self.rows[:n], self.coefficients[:n]
                position.copy_(part)
                torch.div(position, 8, rounding_mode="floor", out=rows)
                torch.index_select(weights, 0, part, out=self.host_coefficients[:n])
                coefficients.copy_(self.host_coefficients[:n])
                x, lift = self.selected[:n], self.lifted[:n]
                projected, weighted = self.projected[:n], self.weighted[:n]
                torch.index_select(inputs, 0, rows, out=x)
                torch.mm(x, self.up[expert], out=lift)
                # Pinned vendor ReLU squared, in reusable private storage.
                lift.relu_().square_()
                torch.mm(lift, self.down[expert], out=projected)
                norm_input = self.norm_input[:n]
                norm_input.copy_(projected)
                norm = rms_norm(norm_input, (projected.shape[-1],), eps=self.experts.post_expert_norm.eps)
                norm.mul_(self.experts.post_expert_norm.weight[expert])
                projected.copy_(norm)  # vendor normalizes in FP32, then casts BF16
                del norm
                torch.mul(projected, coefficients[:, None], out=weighted)
                slots.index_copy_(0, position, weighted)
        torch.sum(self.slots[:len(inputs)], dim=1, out=self.summed[:len(inputs)])
        self.output[:len(inputs)].copy_(self.summed[:len(inputs)])  # vendor casts before shared add
        return self.output[:len(inputs)]

    def records(self, bank, *, start=0):
        for first, last, begin, end in bank.windows(self.tile_rows, start=start):
            inputs = self.transfer.copy(bank.latent[begin:end])
            routed = self.window(inputs, bank.ids[begin:end], bank.weights[begin:end])
            for ordinal in range(first, last):
                lo, hi = bank.offsets[ordinal] - begin, bank.offsets[ordinal + 1] - begin
                yield ordinal, inputs[lo:hi], routed[lo:hi]
