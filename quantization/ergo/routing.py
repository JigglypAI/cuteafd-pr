"""Native Ergo dispatch and counterfactual rank 9–16 calibration weights."""
from __future__ import annotations

import torch

from hy4_flash.storage import Routes, select_recovery, MINIMUM_EXPERT_ROWS
from .dataflow import InputBank


class ErgoRoutes(Routes):
    candidate_gamma_contract = "ergo-last-ranked-top8-substitution-native-slots-bf16-v1"

    def __init__(self, batches, experts, tokens, *, device="cpu", recover=False):
        if torch.device(device).type != "cpu":
            raise ValueError("Ergo discrete GPU keeps one native host route bank")
        bank = None
        choices = torch.empty((tokens, 8), dtype=torch.int64)
        weights = torch.empty((tokens, 8), dtype=torch.float32)
        neighbors = torch.empty((tokens, 8), dtype=torch.int32) if recover else None
        candidate_weights = torch.empty((tokens, 8), dtype=torch.float32) if recover else None
        for ordinal, batch in batches:
            x, ids, gamma = (batch[k] for k in ("latent", "ids", "gamma"))
            # Legacy callers provide the exact FP32 widening of native BF16
            # input. Never silently round arbitrary FP32 values into the bank.
            if x.dtype == torch.float32:
                native = x.bfloat16()
                if not torch.equal(native.float(), x):
                    raise ValueError("Ergo route bank input is not exactly native BF16")
                x = native
            if (x.dtype != torch.bfloat16 or x.ndim != 2 or ids.shape != (len(x), 8)
                    or gamma.shape != ids.shape or ids.dtype != torch.int64 or gamma.dtype != torch.float32
                    or bool((ids < 0).any()) or bool((ids >= experts).any())
                    or not bool(torch.isfinite(gamma).all()) or not bool(torch.isfinite(x).all())):
                raise ValueError("invalid native Ergo route record")
            if bank is None:
                bank = InputBank(tokens, x.shape[-1])
            first = bank.offsets[-1]
            bank.append(ordinal, x)
            last = bank.offsets[-1]
            choices[first:last].copy_(ids)
            weights[first:last].copy_(gamma)
            if recover:
                near, near_gamma = batch["candidate_ids"], batch["candidate_gamma"]
                if (near.shape != ids.shape or near_gamma.shape != ids.shape or near.dtype != torch.int32
                        or near_gamma.dtype != torch.float32 or bool((near < 0).any())
                        or bool((near >= experts).any()) or bool((near_gamma < 0).any())
                        or not bool(torch.isfinite(near_gamma).all())):
                    raise ValueError("invalid Ergo recovery routes")
                all_ids = torch.cat((ids, near), dim=1).sort(dim=1).values
                if bool((all_ids[:, :-1] == all_ids[:, 1:]).any()):
                    raise ValueError("duplicate Ergo native or candidate route")
                neighbors[first:last].copy_(near)
                candidate_weights[first:last].copy_(near_gamma)
        if bank is None:
            raise ValueError("empty Ergo route bank")
        bank.seal()
        self.bank = bank
        self.latent, self.offsets = bank.latent, bank.offsets
        self.ids, self.weights = choices, weights  # native slot order, needed for exact causal replay
        self.top_k = 8
        flat = choices.flatten()
        counts = torch.bincount(flat, minlength=experts)
        self.bounds = [0] + counts.cumsum(0).tolist()
        self.recovery = select_recovery(neighbors, candidate_weights, counts, 9, MINIMUM_EXPERT_ROWS) if recover else None
        order = torch.argsort(flat, stable=True)
        self.rows = order.div(8, rounding_mode="floor")
        self.gamma = weights.flatten()[order]
        sorted_ids = flat[order]
        if bool(((self.rows[1:] == self.rows[:-1]) & (sorted_ids[1:] == sorted_ids[:-1])).any()):
            raise ValueError("Ergo router assigned the same expert twice for a token")

    @classmethod
    def from_bank(cls, bank, choices, weights, experts, *, neighbors=None, candidate_weights=None):
        """Build an ErgoRoutes view directly over an already-sealed host InputBank."""
        tokens = len(bank.latent)
        if (bank.latent.device.type != "cpu" or bank.latent.dtype != torch.bfloat16
                or bank.offsets[-1] != tokens):
            raise ValueError("ErgoRoutes.from_bank requires a sealed host BF16 InputBank")
        if (choices.shape != (tokens, 8) or weights.shape != (tokens, 8)
                or choices.dtype != torch.int64 or weights.dtype != torch.float32
                or bool((choices < 0).any()) or bool((choices >= experts).any())
                or not bool(torch.isfinite(weights).all())):
            raise ValueError("invalid native Ergo route record")
        recover = neighbors is not None
        if recover:
            if (candidate_weights is None or neighbors.shape != choices.shape
                    or candidate_weights.shape != choices.shape
                    or neighbors.dtype != torch.int32 or candidate_weights.dtype != torch.float32
                    or bool((neighbors < 0).any()) or bool((neighbors >= experts).any())
                    or bool((candidate_weights < 0).any())
                    or not bool(torch.isfinite(candidate_weights).all())):
                raise ValueError("invalid Ergo recovery routes")
            all_ids = torch.cat((choices, neighbors), dim=1).sort(dim=1).values
            if bool((all_ids[:, :-1] == all_ids[:, 1:]).any()):
                raise ValueError("duplicate Ergo native or candidate route")
        obj = cls.__new__(cls)
        obj.bank = bank
        obj.latent, obj.offsets = bank.latent, bank.offsets
        obj.ids, obj.weights = choices, weights
        obj.top_k = 8
        flat = choices.flatten()
        counts = torch.bincount(flat, minlength=experts)
        obj.bounds = [0] + counts.cumsum(0).tolist()
        obj.recovery = select_recovery(neighbors, candidate_weights, counts, 9, MINIMUM_EXPERT_ROWS) if recover else None
        order = torch.argsort(flat, stable=True)
        obj.rows = order.div(8, rounding_mode="floor")
        obj.gamma = weights.flatten()[order]
        sorted_ids = flat[order]
        if bool(((obj.rows[1:] == obj.rows[:-1]) & (sorted_ids[1:] == sorted_ids[:-1])).any()):
            raise ValueError("Ergo router assigned the same expert twice for a token")
        return obj

    def records(self, device, *, start=0):
        yield from self.bank.records(device, start=start)

    def release_transfer(self):
        self.bank.release_transfer()

    def windows(self, capacity, *, start=0):
        yield from self.bank.windows(capacity, start=start)



def candidates(gate, logits, ids, branch_dtype):
    """Replace the lowest-ranked native route in place, preserving native sum order."""
    scores = logits.sigmoid()
    ranking = scores + gate.e_score_correction_bias
    weakest = ranking.gather(1, ids).argsort(dim=1, descending=True, stable=True)[:, -1:]
    near = ranking.scatter_(1, ids, -torch.inf).topk(gate.top_k, dim=1, sorted=True).indices
    probabilities = scores.gather(1, near)
    native = scores.gather(1, ids)
    hypothetical = native[:, None, :].expand(-1, gate.top_k, -1).clone()
    hypothetical.scatter_(2, weakest[:, None, :].expand(-1, gate.top_k, -1), probabilities[:, :, None])
    gamma = probabilities / (hypothetical.sum(-1) + 1e-20) * gate.routed_scaling_factor
    return near.to(torch.int32), gamma.to(branch_dtype).float()


def collect_routes(mlp, inputs, tokens, *, calibration):
    # Shape metadata remains available on the meta expert Parameters.
    experts, hidden, _ = mlp.experts.up_proj.shape
    if mlp.gate.top_k != 8:
        raise ValueError("Ergo expert recovery requires native top-8 dispatch")

    def records():
        used = 0
        for expected, (ordinal, x) in enumerate(inputs):
            if (ordinal != expected or x.ndim != 2 or x.shape[1] != hidden or not len(x)
                    or x.dtype != torch.bfloat16 or used + len(x) > tokens):
                raise ValueError("invalid Ergo expert input, token count or corpus order")
            used += len(x)
            logits, gamma, ids = mlp.gate(x)
            if logits.dtype != torch.float32 or ids.shape != (len(x), mlp.gate.top_k):
                raise ValueError("invalid native Ergo routing outputs")
            if not (torch.isfinite(logits).all() & torch.isfinite(x).all()).item():
                raise ValueError("nonfinite Ergo expert input or router logits")
            batch = dict(latent=x, ids=ids.cpu(), gamma=gamma.cpu())
            if calibration:
                near, weights = candidates(mlp.gate, logits, ids, x.dtype)
                batch.update(candidate_ids=near.cpu(), candidate_gamma=weights.cpu())
            yield ordinal, batch

    return ErgoRoutes(records(), experts, tokens, device="cpu", recover=calibration)
