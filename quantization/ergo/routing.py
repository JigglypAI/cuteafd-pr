"""Native Ergo dispatch and counterfactual rank 9–16 calibration weights."""
from __future__ import annotations

import torch

from hy4_flash.storage import Routes


class ErgoRoutes(Routes):
    candidate_gamma_contract = "ergo-last-ranked-top8-substitution-native-slots-bf16-v1"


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
            batch = dict(latent=x.to(device="cpu", dtype=torch.float32), ids=ids.cpu(), gamma=gamma.cpu())
            if calibration:
                near, weights = candidates(mlp.gate, logits, ids, x.dtype)
                batch.update(candidate_ids=near.cpu(), candidate_gamma=weights.cpu())
            yield ordinal, batch

    return ErgoRoutes(records(), experts, tokens, device="cpu", recover=calibration)
