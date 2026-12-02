"""CPU contracts for Ergo K4 routing and held-out gates on bounded source slices."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import experts, recipe, routing
from hy4_flash.storage import HostExpertStaging
from kimi_k3.uniform_k2.storage import read_header


class ExpertInventory(unittest.TestCase):
    def test_per_expert_geometry_and_group_inventory(self):
        roles = recipe.tensor_roles()
        for layer in range(1, recipe.LAYERS):
            expected = [roles[f"layers.{layer}.feed_forward.{key}"] for key in ("up_proj", "down_proj")]
            self.assertEqual([r.shape for r in expected], [(256, 8192, 4096), (256, 4096, 8192)])
            self.assertTrue(all(r.input_major and r.role == "routed" for r in expected))
            names = [name for e in range(recipe.EXPERTS) for name in experts.module_names(layer, e)]
            self.assertEqual(len(set(names)), 512)
            self.assertEqual(names[-1], f"layers.{layer}.feed_forward.experts.255.down_proj")


@unittest.skipUnless(os.environ.get("ERGO_EXPERT_TEST_SOURCE"), "requires pinned Ergo source")
class SourceRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["ERGO_EXPERT_TEST_SOURCE"])
        if root.name != recipe.SOURCE_REVISION:
            raise ValueError("expected pinned Ergo revision")
        paths = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        config = json.loads((root / "config.json").read_bytes())

        def read_span(key, start, count, dtype):
            path = root / paths[key]
            header, base = read_header(path)
            size = dtype.itemsize
            lo, hi = header[key]["data_offsets"]
            if (start + count) * size > hi - lo:
                raise ValueError("source slice exceeds tensor extent")
            with path.open("rb") as f:
                f.seek(base + lo + start * size)
                raw = f.read(count * size)
            if len(raw) != count * size:
                raise ValueError("truncated source slice")
            return torch.frombuffer(bytearray(raw), dtype=dtype)

        # Real source values for a bounded arithmetic check. These partial
        # rows are independent of production calibration and held-out quality.
        width, n = 32, recipe.EXPERTS
        cls.inputs = torch.stack([read_span("tok_embeddings.weight", row * recipe.HIDDEN, width, torch.float32)
                                  for row in (config["bos_token_id"], config["eos_token_id"])]).bfloat16()
        prefix = "layers.1.feed_forward."
        cls.kernel = read_span(prefix + "gate_kernel", 0, width * n, torch.bfloat16).reshape(width, n)
        cls.gate = SimpleNamespace(top_k=config["num_experts_per_tok"],
                                   e_score_correction_bias=read_span(prefix + "router_bias", 0, n, torch.float32),
                                   routed_scaling_factor=config["moe_routed_scaling_factor"])

    @torch.inference_mode()
    def test_candidates_and_rank_major_identity_recovery(self):
        x, gate = self.inputs, self.gate
        logits = x.float() @ self.kernel.float()
        scores = logits.sigmoid()
        target = scores + gate.e_score_correction_bias
        ids = target.topk(gate.top_k, sorted=False).indices
        prob = scores.gather(1, ids)
        gamma = (prob / (prob.sum(-1, keepdim=True) + 1e-20) * gate.routed_scaling_factor).bfloat16().float()
        near, near_gamma = routing.candidates(gate, logits, ids, x.dtype)
        for row in range(len(x)):
            slot = target[row, ids[row]].argsort(descending=True, stable=True)[-1]
            self.assertTrue(set(ids[row].tolist()).isdisjoint(near[row].tolist()))
            expected_scores = target[row].clone()
            expected_scores[ids[row]] = -torch.inf
            self.assertTrue(torch.equal(near[row], expected_scores.topk(8).indices))
            for rank, alternative in enumerate(near[row]):
                selected = ids[row].clone()
                selected[slot] = alternative
                proposed = scores[row, selected]
                weight = (proposed / (proposed.sum() + 1e-20) * gate.routed_scaling_factor).bfloat16().float()
                self.assertEqual(near_gamma[row, rank], weight[slot])
        routes = routing.ErgoRoutes([(0, dict(latent=x.float(), ids=ids, gamma=gamma, candidate_ids=near,
                                               candidate_gamma=near_gamma))], recipe.EXPERTS, len(x), recover=True)
        for expert in range(recipe.EXPERTS):
            rows, weights, evidence = routes.calibration(expert)
            naturals = [(i, gamma[i, j]) for i, j in (ids == expert).nonzero().tolist()]
            extras = [(i, near_gamma[i, j]) for j, i in (near.T == expert).nonzero().tolist()]
            observations = naturals + extras
            self.assertEqual(rows.tolist(), [i for i, _ in observations])
            self.assertEqual(weights.tolist(), [w.item() for _, w in observations])
            self.assertEqual(evidence["effective_rows"], 1024)
            acc = experts.numerical.covariance_accumulator(x.shape[1], "cpu")
            cov = x[rows].float()
            if len(cov):
                acc.add(cov)
            recovered = experts.recovered_covariance(acc, evidence)
            self.assertTrue(torch.equal(recovered["H"], cov.T @ cov + (1024 - len(rows)) * torch.eye(x.shape[1])))

    def test_heldout_gate_checks_native_orientation_and_selection(self):
        x, up = self.inputs, self.kernel
        # Exercise the gate with real operands whose intermediate/output widths differ.
        down = up.T.contiguous()
        fit = experts.ExpertFit.__new__(experts.ExpertFit)
        fit.experts = SimpleNamespace(act_fn=lambda y: torch.relu(y).square())
        fit.held_bank = HostExpertStaging(x.float(), "cpu", 1, x.shape[1] * 4)
        fit.gains = torch.empty((1, 1))
        fit.energy = torch.empty((2, 2), dtype=torch.float64)
        for natural in (False, True):
            rows = torch.arange(len(x)) if natural else torch.empty(0, dtype=torch.long)
            fit.held = SimpleNamespace(latent=x.float(), expert=lambda _: (rows, torch.ones(len(rows))))
            metrics = [dict(module="up_proj"), dict(module="down_proj")]
            fit.score(0, (up, down), (up, down), metrics)
            self.assertEqual([m["heldout_nmse"] for m in metrics], [0, 0])
            self.assertEqual([m["heldout_natural_rows"] for m in metrics], [len(rows)] * 2)
            with self.assertRaisesRegex(ValueError, "^Ergo K4 held-out gate failed for down_proj: error="):
                fit.score(0, (up, down), (up, -down), metrics)


if __name__ == "__main__":
    unittest.main()
