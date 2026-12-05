"""Bounded CPU checks on real pinned Ergo source extents and native slot arithmetic."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import recipe, routing
from ergo.dataflow import ExpertSource, InputBank, SlotReplay, replay_owner_bytes
from ergo.production_core import ProjectionGate
from ergo.norm_objective import RMSWorkspace, normalized_output, inverse_rms
from kimi_k3.uniform_k2.storage import read_header


class OwnerLedger(unittest.TestCase):
    def test_replay_is_bounded_and_disjoint_from_source_fit(self):
        owners = replay_owner_bytes()
        self.assertEqual(owners["reconstructed_k4_bf16_layer"], 32 << 30)
        self.assertEqual(owners["native_slot_tile_fp32"], 8 << 30)
        self.assertLess(sum(owners.values()), 44 << 30)
        self.assertNotIn("native_source_layer", owners)
        self.assertNotIn("full_corpus_unsummed", owners)


@unittest.skipUnless(os.environ.get("ERGO_EXPERT_TEST_SOURCE"), "requires pinned Ergo source")
class NativeDataflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["ERGO_EXPERT_TEST_SOURCE"])
        if cls.root.name != recipe.SOURCE_REVISION:
            raise ValueError("expected pinned Ergo source revision")
        cls.index = json.loads((cls.root / "model.safetensors.index.json").read_bytes())["weight_map"]
        cls.cfg = json.loads((cls.root / "config.json").read_bytes())
        cls.headers = {}
        cls.header_offsets = {}

    @classmethod
    def descriptor(cls, name):
        shard = cls.index[name]
        if shard not in cls.headers:
            cls.headers[shard], cls.header_offsets[shard] = read_header(cls.root / shard)
        return cls.headers[shard][name]

    @classmethod
    def span(cls, name, start, count, dtype):
        desc = cls.descriptor(name)
        shard = cls.index[name]
        begin, end = desc["data_offsets"]
        size = dtype.itemsize
        if (start + count) * size > end - begin:
            raise ValueError("source span exceeds tensor extent")
        with (cls.root / shard).open("rb") as stream:
            stream.seek(cls.header_offsets[shard] + begin + start * size)
            raw = stream.read(count * size)
        if len(raw) != count * size:
            raise ValueError("truncated real Ergo span")
        return torch.frombuffer(bytearray(raw), dtype=dtype)

    @torch.inference_mode()
    def test_reusable_exact_native_pair_source_extent(self):
        checkpoint = SimpleNamespace(index=self.index, snapshot=self.root, descriptor=self.descriptor,
                                     header_offsets=self.header_offsets)
        family = SimpleNamespace(checkpoint=checkpoint, device=torch.device("cpu"))
        with ExpertSource(family, 1) as reader:
            up, down = reader(121)
            for name, matrix in (("up_proj", up), ("down_proj", down)):
                key = "layers.1.feed_forward." + name
                width = matrix.numel()
                expected = self.span(key, 121 * width, 128, torch.bfloat16)
                tail = self.span(key, 122 * width - 128, 128, torch.bfloat16)
                self.assertTrue(torch.equal(matrix.flatten()[:128], expected))
                self.assertTrue(torch.equal(matrix.flatten()[-128:], tail))
            self.assertEqual(reader.read_bytes, 128 << 20)
            with self.assertRaisesRegex(ValueError, "once"):
                reader(121)

    @torch.inference_mode()
    def test_shared_projection_reuses_native_gemm_and_rms_workspace(self):
        h = 32
        x = torch.stack([self.span("tok_embeddings.weight", self.cfg[token] * recipe.HIDDEN,
                                   h, torch.float32).bfloat16() for token in ("bos_token_id", "eos_token_id")])
        prefix = "layers.1.feed_forward."
        # Source shared down is input-major; use the real bounded transpose.
        matrix = self.span(prefix + "shared_down_proj", 0, h * recipe.HIDDEN,
                           torch.bfloat16).reshape(h, recipe.HIDDEN)[:, :h].T.contiguous()
        scale = self.span(prefix + "shared_expert_output_norm.scale", 0, h, torch.float32)
        norm = SimpleNamespace(weight=scale, eps=self.cfg["rms_norm_eps"])
        candidate = matrix.clone()
        candidate[0].neg_()  # deterministic perturbation of actual source weights, not a quality result
        ref = torch.nn.functional.linear(x, matrix)
        quant = torch.nn.functional.linear(x, candidate)

        def nmse(a, b):
            a, b = a.float(), b.float()
            return (a - b).square().sum(dtype=torch.float64).item() / b.square().sum(dtype=torch.float64).item()

        raw = nmse(quant, ref)
        post = nmse(normalized_output(quant, scale, norm.eps), normalized_output(ref, scale, norm.eps))
        gate = ProjectionGate(matrix, down_norm=norm)
        owners = (gate.expected.data_ptr(), gate.actual.data_ptr(), gate.scratch.data_ptr(), gate.rms.work.data_ptr())
        self.assertEqual(gate.evaluate(x, matrix, candidate, False, norm), [post, raw])
        self.assertEqual(gate.evaluate(x, matrix, matrix, False, norm), [0, 0])
        self.assertEqual(owners, (gate.expected.data_ptr(), gate.actual.data_ptr(),
                                  gate.scratch.data_ptr(), gate.rms.work.data_ptr()))
        self.assertEqual(ProjectionGate(matrix).evaluate(x, matrix, candidate, False), [raw])
        rms = RMSWorkspace(len(x), h, x.device)
        self.assertTrue(torch.equal(rms.inverse(ref, norm.eps), inverse_rms(ref, norm.eps)))
        self.assertTrue(torch.equal(rms.normalize_(ref.clone(), scale, norm.eps),
                                    normalized_output(ref, scale, norm.eps)))

    @torch.inference_mode()
    def test_native_bf16_bank_and_unsorted_slot_reduction(self):
        # Real source partial matrices and learned norms, not a synthetic
        # calibration/reference fixture. The bounded 32-wide test isolates the
        # native slot order and transfer contract, not model fidelity.
        h = intermediate = 32
        x = torch.stack([self.span("tok_embeddings.weight", self.cfg[token] * recipe.HIDDEN,
                                   h, torch.float32).bfloat16() for token in ("bos_token_id", "eos_token_id")])
        prefix = "layers.1.feed_forward."
        kernel = self.span(prefix + "gate_kernel", 0, h * recipe.EXPERTS, torch.bfloat16).reshape(h, recipe.EXPERTS)
        bias = self.span(prefix + "router_bias", 0, recipe.EXPERTS, torch.float32)
        scores = (x.float() @ kernel.float()).sigmoid()
        ids = (scores + bias).topk(8, sorted=False).indices
        scores = scores.gather(1, ids)
        weights = (scores / (scores.sum(-1, keepdim=True) + 1e-20) *
                   self.cfg["moe_routed_scaling_factor"]).bfloat16().float()
        bank = routing.ErgoRoutes([(0, dict(latent=x[:1], ids=ids[:1], gamma=weights[:1])),
                                   (1, dict(latent=x[1:], ids=ids[1:], gamma=weights[1:]))],
                                  recipe.EXPERTS, len(x))
        self.assertEqual(bank.latent.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(bank.latent, x))
        self.assertTrue(torch.equal(bank.ids, ids))
        self.assertTrue(torch.equal(bank.weights, weights))
        self.assertEqual(list(bank.windows(2)), [(0, 2, 0, 2)])
        rows = [y.clone() for _, y in bank.records("cpu")]
        self.assertTrue(torch.equal(torch.cat(rows), x))
        bank.release_transfer()

        replay = SlotReplay.__new__(SlotReplay)
        replay.device = torch.device("cpu")
        replay.tile_rows, replay.chunk_rows = 2, 1  # exercise actual short/tail chunks
        replay.up = torch.empty((recipe.EXPERTS, h, intermediate), dtype=torch.bfloat16)
        replay.down = torch.empty((recipe.EXPERTS, intermediate, h), dtype=torch.bfloat16)
        norm = torch.empty((recipe.EXPERTS, h), dtype=torch.float32)
        for expert in ids.unique().tolist():
            up_start = expert * recipe.HIDDEN * 4096
            down_start = expert * 4096 * recipe.HIDDEN
            replay.up[expert].copy_(self.span(prefix+"up_proj", up_start, h*4096,
                                            torch.bfloat16).reshape(h, 4096)[:, :intermediate])
            replay.down[expert].copy_(self.span(prefix+"down_proj", down_start, intermediate*recipe.HIDDEN,
                                              torch.bfloat16).reshape(intermediate, recipe.HIDDEN)[:, :h])
            norm[expert].copy_(self.span(prefix+"expert_output_norm.scale", expert*recipe.HIDDEN, h, torch.float32))
        eps = self.cfg["rms_norm_eps"]
        replay.experts = SimpleNamespace(post_expert_norm=SimpleNamespace(weight=norm, eps=eps))
        replay.allocate_scratch()
        # Direct pinned vendor expression for each native slot in original order.
        slot_outputs = torch.stack([
            torch.stack([(torch.nn.functional.rms_norm(
                (torch.relu(x[t:t+1] @ replay.up[e]).square() @ replay.down[e]).float(),
                (h,), eps=eps) * norm[e]).bfloat16().squeeze(0) for e in ids[t].tolist()])
            for t in range(len(x))
        ])
        expected = (slot_outputs * weights.unsqueeze(-1)).sum(1).bfloat16()
        actual = replay.window(x, ids, weights)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
