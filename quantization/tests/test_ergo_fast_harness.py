"""Unit and opt-in CUDA parity tests for the fast Ergo #192 quantization harness."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import dataflow, experts, forward, hessian, recipe, routing
from hy4_flash.storage import Stages
from test_hy4_mc_export import packed as make_packed


@pytest.fixture
def operands():
    path = Path(__file__).resolve().parents[2] / "native/tests/fixtures/fp8_load_quant.bin"
    with path.open("rb") as stream:
        magic, cases, layout, _rule, rows, cols = struct.unpack("<4s5I", stream.read(24))
        assert magic == b"LQF1" and cases and (layout, rows, cols) == (0, 256, 384)
        data = torch.frombuffer(bytearray(stream.read(2 * rows * cols)), dtype=torch.bfloat16).reshape(rows, cols)
    return (data[:128, 128:256].float() * 1024).bfloat16().contiguous()


def _packed_tensors(name, native):
    inputs, outputs = native.shape
    geometry = dict(in_features=inputs, out_features=outputs, stored_out_features=outputs, codebook="mul1")
    return make_packed(name, geometry, 4)


def test_fast_hessian_matches_fp64_oracle_and_reuses_workspace(operands):
    # Irregular stream chunks across BF16 and FP32 inputs.
    x = torch.cat([operands, operands * 0.5, -operands * 0.25], dim=0)  # 384 x 128
    h_fp64 = x.double().T @ x.double()
    fp64_norm = h_fp64.norm().item()

    ws = hessian.FastHessianAccumulator.allocate_workspace(128, "cpu", block_rows=128)
    acc1 = hessian.FastHessianAccumulator(128, "cpu", block_rows=128, workspace=ws)
    for size in (13, 19, 100, 128, 7, 117):
        start = acc1.count
        acc1.add(x[start:start + size])
    assert acc1.count == len(x)
    h_128 = acc1.snapshot()
    assert (h_128.double() - h_fp64).norm().item() / fp64_norm < 1e-6

    # Reuse the exact same workspace for a distinct matrix (verifies zero_ reset).
    acc2 = hessian.FastHessianAccumulator(128, "cpu", block_rows=128, workspace=ws)
    acc2.add(operands)
    h_small = acc2.snapshot()
    expected_small = (operands.float().T @ operands.float())
    assert torch.equal(h_small, expected_small)

    # Larger block_rows=256 also matches FP64 oracle tightly.
    acc_big = hessian.FastHessianAccumulator(128, "cpu", block_rows=256)
    acc_big.add(x)
    h_big = acc_big.snapshot()
    assert (h_big.double() - h_fp64).norm().item() / fp64_norm < 1e-6

    # Fail closed on NaN/Inf and poison accumulator against reuse.
    bad = operands.float().clone()
    bad[0, 0] = float("nan")
    acc_bad = hessian.FastHessianAccumulator(128, "cpu", block_rows=128)
    acc_bad.add(bad)
    with pytest.raises(ValueError, match="nonempty and finite"):
        acc_bad.snapshot()
    with pytest.raises(RuntimeError, match="cannot reuse"):
        acc_bad.add(operands)


def test_ergo_routes_from_bank_zero_copy_and_matches_constructor(operands):
    x = operands[:16, :32].contiguous()
    # Build deterministic valid top-8 native and candidate ids without duplicates.
    base_ids = torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(16, 16)
    shifts = torch.arange(16, dtype=torch.int64).unsqueeze(1)
    all_ids = (base_ids + shifts) % 32
    ids = all_ids[:, :8].contiguous()
    near = all_ids[:, 8:].to(torch.int32).contiguous()
    gamma = torch.full((16, 8), 0.125, dtype=torch.float32)
    near_gamma = torch.full((16, 8), 0.0625, dtype=torch.float32)

    batches = [
        (0, dict(latent=x[:7], ids=ids[:7], gamma=gamma[:7], candidate_ids=near[:7], candidate_gamma=near_gamma[:7])),
        (1, dict(latent=x[7:], ids=ids[7:], gamma=gamma[7:], candidate_ids=near[7:], candidate_gamma=near_gamma[7:])),
    ]
    ref = routing.ErgoRoutes(batches, 32, 16, recover=True)

    bank = dataflow.InputBank(16, 32)
    bank.append(0, x[:7])
    bank.append(1, x[7:])
    bank.seal()
    zero_copy = routing.ErgoRoutes.from_bank(bank, ids, gamma, 32, neighbors=near, candidate_weights=near_gamma)

    assert zero_copy.latent.data_ptr() == bank.latent.data_ptr()
    assert zero_copy.bounds == ref.bounds
    assert torch.equal(zero_copy.rows, ref.rows)
    assert torch.equal(zero_copy.gamma, ref.gamma)
    for e in range(32):
        r0, g0, ev0 = ref.calibration(e)
        r1, g1, ev1 = zero_copy.calibration(e)
        assert torch.equal(r0, r1) and torch.equal(g0, g1) and ev0 == ev1


def test_residual_spill_and_async_stage_io_roundtrip_and_fail_closed(operands, tmp_path):
    x = operands[:20, :32].float().contiguous()
    offsets = {"calibration": [0, 5, 13], "heldout": [13, 17, 20]}
    spill_dir = tmp_path / "spill"
    spill = dataflow.ResidualSpill(spill_dir, x, offsets, chunk_rows=6)
    spill.wait()
    assert spill.is_done()

    cal_recs = list(spill.records("calibration", "cpu"))
    assert [i for i, _ in cal_recs] == [0, 1]
    assert torch.equal(cal_recs[0][1], x[0:5].unsqueeze(0))
    assert torch.equal(cal_recs[1][1], x[5:13].unsqueeze(0))

    held_tail = list(spill.records("heldout", "cpu", start=1))
    assert len(held_tail) == 1 and held_tail[0][0] == 1
    assert torch.equal(held_tail[0][1], x[17:20].unsqueeze(0))

    spill.cleanup()
    assert not spill_dir.exists()

    # async_write_activations + prefetch_stage_records round-trip.
    stages = Stages(tmp_path / "stages", "io-test")
    recs = [x[0:5].unsqueeze(0), x[5:13].unsqueeze(0), x[13:20].unsqueeze(0)]
    dataflow.async_write_activations(
        stages, "boundary-000-calibration",
        lambda first: ((i, recs[i]) for i in range(first, len(recs))),
        len(recs), segment_bytes=4096, segment_batches=2,
    )
    loaded = list(dataflow.prefetch_stage_records(stages, "boundary-000-calibration", "cpu"))
    assert len(loaded) == 3
    for i, tensor in loaded:
        assert torch.equal(tensor, recs[i])

    # Fail-closed on non-finite activation.
    bad = recs[0].clone()
    bad[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        dataflow.async_write_activations(
            stages, "boundary-bad",
            lambda first: ((0, bad),),
            1, segment_bytes=4096,
        )
    assert stages.load("boundary-bad") is None


def test_multithread_fit_experts_determinism_fail_closed_and_spill_gate(operands, tmp_path, monkeypatch):
    native = torch.cat((operands, operands.T), dim=1)
    count = experts.GROUP_SIZE * 2 + 1  # 17 experts -> 3 groups (8, 8, 1)
    up = native.repeat(count, 1, 1)
    mlp = SimpleNamespace(experts=SimpleNamespace(
        up_proj=up, down_proj=up.transpose(1, 2).contiguous(),
        post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12),
    ))

    def make_encode(fail_on=None, slow_on=None):
        def encode(expert, names):
            if slow_on and expert in slow_on:
                time.sleep(0.05)
            if fail_on and expert in fail_on:
                raise ValueError(f"synthetic gate failure on expert {expert}")
            matrices = [mlp.experts.up_proj[expert], mlp.experts.down_proj[expert]]
            values, metrics = {}, []
            for name, matrix in zip(names, matrices, strict=True):
                values.update(_packed_tensors(name, matrix))
                metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002 + expert * 1e-5))
            return values, metrics
        return encode

    # 1. Determinism: workers=3 + async_commit=True matches workers=1 + async_commit=False identically.
    fitter = Mock()
    fitter.return_value.encode.side_effect = make_encode()
    monkeypatch.setattr(experts, "ExpertFit", fitter)

    serial_groups, parallel_groups = [], []
    stages_serial = Stages(tmp_path / "serial", "det-test")
    stages_parallel = Stages(tmp_path / "parallel", "det-test")
    src = lambda e: (mlp.experts.up_proj[e], mlp.experts.down_proj[e])

    s_names = experts.fit_experts(1, mlp, None, None, stages_serial, lambda *a: serial_groups.append(a),
                                  expert_source=src, workers=1, async_commit=False)
    gate = threading.Event()
    def release_gate():
        time.sleep(0.02)
        gate.set()
    t_gate = threading.Thread(target=release_gate, daemon=True)
    t_gate.start()
    p_names = experts.fit_experts(1, mlp, None, None, stages_parallel, lambda *a: parallel_groups.append(a),
                                  expert_source=src, workers=3, async_commit=True, spill_gate=gate)
    t_gate.join()

    assert s_names == p_names == ["ergo-l01-experts-000", "ergo-l01-experts-008", "ergo-l01-experts-016"]
    assert [(g[1], g[2], g[4]) for g in serial_groups] == [(g[1], g[2], g[4]) for g in parallel_groups]
    for stage in s_names:
        ms = stages_serial.load(stage)
        mp = stages_parallel.load(stage)
        assert ms["metadata"]["metrics"] == mp["metadata"]["metrics"]
        for i in range(len(ms["entries"])):
            bs = stages_serial.read_batch(stage, i)
            bp = stages_parallel.read_batch(stage, i)
            assert bs.keys() == bp.keys()
            assert all(torch.equal(bs[k], bp[k]) for k in bs)

    # 2. Fail-closed on expert gate error: lowest failing expert (9) is reported even if 11 fails faster!
    fitter.return_value.encode.side_effect = make_encode(fail_on={9, 11}, slow_on={9})
    stages_fail = Stages(tmp_path / "fail-expert", "fail-test")
    committed = []
    with pytest.raises(ValueError, match="synthetic gate failure on expert 9"):
        experts.fit_experts(1, mlp, None, None, stages_fail, lambda *a: committed.append(a[1:3]),
                            expert_source=src, workers=3, async_commit=True)
    assert stages_fail.load("ergo-l01-experts-000") is not None
    assert stages_fail.load("ergo-l01-experts-008") is None
    assert stages_fail.load("ergo-l01-experts-016") is None

    # 3. Fail-closed on async transfer error inside GroupCommitter!
    fitter.return_value.encode.side_effect = make_encode()
    stages_tx = Stages(tmp_path / "fail-tx", "tx-test")
    def fail_transfer(layer, start, stop, refs, metrics):
        if start == 0:
            raise ConnectionError("simulated SSH receiver failure on group 0")
    with pytest.raises(ConnectionError, match="simulated SSH receiver failure on group 0"):
        experts.fit_experts(1, mlp, None, None, stages_tx, fail_transfer,
                            expert_source=src, workers=3, async_commit=True)
    assert stages_tx.load("ergo-l01-experts-016") is None


def test_attention_context_validation():
    with pytest.raises(ValueError, match="unsupported Ergo attention implementation"):
        forward.AttentionContext(SimpleNamespace(), 1, 16, attn_impl="invalid")


def test_pinned_slot_workers_reuse_identical_os_threads():
    from ergo import production_core as pcore
    t0_a = pcore.wait_slot(pcore.run_on_slot(0, threading.get_ident))
    t1_a = pcore.wait_slot(pcore.run_on_slot(1, threading.get_ident))
    t0_b = pcore.wait_slot(pcore.run_on_slot(0, threading.get_ident))
    t1_b = pcore.wait_slot(pcore.run_on_slot(1, threading.get_ident))
    assert t0_a == t0_b and t1_a == t1_b and t0_a != t1_a


@pytest.mark.skipif(
    os.environ.get("ERGO_EXPERT_TEST_CUDA") != "1" or not os.environ.get("ERGO_EXPERT_TEST_SOURCE"),
    reason="requires pinned CUDA EXL3 extension and Ergo source",
)
@torch.inference_mode()
def test_cuda_attention_context_and_slot_replay_bitwise_parity():
    source = Path(os.environ["ERGO_EXPERT_TEST_SOURCE"])
    reference = Path(os.environ["ERGO_EXPERT_TEST_REFERENCE"])
    family = forward.load_family(reference, source, "cuda:0")
    tokens = list(range(10, 10 + 600))  # crosses 512-token sliding window
    hidden = family.embed(tokens)
    family.release_outer()
    for layer_idx in (1, 3):
        module = dataflow.load_core_layer(family, layer_idx)
        expected = forward.output_projection_input(family, module, layer_idx, hidden)
        ctx_eager = forward.AttentionContext(family, layer_idx, 1024, attn_impl="eager")
        actual_eager = ctx_eager.pre_o(module, hidden)
        assert torch.equal(actual_eager, expected), f"Layer {layer_idx} AttentionContext(eager) diverged"
        ctx_sdpa = forward.AttentionContext(family, layer_idx, 1024, attn_impl="sdpa")
        actual_sdpa = ctx_sdpa.pre_o(module, hidden)
        cos = torch.nn.functional.cosine_similarity(actual_sdpa.float().flatten(), expected.float().flatten(), dim=0).item()
        assert cos >= 0.9999, f"Layer {layer_idx} SDPA cosine too low: {cos}"
        family.release_layer(module)
        del module
