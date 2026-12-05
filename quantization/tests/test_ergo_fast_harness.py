"""Unit and opt-in CUDA parity tests for the fast Ergo #192 quantization harness."""
from __future__ import annotations

import contextlib
import errno
import gc
import os
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import dataflow, experts, forward, hessian, production_core, recipe, routing, run as ergo_run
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


def _run_with_timeout(fn, timeout=5.0):
    result = []
    error = []

    def target():
        try:
            result.append(fn())
        except BaseException as exc:
            error.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    assert not thread.is_alive(), f"operation hung for >{timeout:.1f}s (deadlock regression)"
    if error:
        raise error[0]
    return result[0] if result else None


def test_pinned_slot_worker_releases_closures_args_and_layer_owners_immediately(operands, tmp_path):
    class _TrackedOwner:
        def __init__(self, payload):
            self.payload = payload

    # 1. Normal completion on an idle persistent worker slot must not retain closure, args, or result.
    def submit_and_drop_normal(slot):
        captured = _TrackedOwner(torch.empty((64, 64), dtype=torch.bfloat16))
        arg_obj = _TrackedOwner(torch.empty((32, 32), dtype=torch.bfloat16))
        cap_ref = weakref.ref(captured)
        arg_ref = weakref.ref(arg_obj)

        def task(x):
            return _TrackedOwner((captured.payload.shape, x.payload.shape))

        handle = production_core.run_on_slot(slot, task, arg_obj)
        res = production_core.wait_slot(handle)
        res_ref = weakref.ref(res)
        del res, handle, task, captured, arg_obj
        return cap_ref, arg_ref, res_ref

    cap_ref, arg_ref, res_ref = submit_and_drop_normal(2)
    gc.collect()
    assert production_core._SLOT_WORKERS[2]._thread.is_alive()
    assert cap_ref() is None, "persistent worker retained closure/captured owner while idle"
    assert arg_ref() is None, "persistent worker retained task arguments while idle"
    assert res_ref() is None, "persistent worker retained task result box while idle"

    # 2. Failed task must likewise release closure, args, and exception box immediately.
    def submit_and_drop_error(slot):
        captured = _TrackedOwner(torch.empty((64, 64), dtype=torch.bfloat16))
        cap_ref = weakref.ref(captured)

        def failing_task():
            _ = captured.payload
            raise ValueError("synthetic slot failure")

        handle = production_core.run_on_slot(slot, failing_task)
        with pytest.raises(ValueError, match="synthetic slot failure"):
            production_core.wait_slot(handle)
        del handle, failing_task, captured
        return cap_ref

    err_cap_ref = submit_and_drop_error(3)
    gc.collect()
    assert production_core._SLOT_WORKERS[3]._thread.is_alive()
    assert err_cap_ref() is None, "persistent worker retained failing task closure while idle"

    # 3. End-to-end fit_experts with a real ExpertFit subclass must allow ExpertFit + route bank
    # to be collected immediately after fit_experts returns while slot workers 0..2 stay idle.
    class _LightweightExpertFit(experts.ExpertFit):
        def __init__(self, mlp_obj):
            self.device = torch.device("cpu")
            self.chunk_rows = 8
            self.hidden = mlp_obj.experts.up_proj.shape[1]
            self.intermediate = mlp_obj.experts.up_proj.shape[2]
            self.hessian_block_rows = 8
            self.train = SimpleNamespace(latent=torch.empty((64, self.hidden), dtype=torch.bfloat16))
            self.held = SimpleNamespace(latent=torch.empty((16, self.hidden), dtype=torch.bfloat16))
            self._mlp = mlp_obj

        def make_worker_context(self, workers):
            return SimpleNamespace(native_gpu=None)

        def encode_with_context(self, expert, names, native, ctx):
            values, metrics = {}, []
            for name, matrix in zip(names, native, strict=True):
                values.update(_packed_tensors(name, matrix))
                metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002))
            return values, metrics

    native = torch.cat((operands, operands.T), dim=1)
    up = native.repeat(experts.GROUP_SIZE, 1, 1)
    mlp = SimpleNamespace(experts=SimpleNamespace(
        up_proj=up, down_proj=up.transpose(1, 2).contiguous(),
        post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12),
    ))
    stages = Stages(tmp_path / "lifetime", "lifetime-test")
    src = lambda e: (mlp.experts.up_proj[e], mlp.experts.down_proj[e])

    def run_layer_and_drop():
        fit_obj = _LightweightExpertFit(mlp)
        fit_ref = weakref.ref(fit_obj)
        latent_ref = weakref.ref(fit_obj.train.latent)
        experts._run_uncommitted_span(
            1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
            fit_obj, src, stages, lambda *a: None,
            workers=3, async_commit=True,
        )
        del fit_obj
        return fit_ref, latent_ref

    fit_ref, latent_ref = run_layer_and_drop()
    gc.collect()
    assert fit_ref() is None, "ExpertFit retained by persistent slot workers after layer end"
    assert latent_ref() is None, "35.6 GB route bank latent retained after layer end"


def test_fit_experts_worker_startup_and_handle_failures_never_hang(operands, tmp_path, monkeypatch):
    native = torch.cat((operands, operands.T), dim=1)
    up = native.repeat(experts.GROUP_SIZE, 1, 1)
    mlp = SimpleNamespace(experts=SimpleNamespace(
        up_proj=up, down_proj=up.transpose(1, 2).contiguous(),
        post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12),
    ))
    src = lambda e: (mlp.experts.up_proj[e], mlp.experts.down_proj[e])

    # 1. Startup OOM in make_worker_context on one worker must fail promptly without CV hang.
    class _OomStartupFit(experts.ExpertFit):
        def __init__(self, fail_on_call=1):
            self.device = torch.device("cpu")
            self._calls = 0
            self._lock = threading.Lock()
            self._fail_on_call = fail_on_call

        def make_worker_context(self, workers):
            with self._lock:
                call = self._calls
                self._calls += 1
            if call == self._fail_on_call:
                raise RuntimeError("simulated worker startup workspace OOM")
            time.sleep(0.03)
            return SimpleNamespace(native_gpu=None)

        def encode_with_context(self, expert, names, native, ctx):
            time.sleep(0.02)
            values, metrics = {}, []
            for name, matrix in zip(names, native, strict=True):
                values.update(_packed_tensors(name, matrix))
                metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002))
            return values, metrics

    stages1 = Stages(tmp_path / "startup-oom", "startup-oom")
    with pytest.raises(RuntimeError, match="simulated worker startup workspace OOM"):
        _run_with_timeout(lambda: experts._run_uncommitted_span(
            1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
            _OomStartupFit(fail_on_call=1), src, stages1, lambda *a: None,
            workers=3, async_commit=True,
        ))
    assert stages1.load("ergo-l01-experts-000") is None

    # 2. Startup failure on ALL workers (slot 0 fails immediately before entering inner loop).
    stages2 = Stages(tmp_path / "startup-all-oom", "startup-all-oom")

    class _AllFailStartupFit(_OomStartupFit):
        def make_worker_context(self, workers):
            raise RuntimeError("simulated all-worker startup failure")

    with pytest.raises(RuntimeError, match="simulated all-worker startup failure"):
        _run_with_timeout(lambda: experts._run_uncommitted_span(
            1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
            _AllFailStartupFit(), src, stages2, lambda *a: None,
            workers=2, async_commit=True,
        ))

    # 2b. CUDA startup failure inside torch.cuda.set_device / get_quant_stream must fail promptly.
    stages2b = Stages(tmp_path / "startup-cuda-set-device", "startup-cuda")

    class _FakeCudaStartupFit(experts.ExpertFit):
        def __init__(self):
            self.device = torch.device("cuda", 0)

        def make_worker_context(self, workers):
            raise AssertionError("make_worker_context must not run after set_device failure")

    class _NoopEvent:
        def record(self, stream=None):
            pass

    with monkeypatch.context() as mp:
        mp.setattr(experts, "_warmup_exl3_caches", lambda dev: SimpleNamespace(get_quant_stream=lambda d: None))
        mp.setattr(torch.cuda, "Event", _NoopEvent)
        mp.setattr(torch.cuda, "current_stream", lambda dev=None: object())
        mp.setattr(torch.cuda, "set_device", Mock(side_effect=RuntimeError("simulated cuda set_device failure")))
        with pytest.raises(RuntimeError, match="simulated cuda set_device failure"):
            _run_with_timeout(lambda: experts._run_uncommitted_span(
                1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
                _FakeCudaStartupFit(), src, stages2b, lambda *a: None,
                workers=2, async_commit=True,
            ))

    # 3. Handle-level failure bypassing worker_fn CV notification must still wake coordinator.
    stages3 = Stages(tmp_path / "handle-err", "handle-err")

    def fake_run_on_slot_error(slot, fn, *args):
        done = threading.Event()
        box = {"error": RuntimeError("outer slot runner crash")}
        done.set()
        return done, box

    with monkeypatch.context() as mp:
        mp.setattr(experts, "run_on_slot", fake_run_on_slot_error)
        with pytest.raises(RuntimeError, match="outer slot runner crash"):
            _run_with_timeout(lambda: experts._run_uncommitted_span(
                1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
                _OomStartupFit(), src, stages3, lambda *a: None,
                workers=2, async_commit=False,
            ))

    # 4. Workers exiting silently without producing expert 0 must fail promptly, never hang.
    stages4 = Stages(tmp_path / "silent-exit", "silent-exit")

    def fake_run_on_slot_silent(slot, fn, *args):
        done = threading.Event()
        done.set()
        return done, {}

    with monkeypatch.context() as mp:
        mp.setattr(experts, "run_on_slot", fake_run_on_slot_silent)
        with pytest.raises(RuntimeError, match="workers exited before completing expert 0"):
            _run_with_timeout(lambda: experts._run_uncommitted_span(
                1, [(0, experts.GROUP_SIZE, "ergo-l01-experts-000")],
                _OomStartupFit(), src, stages4, lambda *a: None,
                workers=2, async_commit=False,
            ))


def test_async_write_activations_full_journal_no_manifest_resume(operands, tmp_path):
    x = operands[:15, :32].float().contiguous()
    recs = [x[0:5].unsqueeze(0), x[5:10].unsqueeze(0), x[10:15].unsqueeze(0)]
    stages = Stages(tmp_path / "resume-full-journal", "resume-full-journal")
    stage_name = "boundary-001-calibration"

    # Write a full stage with 1 record per segment so segment-00000..00002.json are all sealed.
    dataflow.async_write_activations(
        stages, stage_name,
        lambda first: ((i, recs[i]) for i in range(first, len(recs))),
        len(recs), segment_bytes=4096, segment_batches=1,
    )
    stage_dir = stages.directory(stage_name)
    assert len(list(stage_dir.glob("segment-*.json"))) == 3

    # Simulate crash right after sealing final segment journal and before writing manifest.json.
    (stage_dir / "manifest.json").unlink()
    stages._manifests.clear()
    assert stages.load(stage_name) is None

    def forbid_produce(first):
        raise AssertionError(f"produce({first}) must not be called when journal is already complete")

    manifest = _run_with_timeout(lambda: dataflow.async_write_activations(
        stages, stage_name, forbid_produce, len(recs), segment_bytes=4096, segment_batches=1,
    ))
    assert len(manifest["entries"]) == len(recs)
    assert stages.load(stage_name) is not None
    loaded = list(dataflow.prefetch_stage_records(stages, stage_name, "cpu"))
    assert len(loaded) == len(recs)
    for i, tensor in loaded:
        assert torch.equal(tensor, recs[i])


def test_bounded_channel_producers_and_consumers_fail_cleanly_when_queues_full(operands, tmp_path, monkeypatch):
    x = operands[:20, :32].float().contiguous()
    recs = [x[0:5].unsqueeze(0), x[5:10].unsqueeze(0), x[10:15].unsqueeze(0), x[15:20].unsqueeze(0)]

    # 1. async_write_activations: producer fails while depth=1 queue is completely full and writer is slow.
    stages1 = Stages(tmp_path / "writer-full-prod-fail", "q-test")
    writer_busy = threading.Event()
    release_writer = threading.Event()
    orig_write = stages1.write_activations

    def slow_write_activations(name, batches, count, **kwargs):
        def wrapped_batches(first):
            for idx, payload in batches(first):
                if idx == 0:
                    writer_busy.set()
                    release_writer.wait(timeout=3.0)
                yield idx, payload
        return orig_write(name, wrapped_batches, count, **kwargs)

    stages1.write_activations = slow_write_activations

    def failing_producer(first):
        yield 0, recs[0]
        assert writer_busy.wait(timeout=2.0)
        yield 1, recs[1]  # Fills depth=1 channel completely while writer is blocked on item 0.
        # Release writer shortly after producer enters its error path (simulating slow fsync).
        threading.Timer(0.05, release_writer.set).start()
        raise RuntimeError("producer crash while bounded queue full")

    with pytest.raises(RuntimeError, match="producer crash while bounded queue full"):
        _run_with_timeout(lambda: dataflow.async_write_activations(
            stages1, "boundary-prod-fail", failing_producer, len(recs),
            segment_bytes=4096, segment_batches=2, depth=1,
        ))
    assert stages1.load("boundary-prod-fail") is None

    # 2. async_write_activations: writer fails while producer is pushing into a full depth=1 queue.
    stages2 = Stages(tmp_path / "writer-full-write-fail", "q-test")

    def failing_write_activations(name, batches, count, **kwargs):
        for idx, _ in batches(0):
            if idx == 0:
                time.sleep(0.05)  # Let producer fill depth=1 and block on item 2.
                raise OSError(errno.ENOSPC, "simulated writer disk full")

    stages2.write_activations = failing_write_activations
    with pytest.raises(OSError, match="simulated writer disk full"):
        _run_with_timeout(lambda: dataflow.async_write_activations(
            stages2, "boundary-writer-fail",
            lambda first: ((i, recs[i]) for i in range(first, len(recs))),
            len(recs), segment_bytes=4096, segment_batches=2, depth=1,
        ))
    assert stages2.load("boundary-writer-fail") is None

    # 3. prefetch_stage_records: reader fails while depth=1 queue is completely full.
    stages3 = Stages(tmp_path / "prefetch-full-fail", "q-test")
    dataflow.async_write_activations(
        stages3, "boundary-prefetch",
        lambda first: ((i, recs[i]) for i in range(first, len(recs))),
        len(recs), segment_bytes=4096, segment_batches=2,
    )
    orig_read_batch = stages3.read_batch
    reader_failed = threading.Event()

    def failing_read_batch(name, index, *, device="cpu"):
        if index == 1:
            reader_failed.set()
            raise OSError("corrupt stage record 1")
        return orig_read_batch(name, index, device=device)

    stages3.read_batch = failing_read_batch

    # 3a. Consumer consumes all items and must receive exact reader error without deadlock.
    def consume_all_after_reader_fails():
        gen = dataflow.prefetch_stage_records(stages3, "boundary-prefetch", "cpu", depth=1)
        try:
            # First call starts reader; wait so item 0 fills depth=1 and item 1 fails before draining.
            first = next(gen)
            assert first[0] == 0
            assert reader_failed.wait(timeout=2.0)
            next(gen)
        finally:
            gen.close()

    with pytest.raises(OSError, match="corrupt stage record 1"):
        _run_with_timeout(consume_all_after_reader_fails)

    # 3b. Consumer breaks early right after item 0 while reader fails on item 1 with depth=1 full.
    reader_failed.clear()

    def consume_early_exit():
        gen = dataflow.prefetch_stage_records(stages3, "boundary-prefetch", "cpu", depth=1)
        try:
            idx, _ = next(gen)
            assert idx == 0
            assert reader_failed.wait(timeout=2.0)
        finally:
            gen.close()

    _run_with_timeout(consume_early_exit)

    # 4. SlotReplay pipelined loader (_iter_replay_batches): reader fail & consumer fail on full depth=1.
    fake_stages = SimpleNamespace()
    replay_fail_seen = threading.Event()

    def replay_read_batch_fail(name, offset):
        if offset == 1:
            replay_fail_seen.set()
            raise OSError("corrupt replay expert 1")
        return {"ok": offset}

    fake_stages.read_batch = replay_read_batch_fail
    items = [("s0", 0, 0), ("s0", 1, 1), ("s0", 2, 2)]

    def consume_replay_fail():
        gen = dataflow._iter_replay_batches(fake_stages, items, depth=1)
        try:
            list(gen)
        finally:
            gen.close()

    with pytest.raises(OSError, match="corrupt replay expert 1"):
        _run_with_timeout(consume_replay_fail)

    # Consumer aborts early while reader is blocked on full depth=1 queue.
    put_second = threading.Event()

    def replay_read_batch_slow(name, offset):
        if offset == 1:
            put_second.set()
        return {"ok": offset}

    fake_stages.read_batch = replay_read_batch_slow

    def consume_replay_abort():
        gen = dataflow._iter_replay_batches(fake_stages, items, depth=1)
        try:
            first = next(gen)
            assert first == ("s0", 0, {"ok": 0})
            assert put_second.wait(timeout=2.0)
            raise RuntimeError("consumer decode error")
        finally:
            gen.close()

    with pytest.raises(RuntimeError, match="consumer decode error"):
        _run_with_timeout(consume_replay_abort)


def test_residual_spill_fences_copy_stream_before_drop_on_write_failure(operands, tmp_path, monkeypatch):
    x = operands[:18, :32].float().contiguous()
    offsets = {"calibration": [0, 9, 18]}
    timeline = []
    spill_holder = []

    class _FakeEvent:
        def record(self, stream=None):
            timeline.append(("event_record", stream))

        def synchronize(self):
            timeline.append(("event_sync",))

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_event(self, ev):
            timeline.append(("stream_wait_event",))

        def synchronize(self):
            spill = spill_holder[0]
            # Must synchronize BEFORE self._tensor is cleared and BEFORE self._done is set!
            assert spill._tensor is not None, "copy_stream synchronized AFTER _tensor was dropped"
            assert not spill._done.is_set(), "copy_stream synchronized AFTER _done was signalled"
            timeline.append(("copy_stream_sync",))

    class _FakeCudaTensor:
        def __init__(self, backing):
            self._backing = backing
            self.device = torch.device("cuda", 0)
            self.shape = backing.shape
            self.dtype = backing.dtype

        def element_size(self):
            return self._backing.element_size()

        def record_stream(self, stream):
            timeline.append(("record_stream",))

        def __getitem__(self, slc):
            timeline.append(("d2h_slice", slc.start, slc.stop))
            return self._backing[slc]

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        yield

    orig_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    orig_os_write = os.write

    def _failing_write(fd, data):
        timeline.append(("os_write_fail",))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _FakeStream(dev))
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(os, "write", _failing_write)

    spill_dir = tmp_path / "spill-enospc"
    fake_tensor = _FakeCudaTensor(x)
    spill = dataflow.ResidualSpill.__new__(dataflow.ResidualSpill)
    spill_holder.append(spill)
    spill.__init__(spill_dir, fake_tensor, offsets, chunk_rows=6)

    with pytest.raises(OSError, match="No space left on device"):
        _run_with_timeout(spill.wait)

    assert spill.is_done()
    assert spill._tensor is None
    assert ("record_stream",) in timeline
    # Chunk 0 (0..6) AND chunk 1 (6..12) were both queued before write_buf(chunk 0) failed.
    assert ("d2h_slice", 0, 6) in timeline
    assert ("d2h_slice", 6, 12) in timeline
    fail_idx = timeline.index(("os_write_fail",))
    d2h_1_idx = timeline.index(("d2h_slice", 6, 12))
    sync_idx = timeline.index(("copy_stream_sync",))
    assert d2h_1_idx < fail_idx < sync_idx

    # cleanup() must remove the partial residual.raw file and still propagate the spill error.
    monkeypatch.setattr(os, "write", orig_os_write)
    with pytest.raises(OSError, match="No space left on device"):
        spill.cleanup()
    assert not spill.path.exists()


def test_spill_watcher_never_enables_w4_and_propagates_error_to_fit_experts(operands, tmp_path, monkeypatch):
    x = operands[:18, :32].float().contiguous()
    offsets = {"calibration": [0, 9, 18]}

    # 1. Success path: watcher clears boundary_holder and sets SpillGate.
    ok_spill = dataflow.ResidualSpill(tmp_path / "spill-ok", x, offsets, chunk_rows=6)
    ok_holder = [x]
    ok_gate = dataflow.SpillGate()
    ergo_run._watch_residual_spill(ok_spill, ok_holder, ok_gate)
    assert ok_holder == []
    assert ok_gate.is_set() and not ok_gate.has_error()
    ok_spill.cleanup()

    # 2. Failure path: watcher must NOT enable W=4 slots or clear boundary_holder, and must abort fit_experts!
    allow_fail = threading.Event()
    orig_write = os.write

    def _delayed_enospc(fd, data):
        allow_fail.wait(timeout=2.0)
        raise OSError(errno.ENOSPC, "simulated spill ENOSPC")

    monkeypatch.setattr(os, "write", _delayed_enospc)
    bad_spill = dataflow.ResidualSpill(tmp_path / "spill-fail", x, offsets, chunk_rows=6)
    bad_holder = [object()]
    bad_gate = dataflow.SpillGate()
    watcher = threading.Thread(
        target=ergo_run._watch_residual_spill,
        args=(bad_spill, bad_holder, bad_gate),
        daemon=True,
    )
    watcher.start()

    native = torch.cat((operands, operands.T), dim=1)
    up = native.repeat(experts.GROUP_SIZE * 2, 1, 1)
    mlp = SimpleNamespace(experts=SimpleNamespace(
        up_proj=up, down_proj=up.transpose(1, 2).contiguous(),
        post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12),
    ))
    started_slots = []
    slots_lock = threading.Lock()

    class _TrackingFit(experts.ExpertFit):
        def __init__(self):
            self.device = torch.device("cpu")

        def make_worker_context(self, workers):
            with slots_lock:
                started_slots.append(threading.current_thread().name)
                if len(started_slots) == 1:
                    allow_fail.set()
            return SimpleNamespace(native_gpu=None)

        def encode_with_context(self, expert, names, native, ctx):
            time.sleep(0.03)
            values, metrics = {}, []
            for name, matrix in zip(names, native, strict=True):
                values.update(_packed_tensors(name, matrix))
                metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002))
            return values, metrics

    # Restore os.write for StageStore only? Failing spill already failed inside its own thread once allow_fail set;
    # wait for watcher to fail or let fit_experts abort immediately.
    stages = Stages(tmp_path / "spill-abort-stages", "spill-abort")
    src = lambda e: (mlp.experts.up_proj[e], mlp.experts.down_proj[e])

    with pytest.raises(OSError, match="simulated spill ENOSPC"):
        _run_with_timeout(lambda: experts._run_uncommitted_span(
            1,
            [(0, experts.GROUP_SIZE, "ergo-l01-experts-000"),
             (experts.GROUP_SIZE, experts.GROUP_SIZE * 2, "ergo-l01-experts-008")],
            _TrackingFit(), src, stages, lambda *a: None,
            workers=4, async_commit=True, spill_gate=bad_gate,
        ))
    watcher.join(timeout=2.0)
    assert not watcher.is_alive()
    assert not bad_gate.is_set(), "SpillGate enabled W=4 despite ResidualSpill failure"
    assert bad_gate.has_error()
    assert len(bad_holder) == 1, "watcher prematurely cleared boundary_holder on spill failure"
    assert all(name in ("ergo-cuda-slot-0", "ergo-cuda-slot-1") for name in started_slots), (
        f"W=4 slots were started despite spill failure: {started_slots}"
    )
    monkeypatch.setattr(os, "write", orig_write)
    with pytest.raises(OSError, match="simulated spill ENOSPC"):
        bad_spill.cleanup()


def test_partial_h2d_failure_fences_worker_stream_before_release_and_warmup_event(tmp_path, monkeypatch):
    def _run_case(*, fail_stream_sync=False):
        trace = []
        main_stream = object()

        class _FakeEvent:
            def record(self, stream=None):
                if stream is main_stream:
                    trace.append(("cache_ready_record",))
                else:
                    trace.append(("event_record",))

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

            def wait_event(self, ev):
                trace.append(("stream_wait_cache_ready",))

            def synchronize(self):
                trace.append(("stream_sync",))
                if fail_stream_sync:
                    raise RuntimeError("simulated stream sync fault")

        worker_stream = _FakeStream(torch.device("cuda", 0))

        class _FakeQuant:
            def get_quant_stream(self, dev):
                return worker_stream

        class _FakeGpuSlot:
            def __init__(self, idx):
                self.idx = idx

            def copy_(self, src, non_blocking=False):
                if self.idx == 0:
                    trace.append(("h2d_0", non_blocking))
                    return self
                trace.append(("h2d_1_fail", non_blocking))
                raise RuntimeError("injected partial H2D failure")

        class _FakePrefetcher:
            def __init__(self, source, expert_ids, *, slots=5):
                self._ids = list(expert_ids)

            def next_expert(self):
                if not self._ids:
                    return None
                e = self._ids.pop(0)
                return e, (object(), object())

            def release(self, host_pair, event=None):
                trace.append(("prefetcher_release", event))

            def close(self):
                trace.append(("prefetcher_close",))

        class _FakeExpertSource(dataflow.ExpertSource):
            def __init__(self):
                self.device = torch.device("cuda", 0)
                self.shapes = ((4, 4), (4, 4))

        class _FakeCudaFit(experts.ExpertFit):
            def __init__(self):
                self.device = torch.device("cuda", 0)

            def make_worker_context(self, workers):
                trace.append(("make_worker_context",))
                return SimpleNamespace(native_gpu=(_FakeGpuSlot(0), _FakeGpuSlot(1)))

            def encode_with_context(self, expert, names, native, ctx):
                raise AssertionError("encode_with_context must not run after partial H2D failure")

        @contextlib.contextmanager
        def _fake_stream_ctx(s):
            yield

        def _fake_warmup(dev):
            trace.append(("warmup",))
            return _FakeQuant()

        with monkeypatch.context() as mp:
            mp.setattr(experts, "_warmup_exl3_caches", _fake_warmup)
            mp.setattr(experts, "ExpertPrefetcher", _FakePrefetcher)
            mp.setattr(torch.cuda, "set_device", lambda dev: None)
            mp.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)
            mp.setattr(torch.cuda, "Event", _FakeEvent)
            mp.setattr(torch.cuda, "stream", _fake_stream_ctx)

            stages = Stages(tmp_path / f"h2d-fence-{fail_stream_sync}", "h2d-fence")
            with pytest.raises(RuntimeError, match="injected partial H2D failure"):
                _run_with_timeout(lambda: experts._run_uncommitted_span(
                    1, [(0, 1, "ergo-l01-experts-000")],
                    _FakeCudaFit(), _FakeExpertSource(), stages, lambda *a: None,
                    workers=1, async_commit=False,
                ))
        return trace

    # Case 1: Stream sync succeeds -> must fence stream strictly BEFORE returning host_pair!
    trace_ok = _run_case(fail_stream_sync=False)
    assert trace_ok.index(("warmup",)) < trace_ok.index(("cache_ready_record",))
    assert trace_ok.index(("cache_ready_record",)) < trace_ok.index(("stream_wait_cache_ready",))
    assert trace_ok.index(("stream_wait_cache_ready",)) < trace_ok.index(("h2d_0", True))
    h2d_fail_idx = trace_ok.index(("h2d_1_fail", True))
    sync_idx = trace_ok.index(("stream_sync",))
    rel_idx = trace_ok.index(("prefetcher_release", None))
    assert h2d_fail_idx < sync_idx < rel_idx, f"unfenced H2D release order: {trace_ok}"

    # Case 2: Stream sync itself fails -> must NOT return host_pair to prefetcher pool!
    trace_fault = _run_case(fail_stream_sync=True)
    assert ("stream_sync",) in trace_fault
    assert not any(ev[0] == "prefetcher_release" for ev in trace_fault), (
        f"host_pair returned to pool after failed stream sync: {trace_fault}"
    )


@pytest.mark.skipif(
    os.environ.get("ERGO_EXPERT_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="requires opt-in CUDA device",
)
@torch.inference_mode()
def test_cuda_residual_spill_enospc_drains_copy_stream_cleanly(operands, tmp_path, monkeypatch):
    x = operands[:18, :32].float().to("cuda:0").contiguous()
    offsets = {"calibration": [0, 9, 18]}
    writes = [0]

    def _enospc_on_first_write(fd, data):
        writes[0] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    orig_write = os.write
    monkeypatch.setattr(os, "write", _enospc_on_first_write)
    spill = dataflow.ResidualSpill(tmp_path / "cuda-spill-enospc", x, offsets, chunk_rows=6)
    with pytest.raises(OSError, match="No space left on device"):
        _run_with_timeout(spill.wait)
    assert spill.is_done() and spill._tensor is None
    monkeypatch.setattr(os, "write", orig_write)
    with pytest.raises(OSError, match="No space left on device"):
        spill.cleanup()
    assert not spill.path.exists()
    # Verify CUDA device/context remains healthy with zero illegal memory access.
    y = (x + 1.0).sum()
    torch.cuda.synchronize()
    assert torch.isfinite(y).item()


@pytest.mark.skipif(
    os.environ.get("ERGO_EXPERT_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="requires pinned CUDA EXL3 extension",
)
@torch.inference_mode()
def test_cuda_w4_expert_pool_bitwise_parity_and_lifetime(operands, tmp_path):
    # Real SM120 EXL3 multi-stream W=4 vs W=1 bitwise parity + ExpertFit weakref lifetime check.
    num_experts = 16  # 2 groups of 8; satisfies top-8 + 8 distinct candidate routes
    tokens = 256
    hidden = operands.shape[1]  # 128
    x = torch.cat([operands, -operands * 0.75], dim=0).contiguous()  # [256, 128] BF16 on CPU
    base_ids = torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(tokens, 16)
    shifts = torch.arange(tokens, dtype=torch.int64).unsqueeze(1)
    all_ids = (base_ids + shifts) % num_experts
    ids = all_ids[:, :8].contiguous()
    near = all_ids[:, 8:].to(torch.int32).contiguous()
    gamma = torch.full((tokens, 8), 0.125, dtype=torch.float32)
    near_gamma = torch.full((tokens, 8), 0.0625, dtype=torch.float32)

    train_bank = dataflow.InputBank(tokens, hidden)
    train_bank.append(0, x)
    train_bank.seal()
    held_bank = dataflow.InputBank(tokens, hidden)
    held_bank.append(0, x)
    held_bank.seal()

    train_routes = routing.ErgoRoutes.from_bank(
        train_bank, ids, gamma, num_experts, neighbors=near, candidate_weights=near_gamma,
    )
    held_routes = routing.ErgoRoutes.from_bank(held_bank, ids, gamma, num_experts)

    native_up = torch.cat((operands, operands.T), dim=1)  # [128, 256]
    up = torch.stack([native_up * (1.0 + 0.01 * i) for i in range(num_experts)]).bfloat16().contiguous()
    down = up.transpose(1, 2).contiguous()
    mlp = SimpleNamespace(experts=SimpleNamespace(
        up_proj=up,
        down_proj=down,
        post_expert_norm=SimpleNamespace(
            weight=torch.ones((num_experts, hidden), dtype=torch.float32, device="cuda:0"),
            eps=1e-12,
        ),
    ))
    src = lambda e: (up[e].to("cuda:0"), down[e].to("cuda:0"))
    token_counts = {"calibration": tokens, "heldout": tokens}

    stages_w1 = Stages(tmp_path / "cuda-w1", "cuda-parity")
    stages_w4 = Stages(tmp_path / "cuda-w4", "cuda-parity")
    groups_w1, groups_w4 = [], []

    names_w1 = experts.fit_experts(
        1, mlp, None, token_counts, stages_w1, lambda *a: groups_w1.append(a),
        expert_source=src, route_bank=(train_routes, held_routes),
        chunk_rows=128, stage_bytes=16 << 20, workers=1, async_commit=False,
        hessian_block_rows=128,
    )

    gate = dataflow.SpillGate()
    threading.Timer(0.05, gate.set).start()

    def run_w4_and_track():
        rb_train = routing.ErgoRoutes.from_bank(
            dataflow.InputBank.collect([(0, x.clone())], tokens, hidden),
            ids, gamma, num_experts, neighbors=near, candidate_weights=near_gamma,
        )
        rb_held = routing.ErgoRoutes.from_bank(
            dataflow.InputBank.collect([(0, x.clone())], tokens, hidden),
            ids, gamma, num_experts,
        )
        lat_ref = weakref.ref(rb_train.latent)
        names = experts.fit_experts(
            1, mlp, None, token_counts, stages_w4, lambda *a: groups_w4.append(a),
            expert_source=src, route_bank=(rb_train, rb_held),
            chunk_rows=128, stage_bytes=16 << 20, workers=4, async_commit=True,
            spill_gate=gate, hessian_block_rows=128,
        )
        del rb_train, rb_held
        return names, lat_ref

    names_w4, lat_ref = run_w4_and_track()
    gc.collect()
    assert lat_ref() is None, "CUDA W=4 persistent slot workers retained route bank after fit_experts"
    assert names_w1 == names_w4 == ["ergo-l01-experts-000", "ergo-l01-experts-008"]
    for stage in names_w1:
        m1 = stages_w1.load(stage)
        m4 = stages_w4.load(stage)
        assert len(m1["entries"]) == len(m4["entries"]) == experts.GROUP_SIZE
        for i in range(len(m1["entries"])):
            b1 = stages_w1.read_batch(stage, i)
            b4 = stages_w4.read_batch(stage, i)
            assert b1.keys() == b4.keys()
            for k in b1:
                assert torch.equal(b1[k], b4[k]), f"W=4 vs W=1 mismatch on {stage}/{i}/{k}"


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
