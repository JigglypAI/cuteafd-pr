"""Ergo held-out, packed-format and durable replay contracts."""
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import experts
from hy4_flash.storage import HostExpertStaging, Stages
from test_hy4_mc_export import packed as make_packed


@pytest.fixture
def operands():
    # BF16 input block from the repository's load_quant_cases() generator.
    # This fixture is shipped in git and does not require an HF cache.
    path = Path(__file__).resolve().parents[2] / "native/tests/fixtures/fp8_load_quant.bin"
    with path.open("rb") as stream:
        magic, cases, layout, _rule, rows, cols = struct.unpack("<4s5I", stream.read(24))
        assert magic == b"LQF1" and cases and (layout, rows, cols) == (0, 256, 384)
        data = torch.frombuffer(bytearray(stream.read(2 * rows * cols)), dtype=torch.bfloat16).reshape(rows, cols)
    return (data[:128, 128:256].float() * 1024).bfloat16().contiguous()


def score(x, native, restored, rows, gamma):
    fit = experts.ExpertFit.__new__(experts.ExpertFit)
    fit.norm = SimpleNamespace(weight=torch.ones(1, x.shape[1]), eps=1e-12)
    fit.buffers = experts.ProjectionBuffers(3, x.shape[1], native[0].shape[1], "cpu")
    # Small chunks force both the gain offset and the streamed-tail path.
    fit.held_bank = HostExpertStaging(x.float(), "cpu", 3, 3 * x.shape[1] * 4)
    fit.held = SimpleNamespace(latent=x, expert=lambda _: (rows, gamma))
    metrics = [dict(module=name) for name in ("up_proj", "down_proj")]
    fit.score(0, native, restored, metrics)
    return metrics


@pytest.mark.parametrize("natural", [True, False], ids=["native-gamma", "disjoint-tail"])
def test_score_tracks_weighted_energy_and_exact_tail(operands, natural):
    x = operands.flatten()[:160 * 8].reshape(160, 8)
    up, down = operands[:8, :4].contiguous(), operands[8:12, :8].contiguous()
    changed = down.clone()
    changed[:, 0] *= 0.9
    rows = torch.tensor([0, 4, 6, 12, 18]) if natural else torch.empty(0, dtype=torch.long)
    gamma = 0.125 + x[rows, 0].abs().float()
    result = score(x, (up, down), (up, changed), rows, gamma)
    chosen = x[rows] if natural else x[-128:]
    # Match the BF16 GEMM shape of each bounded segment, compute the FP64
    # energy directly from concatenated outputs and check the rank weights.
    pre = [chunk @ up for chunk in chosen.split(3)]
    active = [y.relu().square() for y in pre]
    def postnorm(weight):
        values = torch.cat([a @ weight for a in active])
        return torch.nn.functional.rms_norm(values.float(), (values.shape[-1],), eps=1e-12).bfloat16().double()
    expect, actual = postnorm(down), postnorm(changed)
    if natural:
        assert gamma.unique().numel() > 1
        expect *= gamma[:, None]
        actual *= gamma[:, None]
    energies = [torch.cat(pre).double().square().sum(), expect.square().sum()]
    nmse = (actual - expect).square().sum() / energies[1]
    assert 0 < nmse < .01
    for i, metric in enumerate(result):
        assert metric["heldout_rows"] == len(chosen)
        assert metric["heldout_natural_rows"] == len(rows)
        assert metric["heldout_selection"] == ("natural" if natural else "heldout-tail-no-natural-route")
        assert metric["heldout_passed"] is True and metric["heldout_bar"] == .01
        assert metric["heldout_reference_energy"] == pytest.approx(energies[i].item(), rel=1e-13)
        assert metric["heldout_nmse"] == pytest.approx(nmse.item() if i else 0, rel=1e-13)


def test_score_includes_exactly_one_percent(operands):
    # The integer energy numerator and denominator give exactly the requested
    # 1/100 boundary. The next BF16 step must fail the named projection.
    unit = operands[operands != 0][:1].abs().sign().reshape(1, 1)
    ten = unit * 10
    eleven = unit * 11
    above = torch.nextafter(eleven, torch.full_like(eleven, float("inf")))
    rows, gamma = torch.arange(1), unit.flatten().float()
    native, restored = [ten, unit], [eleven, unit]
    assert score(unit, native, restored, rows, gamma)[0]["heldout_nmse"] == .01
    with pytest.raises(ValueError, match="^Ergo K4 held-out gate failed for up_proj: error="):
        score(unit, native, [above, unit], rows, gamma)

    # Positive radial down error changes the raw score, while the normalized
    # route is identical and keeps the same independently measured .01 gate.
    down = score(unit, [unit, ten], [unit, above], rows, gamma)[1]
    assert down["heldout_nmse"] == 0 and down["heldout_raw_nmse"] > .01


@pytest.mark.parametrize("problem", ["zero", "nan", "inf"])
@pytest.mark.parametrize("index,module", [(0, "up_proj"), (1, "down_proj")])
def test_score_refuses_zero_energy_and_nonfinite_operands(operands, problem, index, module):
    x = operands[:3, :8]
    up, down = operands[:8, :4].contiguous(), operands[8:12, :8].contiguous()
    native = [up, down]
    restored = [up.clone(), down.clone()]
    if problem == "zero":
        native[index] = native[index] * 0
        restored[index] = native[index]
    else:
        restored[index].fill_(float(problem))
    with pytest.raises(ValueError, match=rf"^Ergo K4 held-out gate failed for {module}: error="):
        score(x, native, restored, torch.arange(len(x)), x[:, 0].abs().float())


def packed_tensors(name, native):
    inputs, outputs = native.shape
    geometry = dict(in_features=inputs, out_features=outputs, stored_out_features=outputs, codebook="mul1")
    return make_packed(name, geometry, 4)


def test_fit_projection_format_axis_and_scale_inclusive_bpw(operands, monkeypatch):
    native = torch.cat((operands, operands.T), dim=1)
    raw = {"H": operands.float().T @ operands.float(), "count": len(operands), "finalized": False}
    module = experts.module_names(1, 0)[0]
    full = packed_tensors(module, native)
    packed = {k.removeprefix(module + "."): v for k, v in full.items()}
    quantize = Mock(return_value=(packed, {"hessian_sample_count": len(operands)}, {"bits": 4}))
    monkeypatch.setattr(experts.numerical, "quantize_projection", quantize)
    reconstruct = Mock(return_value=native.T.contiguous())
    monkeypatch.setattr(experts.numerical, "reconstruct_projection", reconstruct)
    values, installed, metric = experts.fit_projection(module, native, raw, {"effective_rows": len(operands)})
    (weight, covariance), options = quantize.call_args
    assert covariance is raw and torch.equal(weight, native.T)
    assert options == dict(bits=4, seed=787, sigma=.025, device=native.device, codebook="mul1")
    reconstruct.assert_called_once_with(packed, [256, 128], device=native.device, dtype=torch.bfloat16, codebook="mul1")
    assert installed.is_contiguous() and torch.equal(installed, native)
    assert values.keys() == {module + "." + s for s in ("trellis", "suh", "svh", "mul1")}
    assert packed["trellis"].dtype == torch.int16 and packed["trellis"].shape == (8, 16, 64)
    assert packed["suh"].dtype == packed["svh"].dtype == torch.float16
    assert packed["mul1"].view(torch.uint32).item() == 0x83DCD12D
    assert metric["effective_bits_per_weight"] == 8 * (128 * 256 // 2 + (128 + 256) * 2 + 4) / native.numel()
    for bad, bits in (({k: v for k, v in packed.items() if k != "mul1"}, 4), (packed, 6)):
        quantize.return_value = bad, {}, {"bits": bits}
        with pytest.raises(ValueError, match=rf"^invalid Ergo K4 encoding for {module}$"):
            experts.fit_projection(module, native, raw, {})


@pytest.mark.parametrize("damage,message", [
    ("marker", "unsupported EXL3 MUL1 multiplier"),
    ("shape", "EXL3 stored geometry/dtypes differ from the native projection"),
    ("dtype", "EXL3 stored geometry/dtypes differ from the native projection"),
])
def test_pinned_decoder_refuses_malformed_k4_before_dispatch(operands, damage, message):
    native = torch.cat((operands, operands.T), dim=1)
    values = packed_tensors("up_proj", native)
    packed = {k.removeprefix("up_proj."): v for k, v in values.items()}
    if damage == "marker":
        packed["mul1"] = packed["mul1"] + 1
    elif damage == "shape":
        packed["trellis"] = packed["trellis"].transpose(0, 1)
    else:
        packed["trellis"] = packed["trellis"].int()
    with pytest.raises(ValueError) as caught:
        experts.decode(packed, native)
    assert str(caught.value) == message


@pytest.mark.skipif(os.environ.get("ERGO_EXPERT_TEST_CUDA") != "1", reason="requires pinned CUDA EXL3 extension")
@torch.inference_mode()
def test_native_k4_fit_and_independent_packed_replay(operands, tmp_path):
    # Opt-in on the pinned quantizer image. This invokes the real LDLQ and MUL1
    # reconstruction; the CPU format/receipt tests above and below use doubles.
    from safetensors.torch import load_file, save_file

    native = torch.cat((operands, operands.T), dim=1).to("cuda:0")
    acc = experts.numerical.covariance_accumulator(operands.shape[1], native.device)
    acc.add(operands.to(native.device))
    proof = dict(natural_rows=len(operands), augmented_rows=0, identity_rows=1024 - len(operands), effective_rows=1024)
    raw = experts.recovered_covariance(acc, proof)
    module = experts.module_names(1, 0)[0]
    values, restored, metric = experts.fit_projection(module, native, raw, proof)
    target = tmp_path / "expert.safetensors"
    save_file(values, target)
    packed = {k.removeprefix(module + "."): v for k, v in load_file(target).items()}
    assert packed["trellis"].shape == (8, 16, 64) and packed["trellis"].dtype == torch.int16
    assert metric["quantizer_path"] == "hessian_ldlq" and metric["hessian_sample_count"] == 1024
    assert torch.equal(experts.decode(packed, native), restored)
    # Check the producer's native-axis return directly against the low-level
    # packed decoder, which returns [input, output] before any wrapper transposes.
    quant = experts.numerical.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    direct = quant.reconstruct_exl3_tensors(packed, device=native.device, dtype=torch.bfloat16)
    assert restored.shape == native.shape and torch.equal(restored, direct)
    error = (direct.float() - native.float()).square().sum() / native.float().square().sum()
    assert torch.isfinite(error) and error > 0


@pytest.fixture
def groups(operands, tmp_path, monkeypatch):
    native = torch.cat((operands, operands.T), dim=1)
    count = experts.GROUP_SIZE + 1
    up = native.repeat(count, 1, 1)
    mlp = SimpleNamespace(experts=SimpleNamespace(up_proj=up, down_proj=up.transpose(1, 2).contiguous(),
                           post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12)))
    identity = "expert-receipt-test"
    stages = Stages(tmp_path, identity)
    # Only the CUDA fitter and decoder are doubled here. Keep the production
    # StageStore's records, checksums, relative extents and disk recovery.
    def encode(expert, names):
        matrices = [mlp.experts.up_proj[expert], mlp.experts.down_proj[expert]]
        values, metrics = {}, []
        for name, matrix in zip(names, matrices, strict=True):
            values.update(packed_tensors(name, matrix))
            metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=.01))
        return values, metrics

    fitter = Mock()
    fitter.return_value.encode.side_effect = encode
    monkeypatch.setattr(experts, "ExpertFit", fitter)
    decode = Mock(side_effect=lambda packed, matrix: native if matrix.shape == native.shape else native.T)
    monkeypatch.setattr(experts, "decode", decode)
    return mlp, stages, fitter, decode


def run_groups(mlp, stages, callback):
    return experts.fit_experts(1, mlp, None, None, stages, callback,
                               expert_source=lambda e: (mlp.experts.up_proj[e], mlp.experts.down_proj[e]))


def test_resume_mixed_and_fully_committed_groups(groups):
    mlp, stages, fitter, decode = groups
    transferred = []
    def crash_after_first(*args):
        transferred.append(args)
        raise InterruptedError("interrupt after receiver accepted the first group")
    with pytest.raises(InterruptedError, match="^interrupt after receiver accepted the first group$"):
        run_groups(mlp, stages, crash_after_first)
    assert len(transferred) == 1 and transferred[0][1:3] == (0, 8)
    assert fitter.return_value.encode.call_count == 8 and decode.call_count == 0
    before = mlp.experts.up_proj[0].clone()
    mlp.experts.up_proj[0].neg_()
    fitter.reset_mock()
    resumed = []
    stage_names = run_groups(mlp, Stages(stages.root, stages.identity), lambda *args: resumed.append(args))
    assert stage_names == ["ergo-l01-experts-000", "ergo-l01-experts-008"]
    assert resumed[0] == transferred[0] and resumed[1][1:3] == (8, 9)
    assert torch.equal(mlp.experts.up_proj[0], -before)
    fitter.return_value.encode.assert_called_once_with(8, experts.module_names(1, 8))
    assert decode.call_count == 0
    for _, start, stop, refs, metrics in resumed:
        assert len(metrics) == 2 * (stop - start) and len(refs) == 4 * len(metrics)
        for key, (path, record_key, offset, extent) in refs.items():
            assert key == record_key and offset + extent <= path.stat().st_size
    fitter.reset_mock()
    decode.reset_mock()
    second = []
    assert run_groups(mlp, Stages(stages.root, stages.identity), lambda *args: second.append(args)) == stage_names
    fitter.assert_not_called()
    assert decode.call_count == 0 and second == resumed


@pytest.mark.parametrize("damage", ["entry-count", "missing-suffix", "bitrate", "order", "bits", "failed", "above", "nan"])
def test_resume_rejects_corrupt_expert_before_transfer(groups, monkeypatch, damage):
    mlp, stages, fitter, decode = groups
    run_groups(mlp, stages, lambda *args: None)
    stage = "ergo-l01-experts-000"
    manifest = stages.directory(stage) / "manifest.json"
    record = json.loads(manifest.read_text())
    key = experts.module_names(1, 0)[0]
    error = f"invalid committed Ergo expert metrics at {stage}"
    if damage == "entry-count":
        # Subset must itself be a valid complete sealed extent; otherwise
        # StageStore correctly rejects the segment before the producer sees it.
        short = Stages(stages.root / "short", stages.identity)
        short.write_batches(stage, [(0, stages.read_batch(stage, 0))], record["metadata"])
        stages = short
        error = f"incomplete Ergo expert group {stage}"
    elif damage in ("missing-suffix", "bitrate"):
        # Create a physically complete, checksum-valid stage with the wrong
        # logical key/shape, as a failed producer might leave under the same label.
        changed = Stages(stages.root / "changed", stages.identity)
        records = []
        for i in range(len(record["entries"])):
            values = stages.read_batch(stage, i)
            if i == 0:
                key = next(k for k in values if k.endswith(".trellis"))
                if damage == "missing-suffix":
                    values.pop(key)
                else:
                    values[key] = values[key][..., :-1].contiguous()
            records.append((i, values))
        changed.write_batches(stage, records, record["metadata"])
        stages = changed
        error = (f"incomplete Ergo expert record at {stage}/0" if damage == "missing-suffix"
                 else "unexpected Ergo expert bitrate at layers.1.feed_forward.experts.0.up_proj")
    else:
        metrics = record["metadata"]["metrics"]
        if damage == "order":
            metrics.reverse()
        else:
            field, value = {"bits": ("bits", 6), "failed": ("heldout_passed", False),
                            "above": ("heldout_nmse", .010001), "nan": ("heldout_nmse", float("nan"))}[damage]
            metrics[0][field] = value
        manifest.write_text(json.dumps(record))
    fitter.reset_mock()
    transfer = Mock()
    with pytest.raises(ValueError) as caught:
        run_groups(mlp, stages, transfer)
    assert str(caught.value) == error
    transfer.assert_not_called()
    fitter.assert_not_called()


def test_down_sensitivity_and_learned_scale_use_native_row_output(operands):
    from ergo.norm_objective import RMSWorkspace, inverse_rms, normalized_output

    y = operands[:13, :32].contiguous()
    scale = operands[14, :32].abs().float() + .01
    gamma = operands[15, :13].abs().float()[:, None] + .02
    h = operands[:13, 32:64].contiguous()
    ws = RMSWorkspace(len(y), y.shape[1], 'cpu')
    inv = ws.inverse(y, 1e-12)
    expected = torch.rsqrt(y.float().square().mean(1, keepdim=True) + 1e-12)
    assert torch.equal(inv, expected)
    assert torch.equal(inverse_rms(y, 1e-12), expected)
    assert torch.equal(h.float() * (gamma * inv), h.float() * (gamma * expected))
    want = (torch.nn.functional.rms_norm(y.float(), (32,), eps=1e-12) * scale).bfloat16()
    assert torch.equal(ws.normalize_(y.clone(), scale, 1e-12), want)
    assert torch.equal(normalized_output(y, scale, 1e-12), want)
