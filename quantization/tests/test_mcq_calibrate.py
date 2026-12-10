"""Calibration numerics moved into MCQ.

The expected values were recorded from the GLM Flash MUL1 and Hy4-flash sources these numerics
came from (byte parity, M1 of #449) before those pipelines were deleted (#451).
"""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import calibrate, profiles

CONTRACT = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10")


def digest(*tensors):
    """SHA-256 over each tensor's dtype, shape and raw bytes."""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def test_k128_contract_is_the_forks_bounded_accumulator_with_fp64_sum():
    inputs = torch.randn(300, 5, generator=torch.Generator().manual_seed(7))
    accumulator = CONTRACT.accumulator(5, "cpu")
    accumulator.add(inputs)
    expected = sum((x.T @ x).double() for x in inputs.split(128)).float()
    assert f"{type(accumulator).__module__}.{type(accumulator).__qualname__}" == (
        "gptqmodel.utils.exl3_hessian.BoundedHessianAccumulator")
    torch.testing.assert_close(accumulator.snapshot(), expected, rtol=0, atol=0)
    ours = calibrate.raw_hessian(accumulator, 724)
    assert digest(ours["H"]) == "da92f86956ef29ed881cd099260a1123ca8dbb87bcb164d23d78fb6b2a062e18"
    assert {k: v for k, v in ours.items() if k != "H"} == dict(count=1024, finalized=False, identity_rows=724)
    assert calibrate.hessian_witness(ours)["count"] == 1024
    with pytest.raises(ValueError):
        calibrate.raw_hessian(CONTRACT.accumulator(5, "cpu"))


def test_contract_fields_are_pinned_and_in_the_identity():
    identity = CONTRACT.identity()
    assert identity["covariance"] == "fp32-products-k128-fp64-sum-fp32-storage-v1"
    assert {"row_order", "sum_order", "host_class", "tf32", "matmul_precision", "min_expert_rows"} <= identity.keys()
    for bad in (dict(covariance="fast-2048"), dict(covariance=calibrate.K128, tf32=True),
                dict(covariance=calibrate.K128, sum_order="slot-order")):
        with pytest.raises(ValueError):
            calibrate.NumericContract(host_class="gb10", **bad)
    CONTRACT.apply("cpu")
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest"


def route_batches(tokens=700, experts=40, width=16, seed=3, top_k=8):
    g = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    bias = torch.randn(experts, generator=g) * 0.05
    for count in (300, 250, 150):
        hidden = torch.randn(count, width, generator=g)
        # A skewed router: several experts are cold and need candidate and identity rows.
        scores = torch.sigmoid(torch.randn(count, experts, generator=g) + torch.linspace(3, -6, experts))
        choice = scores + bias
        ids = choice.topk(top_k, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
        yield hidden, scores, choice, ids, gamma, config


CANDIDATE_ROUTES = ("5d613d61d0a7addb7eb9bdc25dffbf106e5a58c80ba439f49dab4f99bb61a510",
                    "5bd004d9f9d0bd9016952c884a0cbc38aeaf78046bf8aaf5af8f3ee031840c81",
                    "8f24b7a3062cfd4da599b4a5ffffd20230344c65c7bf0cbbe7d10b9baaadc71c")


def candidates(scores, choice, ids):
    return calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)


def test_candidate_routes_match_the_hy4_source():
    for (_, scores, choice, ids, _, _), expected in zip(route_batches(), CANDIDATE_ROUTES, strict=True):
        ours = candidates(scores, choice, ids)
        assert digest(*ours) == expected
        plain = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=False, scale=1.0)
        assert torch.equal(plain[1], scores.gather(1, plain[0].long()))


def test_expert_bank_matches_the_glm_flash_bank_row_for_row():
    batches = []
    for hidden, scores, choice, ids, gamma, _ in route_batches():
        near, near_gamma = candidates(scores, choice, ids)
        batches.append((hidden, ids, gamma, near, near_gamma))
    ours = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    receipts = list(ours.receipts())
    assert hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest() == (
        "f5069809c9d2069310d1058f42c04d8f8fb844f0f9d8f693f0e44281d7973e8b")
    assert any(row["augmented_rows"] for row in receipts) and any(row["identity_rows"] for row in receipts)
    selections = hashlib.sha256()
    for expert in range(40):
        a = ours.selection(expert)
        selections.update(digest(a[0], a[1]).encode())
        selections.update(repr(a[2:]).encode())
    assert selections.hexdigest() == "13cd8464a26b99f3d3a55fb6b1250a4ee41c24810e7146f345398766c0ed75a7"
    buffer = torch.empty(64, 16)
    combined = ours.combine(lambda expert, rows: (chunk * (expert + 1) for chunk in ours.chunks(rows, buffer)))
    assert digest(combined) == "3d6805483eebb0076bfed587481505bcda6c73f7c588c09f244f408645c5717c"


def test_reducer_requires_ascending_experts_and_a_complete_inventory():
    batches = [(h, i, g, *candidates(s, c, i)) for h, s, c, i, g, _ in route_batches()]
    bank = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    reducer = bank.reducer()
    with pytest.raises(ValueError, match="ascending"):
        reducer.add(1, ())
    with pytest.raises(ValueError, match="incomplete"):
        reducer.finish()
    with pytest.raises(ValueError):
        calibrate.ExpertBank(iter(batches[:2]), tokens=700, width=16, experts=40, top_k=8, device="cpu")


def test_core_hessian_cache_round_trips_and_drops_torn_entries(tmp_path):
    accumulator = CONTRACT.accumulator(6, "cpu")
    accumulator.add(torch.randn(200, 6, generator=torch.Generator().manual_seed(1)))
    raw = calibrate.raw_hessian(accumulator)
    cache = calibrate.CoreHessianCache(tmp_path)
    assert cache.get("k", 6, "cpu") is None
    cache.put("k", raw)
    loaded = cache.get("k", 6, "cpu")
    assert torch.equal(loaded["H"], raw["H"]) and loaded["count"] == 200 and loaded["finalized"] is False
    path = tmp_path / "k.h"
    path.write_bytes(path.read_bytes()[:-3])
    assert cache.get("k", 6, "cpu") is None and not path.exists()
    with pytest.raises(ValueError):
        cache.put("e", dict(raw, identity_rows=3))
    cache.put("k", raw)
    cache.clear()
    assert list(tmp_path.iterdir()) == []


def test_admission_names_every_owner_and_fails_closed():
    owners = profiles.expert_owners(1000, 4096, 8, input_dtype_bytes=2, weight_bytes=5, hessian_bytes=7, workspace_bytes=11)
    # The GLM Flash MUL1 memory plan for the same inputs.
    legacy = dict(owners=dict(frontier=0, hessians=7, input_bank=8192000, output_sum=16384000, routes=576000,
                              weights=5, workspace=11), required=25152023, available=57982058496)
    assert owners == legacy["owners"]
    gb10, rtx = profiles.profile("gb10"), profiles.profile("rtx")
    assert (gb10.name, gb10.pin, rtx.name, rtx.pin, rtx.workers) == ("unified", False, "discrete", True, 4)
    plan = profiles.admit(gb10, device_owners=owners, host_owners=dict(writer=1 << 20), mem_available=64 << 30)
    assert plan["pools"][0]["required"] == sum(owners.values()) + (1 << 20) == legacy["required"] + (1 << 20)
    assert plan["pools"][0]["available"] == legacy["available"]
    with pytest.raises(MemoryError, match="input_bank"):
        profiles.admit(gb10, device_owners=owners, mem_available=(10 << 30) + 1000)
    with pytest.raises(MemoryError, match="unified RAM"):
        profiles.admit(gb10, device_owners=owners, mem_available=64 << 30, container_remaining=100)
    with pytest.raises(MemoryError, match="device"):
        profiles.admit(rtx, device_owners=owners, mem_available=64 << 30, device_free=1000)
    with pytest.raises(ValueError):
        profiles.admit(rtx, device_owners=owners, mem_available=64 << 30)
    assert profiles.device_budget(90 << 30, 96 << 30, 0, wsl2=False) == 90 << 30
    assert profiles.device_budget(96 << 30, 96 << 30, 0, wsl2=True) == 90 << 30
    with pytest.raises(ValueError):
        profiles.profile("tpu")
