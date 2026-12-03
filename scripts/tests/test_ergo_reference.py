"""Ergo source, storage, and dispatch shape contracts without checkpoint payloads."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ergo import golden, sources


def test_ergo_expected_storage_matches_pinned_index_geometry():
    index = sources.expected_index()
    assert len(index) == sources.TENSORS == 1149
    assert len(set(index.values())) == sources.SHARDS == 65
    total = sources.contract_bytes(sources.outer_contract())
    total += sum(sources.contract_bytes(sources.tensor_contract(i)) for i in range(sources.LAYERS))
    assert total == sources.TOTAL_BYTES == 2215668481024
    assert max(sources.contract_bytes(sources.tensor_contract(i)) for i in range(sources.LAYERS)) == 34942978048


def test_ergo_decoder_state_names_cover_dense_and_moe_without_overlap():
    names = set()
    for index in (0, 1, 63):
        prefix = f"layers.{index}."
        contract = sources.tensor_contract(index)
        local = {key.removeprefix(prefix) for key in contract}
        names.update(local)
        targets = {golden.LAYER_KEYS[key] for key in local}
        assert len(targets) == len(local)
        assert len(local) == (12 if index == 0 else 18)
    assert names == set(golden.LAYER_KEYS)
    assert golden.TRANSPOSE == {"feed_forward.gate_kernel", "feed_forward.shared_up_proj", "feed_forward.shared_down_proj"}


def test_ergo_expert_matmul_tiles_both_grad_modes():
    import pytest
    torch = pytest.importorskip("torch")
    from torch.utils._python_dispatch import TorchDispatchMode
    from families.ergo.geometry import ExpertProjectionTiles
    from shape_invariant import ROWS

    class CaptureRows(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.rows = []

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            if op in (torch.ops.aten.matmul.default, torch.ops.aten.mm.default):
                self.rows.append(args[0].shape[0])
            return op(*args, **(kwargs or {}))

    # Metadata only. Observe the row extents actually passed to the native @.
    weight = torch.empty(sources.HIDDEN, sources.INTERMEDIATE, device="meta", dtype=torch.bfloat16)
    for mode in (torch.no_grad, torch.inference_mode):
        for count in (1, ROWS + 1):
            inputs = weight.new_empty((count, sources.HIDDEN))
            capture = CaptureRows()
            with mode(), capture, ExpertProjectionTiles():
                result = inputs @ weight
            assert capture.rows == [ROWS] * ((count + ROWS - 1) // ROWS)
            assert result.shape == (count, sources.INTERMEDIATE)
