"""Check MC naming, logical projection axes and view metadata against the Ergo recipe."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mc_package as mc
from ergo import export, recipe


def test_ergo_packed_inventory_preserves_native_names_and_transposes_experts():
    roles = recipe.tensor_roles()
    core, experts = export.projections(roles)
    assert len(core) == 257 and len(experts) == 32_256
    assert {mc.original_tensor_name("ergo", module) for module in core} == {
        name for name, role in roles.items() if role.role == "core"}
    for route, inputs, outputs in (("up_proj", 8192, 4096), ("down_proj", 4096, 8192)):
        module = f"layers.1.feed_forward.experts.255.{route}"
        assert experts[module]["in_features"] == inputs
        assert experts[module]["out_features"] == outputs
        assert export.packed_inventory({module: experts[module]}, 4)[module + ".trellis"] == (
            "I16", [inputs // 16, outputs // 16, 64])


@pytest.mark.parametrize("view", export.VIEWS)
def test_ergo_source_roles_in_selected_metadata(view):
    roles = {name: role for name, role in recipe.tensor_roles().items() if name.startswith("layers.1.")}
    core, experts = export.projections(roles, range(2))
    config, quant = export.view_metadata(view, {}, roles, core, experts, {})
    index, _, quantize, bits = mc.mc_manifest.FILES[view]
    declaration = config["quantization_config"]
    assert declaration["safetensors_index"] == index
    assert declaration["per_module_metadata"] == quantize + ":tensor_storage"
    assert all(quant[k] == v for k, v in declaration.items())
    assert quant["meta"]["upstream_activations"] == "k8-compact"
    shared_up = "layers.1.feed_forward.shared_up_proj"
    assert shared_up + ".weight" not in quant["retained_native_tensors"]
    if view == "original":
        assert quant["retained_native_tensors"][shared_up] == {"dtype": "BF16", "shape": [8192, 8192]}
        assert shared_up not in quant["tensor_storage"]
    else:
        assert shared_up not in quant["retained_native_tensors"]
        entry = quant["tensor_storage"][shared_up]
        assert entry["bits_per_weight"] == bits and entry["mul1_multiplier"] == mc.MUL1
    assert quant["retained_native_tensors"]["layers.1.feed_forward.gate_kernel"]["dtype"] == "BF16"
