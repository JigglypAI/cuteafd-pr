"""Physical packed-input, native-header and recovery checks for the Ergo MC writer."""
from pathlib import Path
import json
import os
import shutil
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "quantization"), str(ROOT)]
from ergo import export, recipe
import mc_package as mc
from kimi_k3.uniform_k2.storage import sha256_file
from scripts.tests.test_kimi_k31_quant_export import fixture as packed_files


@pytest.fixture
def packed(tmp_path):
    # Reuse the repository's 128-column packed projection and its scalar marker.
    _, selection, files, _ = packed_files(tmp_path, multiplier=mc.MUL1)
    module, geometry = next(iter(selection.items()))
    expected = export.packed_inventory({module: geometry}, geometry["bits"])
    expected[module + ".mul1"] = expected.pop(module + ".mcg")
    refs = {name: (files[module], name.replace(".mul1", ".mcg")) for name in expected}
    return expected, refs


def test_verify_complete_and_segmented_refs(tmp_path, packed):
    expected, refs = packed
    export.verify_packed_refs(expected, refs)
    path, _ = next(iter(refs.values()))
    record = path.read_bytes()
    segment = tmp_path / "two-records"
    segment.write_bytes(record + record)
    bounded = {name: (segment, key, len(record), len(record)) for name, (_, key) in refs.items()}
    export.verify_packed_refs(expected, bounded)
    name, (segment, key, offset, length) = next(iter(bounded.items()))
    for extent, message in (((offset,), "invalid packed record extent"),
                            ((offset, length + 1), "invalid safetensors record extent"),
                            ((offset, length - 1), "safetensors payload length differs")):
        with pytest.raises(ValueError, match=message):
            export.verify_packed_refs(expected, bounded | {name: (segment, key, *extent)})


def test_reject_incomplete_packed_refs_and_wrong_geometry(packed):
    expected, refs = packed
    name = next(n for n in refs if n.endswith(".suh"))
    with pytest.raises(ValueError, match="incomplete Ergo packed group"):
        export.verify_packed_refs(expected, {n: r for n, r in refs.items() if n != name})
    dtype, shape = expected[name]
    for bad in ((dtype, [shape[0] + 1]), ("I16", shape)):
        with pytest.raises(ValueError, match="packed input geometry differs"):
            export.verify_packed_refs(expected | {name: bad}, refs)
    with pytest.raises(ValueError, match="packed input geometry differs"):
        export.verify_packed_refs(expected, refs | {name: (refs[name][0], "missing")})


def test_reject_changed_marker_bytes(packed):
    expected, refs = packed
    name = next(n for n in refs if n.endswith(".mul1"))
    path, key = refs[name]
    header, base = mc.read_header(path)
    with path.open("r+b") as stream:
        stream.seek(base + header[key]["data_offsets"][0])
        stream.write(struct.pack("<I", mc.MCG))
    with pytest.raises(ValueError, match="MUL1 marker differs"):
        export.verify_packed_refs(expected, refs)


@pytest.fixture(scope="module")
def source():
    hub = Path("/mnt/sparknest/hf-home/hub")
    default = hub / "models--Amazon-FMR--Ergo-bf16/snapshots" / recipe.SOURCE_REVISION
    path = Path(os.environ.get("ERGO_EXPERT_TEST_SOURCE", default))
    if not (path / "model.safetensors.index.json").is_file():
        pytest.skip("requires the pinned Ergo source")
    return export.Source(path)


@pytest.mark.parametrize("view", export.VIEWS)
def test_metadata_matches_pinned_rectangular_projection_headers(source, view):
    roles = source.block(1)
    core, experts = export.projections(roles, range(1))
    config, quant = export.view_metadata(view, source.config, roles, core, experts, {})
    assert config["model_type"] == source.config["model_type"] == "ergo"
    prefix = "layers.1."
    for stem, source_name, expert in (
        ("attention.wqkv", "attention.wqkv.weight", False),
        ("feed_forward.experts.0.up_proj", "feed_forward.up_proj", True),
        ("feed_forward.experts.0.down_proj", "feed_forward.down_proj", True),
    ):
        module, key = prefix + stem, prefix + source_name
        dtype, shape = source.inventory["specs"][key]
        if not expert and view == "original":
            assert quant["retained_native_tensors"][key] == dict(dtype=dtype, shape=list(shape))
            continue
        inputs, outputs = shape[1:] if expert else reversed(shape)
        width = 4 if expert else mc.mc_manifest.FILES[view][3]
        entry = quant["tensor_storage"][module]
        assert (entry["bits_per_weight"], entry["in_features"], entry["out_features"]) == (width, inputs, outputs)
        assert entry["stored_tensors"] == {
            module + ".trellis": dict(torch_dtype="int16", shape=[inputs // 16, outputs // 16, width * 16]),
            module + ".suh": dict(torch_dtype="float16", shape=[inputs]),
            module + ".svh": dict(torch_dtype="float16", shape=[outputs]),
            module + ".mul1": dict(torch_dtype="int32", shape=[]),
        }


@pytest.fixture
def guard_source(tmp_path):
    # Only filename, asset and range guards are exercised with this source.
    # Keep the checked-in fixture's physical header, payload and inventory.
    fixture = ROOT / "rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures/model.safetensors"

    class FixtureSource(export.Source):
        def __init__(self):
            self.path = tmp_path / "guard-source"
            self.path.mkdir()
            shard = self.path / fixture.name
            shutil.copyfile(fixture, shard)
            header, _ = mc.read_header(shard)
            specs = {name: spec for name, spec in header.items() if name != "__metadata__"}
            size = sum(s["data_offsets"][1] - s["data_offsets"][0] for s in specs.values())
            index = dict(metadata={"total_size": size}, weight_map=dict.fromkeys(specs, shard.name))
            (self.path / "model.safetensors.index.json").write_text(json.dumps(index))
            self.inventory = export.load_source_inventory(self.path, reviewed_payload_bytes=size,
                                                          reviewed_tensor_count=len(specs))
            self.roles = {name: recipe.TensorRole("native", tuple(s["shape"]), s["dtype"])
                          for name, s in specs.items()}
            self.config = {}

    return FixtureSource()


def test_codebook_pins_and_expert_bounds(tmp_path, guard_source):
    for identity in ({"codebook": "mcg"}, {"codebook_multiplier": mc.MCG}):
        with pytest.raises(ValueError, match="pinned MUL1 codebook"):
            export.DirectMCWriter(tmp_path / "output", guard_source, identity)
    writer = export.DirectMCWriter(tmp_path / "output", guard_source, {})
    for layer, start, stop in ((None, 0, 1), (0, 0, 1), (1, -1, 1), (1, 1, 1),
                              (1, 2, 1), (1, 0, recipe.EXPERTS + 1), (1, True, 2), (1, 0, 1.0)):
        with pytest.raises(ValueError, match="invalid Ergo expert batch"):
            writer.write_experts(layer, start, stop, {})
    assert writer.state["groups"] == {}


def test_finalize_requires_assets_and_rejects_source_asset_replacement(tmp_path, guard_source):
    writer = export.DirectMCWriter(tmp_path / "output", guard_source, {})
    required = {name: tmp_path / name for name in ("README.md", ".gitattributes", "per-module-errors.csv")}
    cases = [{k: v for k, v in required.items() if k != missing} for missing in required]
    for assets in [*cases, required | {"LICENSE.md": tmp_path / "replacement"}]:
        with pytest.raises(ValueError, match="Ergo finalization requires"):
            writer.finalize(assets=assets)
    assert not (writer.output / mc.mc_manifest.MANIFEST).exists()


def test_last_expert_resumes_after_retiring_packed_input(tmp_path, source):
    pytest.importorskip("torch")
    from quantization.tests.test_ernie55_export import encode_fixture

    start, stop = recipe.EXPERTS - 1, recipe.EXPERTS
    _, experts = export.projections(source.block(1), range(start, stop))
    packed_path = tmp_path / "expert.safetensors"
    refs = encode_fixture(packed_path, experts, 4)
    output = tmp_path / "output"
    writer = export.DirectMCWriter(output, source, {})
    first = writer.write_experts(1, start, stop, refs)
    assert first["complete"] and len(first["shards"]) == 1
    shard, = first["shards"]
    assert set(shard["names"]) == refs.keys()
    assert writer.write_experts(1, start, stop, refs) == first
    packed_path.unlink()
    resumed = export.DirectMCWriter(output, source, {})
    assert resumed.write_experts(1, start, stop, refs) == first
    assert sha256_file(output / shard["filename"]) == shard["receipt"]["sha256"]
    key = next(iter(refs))
    with pytest.raises(ValueError, match="group recovery entries differ"):
        resumed.write_experts(1, start, stop, refs | {key: (tmp_path / "elsewhere", key)})
