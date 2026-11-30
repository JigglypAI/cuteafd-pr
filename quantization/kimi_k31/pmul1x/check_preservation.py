"""CPU format/preservation regressions using the repository MC and Muse physical fixtures."""
import bisect
from collections import defaultdict
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import preservation as p

sys.path.insert(0, str(p.ROOT / "quantization"))
from stream_shard import repack

MUSE = p.ROOT / "rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures/model.safetensors"
MC_METADATA = p.ROOT / "scripts/tests/fixtures/mc-v1"
PREFIX = "model.language_model.layers.0."
CORE = "model.layers.0.self_attn.q_proj.weight"
SHARED = "model.embed_tokens.weight"
ROUTED = "model.layers.0.block_sparse_moe.experts.0.gate_proj.trellis"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixture(parent):
    mc = parent / "mc"
    shutil.copytree(MC_METADATA, mc)
    original = json.loads((mc / p.mc_manifest.MANIFEST).read_bytes())
    core = {}
    paths = defaultdict(dict)
    for variant in original["variants"]:
        core[variant["name"]] = variant["core_tensors"]
        index = mc / variant["index"]
        obj = json.loads(index.read_bytes())
        weights = obj["weight_map"]
        weights[ROUTED] = weights.pop("model.layers.0.mlp.experts.0.gate_proj.trellis")
        index.write_text(json.dumps(obj))
        for name, shard in weights.items():
            if name == CORE:
                source = PREFIX + "self_attn.k_proj.weight"
            elif name == SHARED:
                source = "model.language_model.embed_tokens.weight"
            else:
                # Opaque byte-preservation checks; no compact-weight numerics tested.
                source = PREFIX + "input_layernorm.weight"
            paths[shard][name] = MUSE, source
    for shard, names in paths.items():
        repack(names, mc / shard)
    manifest = p.mc_manifest.build(mc, source_repo=original["source"]["repo"],
                                   source_revision=original["source"]["revision"], core_tensors=core)
    (mc / p.mc_manifest.MANIFEST).write_text(json.dumps(manifest))
    shared = mc / "shared.safetensors"
    backing = shared.rename(parent / "linked-shared-blob")
    shared.symlink_to(backing)

    draft = parent / "draft"
    draft.mkdir()
    # These are private copies; corruption tests can never alter the repo fixture.
    shutil.copyfile(MUSE, draft / "model.safetensors")
    shutil.copyfile(MC_METADATA / "config.json", draft / "config.json")
    return mc, draft


def flip(path, name):
    with path.open("r+b") as stream:
        header, preamble = p.read_header(stream)
        offset = len(preamble) + header[name]["data_offsets"][0]
        stream.seek(offset)
        original = stream.read(1)[0]
        stream.seek(offset)
        stream.write(bytes([original ^ 1]))


def fp8_reference(raw, rows, cols):
    # Independent, deliberately scalar nearest-code search on real fixture bytes.
    # E4M3 normals/subnormals form a monotonic positive table through code 126.
    levels = [(code % 8 * 2**-9 if code < 8 else (1 + code % 8 / 8) * 2**(code // 8 - 7))
              for code in range(127)]
    fp32 = struct.Struct("<f")
    values = [struct.unpack("<f", struct.pack("<I", v << 16))[0] for (v,) in struct.iter_unpack("<H", raw)]
    coded, scales = bytearray(), bytearray()
    for first in range(0, rows, 128):
        end = min(first + 128, rows)
        grid = []
        for c in range(0, cols, 128):
            top = max(abs(v) for r in range(first, end) for v in values[r*cols+c:r*cols+c+128])
            packed = fp32.pack(top / 448 if top else 1)
            grid.append(fp32.unpack(packed)[0])
            scales.extend(packed)
        for r in range(first, end):
            for c in range(cols):
                n = fp32.unpack(fp32.pack(values[r*cols+c] / grid[c//128]))[0]
                hi = min(126, bisect.bisect_left(levels, abs(n)))
                lo = max(0, hi - 1)
                q = min((lo, hi), key=lambda code: (abs(abs(n) - levels[code]), code % 2))
                coded.append(q | (struct.pack("<f", n)[3] & 128))
        coded.extend(bytes((first + 128 - end) * cols))
    return hashlib.sha256(coded).hexdigest(), hashlib.sha256(scales).hexdigest()


class PreservationTest(unittest.TestCase):
    def test_snapshot_and_compare(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            mc, draft = fixture(folder)
            output = folder / "baseline.json"
            pins = {path.name: sha(path) for path in draft.iterdir()}
            def cli(command, *args):
                argv = ["preservation.py", command, "--mc-snapshot", str(mc), "--drafter-snapshot", str(draft)]
                with patch.object(sys, "argv", argv + list(map(str, args))), redirect_stdout(io.StringIO()):
                    p.main()

            with patch.object(p, "MC_MANIFEST_HASH", sha(mc / p.mc_manifest.MANIFEST)), patch.object(p, "DRAFT_FILES", pins):
                cli("snapshot", "--output", output)
                approved = sha(output)
                def check():
                    cli("compare", "--baseline", output, "--baseline-sha256", approved)

                receipt = p.baseline(output, approved)
                for view in p.mc_manifest.FILES:
                    self.assertEqual(receipt["views"][view][SHARED], "shared.safetensors")
                self.assertNotIn(ROUTED, receipt["tensors"]["shared.safetensors"])
                self.assertIn("fp8_compact", receipt["tensors"]["original.safetensors"][CORE])
                self.assertIn("lm_head.weight", receipt["drafter"]["tensors"])
                flip(mc / "shared.safetensors", ROUTED)
                check()  # Mixed shard rewritten only inside its retired range.
                with self.assertRaises(FileExistsError):
                    cli("snapshot", "--output", output)
                with self.assertRaisesRegex(ValueError, "protected output"):
                    cli("snapshot", "--output", mc / "baseline.json")
                with self.assertRaisesRegex(ValueError, "independent baseline"):
                    cli("compare", "--baseline", output, "--baseline-sha256", "0" * 64)
                for shard, tensor in [("shared.safetensors", SHARED), ("original.safetensors", CORE),
                                      ("core-k8.safetensors", CORE.replace(".weight", ".trellis")),
                                      ("core-k6.safetensors", CORE.replace(".weight", ".trellis"))]:
                    flip(mc / shard, tensor)
                    with self.assertRaisesRegex(ValueError, "differs from pinned baseline"):
                        check()
                    flip(mc / shard, tensor)

                mixed = mc / "shared.safetensors"
                original = mixed.read_bytes()
                for src, replacement in [(b'"BF16"', b'"F16" '), (b'[97,512]', b'[512,97]')]:
                    altered = original.replace(src, replacement)
                    self.assertNotEqual(original, altered)
                    mixed.write_bytes(altered)
                    with self.assertRaisesRegex(ValueError, "differs from pinned baseline"):
                        check()
                    mixed.write_bytes(original)
                config = mc / "config.k6.json"
                config.write_bytes(config.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "config.k6.json"):
                    check()
                config.write_bytes(config.read_bytes()[:-1])
                flip(draft / "model.safetensors", "lm_head.weight")
                with self.assertRaisesRegex(ValueError, "model.safetensors"):
                    check()
                with self.assertRaisesRegex(ValueError, "independent baseline"):
                    output.write_bytes(output.read_bytes() + b" ")
                    check()

    def test_derived_planes(self):
        with MUSE.open("rb") as stream, p.fp8_converter() as converter:
            header, preamble = p.read_header(stream)
            for source, name in [(PREFIX + "self_attn.k_proj.weight", CORE),
                                 ("lm_head.weight", "layer.self_attn.kv_a_proj_with_mqa.weight")]:
                spec = header[source]
                start, end = spec["data_offsets"]
                stream.seek(len(preamble) + start)
                raw = stream.read(end-start)
                result = p.tensor_hash(io.BytesIO(raw), name, spec, converter, None)
                fp8 = result["fp8_compact"]
                self.assertEqual((fp8["values_sha256"], fp8["scales_sha256"]),
                                 fp8_reference(raw, *spec["shape"]))
                self.assertEqual(result["sha256"], hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
