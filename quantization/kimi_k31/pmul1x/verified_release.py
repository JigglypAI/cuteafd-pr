"""Load one approved EXLR8 layer into a private, authenticated reader snapshot."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import tempfile

from release_inventory import (EXPERTS, HIDDEN, INTERMEDIATE, JOB, SOURCE, REVISION,
                               WEIGHTS_ID, checked_names)
from transfer_io import parse_json, regular_file


@contextmanager
def release_file(path):
    with regular_file(path) as stream:
        if os.fstat(stream.fileno()).st_nlink != 1:
            raise ValueError(f"release file has multiple hard links: {path}")
        yield stream


@contextmanager
def verified_layer(args, ref, scratch):
    with release_file(args.release_manifest) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != args.release_manifest_sha256:
        raise ValueError("untrusted Kimi release manifest digest")
    manifest = parse_json(data)
    fixture = getattr(args, "format_witness", False)
    schema = "cuteafd.generated-k2-format-witness/1" if fixture else "cuteafd.kimi-release-lock/1"
    expected = dict(schema=schema, job=JOB, source_repo=SOURCE, source_revision=REVISION, weights_id=WEIGHTS_ID)
    if (any(manifest.get(key) != value for key, value in expected.items())
            or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("release_revision", ""))
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", manifest.get("release_repo", ""))):
        raise ValueError("manifest origin differs from requested Kimi source")
    names = checked_names(manifest["names"])
    origin = {key: manifest[key] for key in ("release_repo", "release_revision", *expected)}
    origin["names"] = names
    origin["files"] = {}
    with tempfile.TemporaryDirectory(prefix=".pmul-verified-", dir=scratch) as directory:
        root = Path(directory)
        (root / "experts").mkdir(mode=0o700)
        for suffix in ("index", "k2"):
            name = f"experts/exlr8-layer-{args.layer:03d}.{suffix}.safetensors"
            size, wanted = manifest["sizes"][name], manifest["sha256"][name]
            if type(size) is not int or size < 1 or not re.fullmatch("[0-9a-f]{64}", wanted):
                raise ValueError(f"invalid trusted size or digest: {name}")
            digest = hashlib.sha256()
            # Public SafeFile opens its path on every read. Snapshot exactly the
            # bytes hashed from one fd, with an operator-owned private directory.
            with release_file(args.release / name) as src, (root / name).open("xb") as dst:
                if os.fstat(src.fileno()).st_size != size:
                    raise ValueError(f"release size mismatch: {name}")
                remaining = size
                while remaining:
                    chunk = src.read(min(remaining, 4 << 20))
                    if not chunk:
                        raise ValueError(f"truncated release file: {name}")
                    digest.update(chunk)
                    dst.write(chunk)
                    remaining -= len(chunk)
                if src.read(1) or digest.hexdigest() != wanted:
                    raise ValueError(f"release digest mismatch: {name}")
                os.fchmod(dst.fileno(), 0o400)
            origin["files"][name] = wanted
        layer = ref.ExpertLayer(str(root), args.layer, "cpu")
        store, _, _ = layer.trellis_file(2)
        count = 2 if fixture else EXPERTS
        if (layer.E != count or (layer.H, layer.U * 128) != (HIDDEN, INTERMEDIATE)
                or layer.index.meta.get("experts") != f"0-{count-1}" or 2 not in layer.widths):
            raise ValueError("unexpected routed Kimi geometry or expert range")
        for file in (layer.index, store):
            meta = file.meta
            if (meta.get("format") != "exlr8-v4" or meta.get("layer") != str(args.layer)
                    or meta.get("tensor_prefix") != names["tensor_prefix"]
                    or parse_json(meta["expert_names"]) != names["expert_names"]
                    or meta.get("hidden_size") != str(HIDDEN) or meta.get("n_routed_experts") != str(count)
                    or meta.get("moe_intermediate_size") != str(INTERMEDIATE)):
                raise ValueError("release layer identity or named projection mapping differs from approved lock")
        if (store.meta.get("k") != "2" or store.meta.get("gate_up_order") != "grouped"
                or store.meta.get("down_order") != "item128" or store.meta.get("pad_halves") not in ("true", "false")
                or layer.index.meta.get("pad_halves") != store.meta["pad_halves"]):
            raise ValueError("unexpected K2 unit storage order")
        yield layer, origin
