"""Offline format tests using greedy test fixtures from three named Moonshot projections.

In the CPU dev image (scripts/build/cuteafd-dev.sh cpu), run with --oracle
PUBLIC_EXLR8_CHECKOUT and --fixtures DIR containing the three r2-full-*.npz
files. Uses two routed expert slots, production W1/W3/W2 dimensions. No release
weights, re-encoding, model import, or quality measurement.
"""
import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
from safetensors import safe_open
import torch
import xxhash

import extract_expert
from public_oracle import PINS, load_oracle, load_writer
from release_inventory import HIDDEN, INTERMEDIATE, JOB, REVISION, SOURCE, WEIGHTS_ID, release_lock
from transfer_io import atomic_output, regular_file

# These hashes bind each complete test input independently of its own metadata.
FIXTURES = {
    "gate": ("w1", "86c2b16f06f5f574f02f6ea9bcd1d39b2e03e6e58a089c93985bf8f8c52fdd4a"),
    "up": ("w3", "a1201dc9d4599d06c66a886d7024a8b458ca2504a919f0327bea0c16ff1054e4"),
    "down": ("w2", "ee23841f337280345a489e7c919746e4aaffec3d3d2d78973111f594234feb36"),
}
PREFIX = "language_model.model.layers."
NAMES = {"gate": "block_sparse_moe.experts.{e}.w1", "up": "block_sparse_moe.experts.{e}.w3",
         "down": "block_sparse_moe.experts.{e}.w2"}
GOLDEN_RELEASE = {
    "single": ["89c26a3ed7ac81b50ed96a52fb580c885c88ded782f474886aa83e2b5c5ebf7b",
               "b5c2f553d089f624b2966d7001ff43a093396ec3f757f3e08c4737231c152a7d"],
    "mixed": ["badc9584448a4e16d32e2d65fdf12dd778638d81828f1ad2e5e0bb9cffd6d3ca",
              "447042d6dc5268b20be60934c6be5e3aba777b1abab37d2be2d6aeaa73bf90d9"],
}
BOOK = "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16"
OTHER = "mcg 0xCBAC1FED, E4M3 rounding"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def named_inputs(root):
    result = {}
    for proj, (target, checksum) in FIXTURES.items():
        path = root / f"r2-full-{target}.npz"
        assert sha(path) == checksum
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["identity"]))
            assert meta["kind"] == "greedy MXFP4 source slice"
            assert meta["tensor"] == PREFIX + "1." + NAMES[proj].format(e=0)
            su, sv = f["su"].astype("float16"), f["sv"].astype("float16")
            grid = f["raw"].view("<i2").reshape(len(su)//16, len(sv)//16, 32)
            # The public format shares one sign vector for each hidden side.
            # Derive these test sides from the source scales and keep raw tiles.
            hidden, channel = (sv, su) if proj == "down" else (su, sv)
            result[proj] = (grid, channel, abs(hidden[::128]), np.sign(hidden).astype("int8"))
    assert len({hashlib.sha256(v[0]).digest() for v in result.values()}) == 3
    return result


def write_example(root, api, inputs, mixed):
    files = root / "experts"
    files.mkdir()
    idx, k2 = [files / f"exlr8-layer-001.{s}.safetensors" for s in ("index", "k2")]
    meta = dict(format="exlr8-v4", layer="1", hidden_size=str(HIDDEN), moe_intermediate_size=str(INTERMEDIATE),
                n_routed_experts="2", tensor_prefix=PREFIX, expert_names=json.dumps(NAMES),
                pad_halves="true" if mixed else "false", codebook="mix" if mixed else BOOK)
    meta["codebooks"] = OTHER + "; " + BOOK if mixed else BOOK
    code = "mix" if mixed else "pmul1x-f16"
    arrays, table, checksums = {}, [], []
    ids = np.array([1, 0], dtype="uint8")
    if mixed:
        arrays["trellis.codebook"] = ids
    sides = {"signs.in": inputs["gate"][3], "signs.out": inputs["down"][3]}
    for proj, (grid, channel, block, _) in inputs.items():
        suffix, bs = ("suh", "sv_block") if proj == "down" else ("svh", "su_block")
        sides[f"k2.{proj}.{suffix}"] = np.stack([channel, -channel])
        sides[f"k2.{proj}.{bs}"] = np.stack([block, -block])
        units = api._tile_halves(proj, grid, HIDDEN, INTERMEDIATE)
        size, stride = HIDDEN * 32, (2 * 65536 if mixed else HIDDEN * 32)
        payload = b"".join(unit + bytes(stride-size) for unit in units)
        name = f"trellis.{proj}.{code}"
        arrays[name] = np.frombuffer(payload * 2, dtype="uint8")
        check = []
        for expert in range(2):
            for u, data in enumerate(units):
                h = xxhash.xxh64(data)
                h.update(sides[f"k2.{proj}.{suffix}"][expert, 128*u:128*(u+1)])
                h.update(sides[f"k2.{proj}.{bs}"][expert])
                if mixed:
                    h.update(ids[expert:expert+1])
                check.append(h.intdigest())
        checksums.append(np.array(check, dtype="<u8").reshape(2, -1))
        table.append(name)
    def write(path, values, metadata):
        defs = [(name, api.DTYPES[array.dtype], array.shape) for name, array in values.items()]
        writer = api._SafetensorsWriter(path, defs, metadata)
        offsets = {name: writer.data_start + off for name, off, _ in writer.layout}
        for name, array in values.items():
            writer.tensor(name, array.tobytes(order="C"))
        writer.close()
        return offsets

    offsets = write(k2, arrays, dict(meta, contents="trellis", k="2", gate_up_order="grouped", down_order="item128"))
    units = INTERMEDIATE // 128
    order = np.arange(2 * units).reshape(2, units) * stride
    sides["k2.index"] = np.stack([np.stack((offsets[name]+order, np.full_like(order, size)), axis=-1)
                                   for name in table], axis=1)
    sides["k2.checksum"] = np.stack(checksums, axis=1)
    write(idx, sides, dict(meta, contents="index", experts="0-1", widths="2", shared_widths=""))
    return idx, k2


def save_lock(root, files):
    data = dict(schema="cuteafd.generated-k2-format-witness/1", job=JOB, source_repo=SOURCE,
                source_revision=REVISION, weights_id=WEIGHTS_ID, release_repo="generated/format-test",
                release_revision="0"*40, names=dict(tensor_prefix=PREFIX, expert_names=NAMES),
                sizes={str(p.relative_to(root)): p.stat().st_size for p in files},
                sha256={str(p.relative_to(root)): sha(p) for p in files})
    path = root / "proposed-test-lock.json"
    path.write_text(json.dumps(data, sort_keys=True))
    return path, data


def inspect_stage(output, root, inputs, ref):
    source = ref.ExpertLayer(str(root), 1)
    source.trellis_file(2)
    with safe_open(output, framework="pt", device="cpu") as stage:
        assert len(stage.keys()) == 9 and stage.metadata()["format"] == "cuteafd.generated-k2-stage/1"
        assert json.loads(stage.metadata()["source"])["schema"] == "cuteafd.generated-k2-format-witness/1"
        for proj, (grid, channel, block, _) in inputs.items():
            name = PREFIX + "1." + NAMES[proj].format(e=0)
            tiles = stage.get_tensor(name + ".trellis")
            np.testing.assert_array_equal(tiles.numpy(), grid)
            sign = inputs["down" if proj == "down" else "gate"][3]
            hidden = np.repeat(block, 128) * sign
            su, sv = stage.get_tensor(name+".suh"), stage.get_tensor(name+".svh")
            for tensor, side in zip((su, sv), (channel, hidden) if proj == "down" else (hidden, channel)):
                np.testing.assert_array_equal(tensor.numpy().view("int16"), side.view("int16"))
            # Public reader independently decodes the named projection of the
            # generated release. Compare first and last unit with the staged grid.
            for u in (0, INTERMEDIATE//128-1):
                c = slice(128*u, 128*(u+1))
                part = tiles[8*u:8*(u+1), :] if proj == "down" else tiles[:, 8*u:8*(u+1)]
                k, n = part.shape[:2]
                raw = part.contiguous().view(torch.uint8).reshape(-1, 64)
                decoded = ref.decode_tiles(raw, 2, "pmul1x-f16").reshape(k,n,16,16).permute(0,2,1,3).reshape(k*16,n*16)
                actual = ref.reconstruct(decoded, su[c] if proj == "down" else su, sv if proj == "down" else sv[c])
                assert torch.equal(actual, source.half(0, proj, u, 2, verify=True)), name


def refuses(fn, match):
    try:
        fn()
    except (ValueError, KeyError, OSError, SystemExit) as error:
        if match.lower() not in str(error).lower():
            raise
    else:
        raise AssertionError(f"accepted invalid input: {match}")


def atomic_faults(root):
    target = root / "atomic.safetensors"
    data = b"verified bytes"
    for step in ("write", "file_sync", "pre_link", "post_link", "dir_sync"):
        child = os.fork()
        if child == 0:
            sync, link = os.fsync, os.link
            def kill_at_sync(fd):
                if step == "file_sync" or (step == "dir_sync" and os.path.isdir(f"/proc/self/fd/{fd}")):
                    os._exit(55)
                sync(fd)
            def kill_at_link(src, dst):
                if step == "pre_link":
                    os._exit(55)
                link(src, dst)
                if step == "post_link":
                    os._exit(55)
            with mock.patch("transfer_io.os.fsync", kill_at_sync), mock.patch("transfer_io.os.link", kill_at_link):
                with atomic_output(target) as pending:
                    pending.write_bytes(data)
                    if step == "write":
                        os._exit(55)
            os._exit(1)
        assert os.waitpid(child, 0)[1] == 55 << 8
        assert target.exists() == (step in ("post_link", "dir_sync"))
        if target.exists():
            assert target.read_bytes() == data
            target.unlink()
        assert list(root.glob("*.safetensors")) == []
    with mock.patch("transfer_io.os.fsync", side_effect=OSError(errno.ENOSPC, "full disk")):
        def full_disk():
            with atomic_output(target) as pending:
                pending.write_bytes(data)
        refuses(full_disk, "full disk")
    assert not target.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = named_inputs(args.fixtures)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Untracked adjacent modules, package init and compiled bytecode must
        # never run. Source changes, including to the writer, must fail closed.
        oracle = work / "public-code"
        for relative in PINS:
            dst = oracle / relative
            dst.parent.mkdir(parents=True)
            shutil.copyfile(args.oracle / relative, dst)
            (dst.parent / "xxhash.py").write_text("raise AssertionError('shadow import')")
            (dst.parent / "__init__.py").write_text("raise AssertionError('unverified init')")
            (dst.parent / "__pycache__").mkdir()
            (dst.parent / "__pycache__" / (dst.stem + "." + sys.implementation.cache_tag + ".pyc")).write_bytes(b"bad pyc")
        ref, api = load_oracle(oracle), load_writer(oracle)
        for relative, load in zip(PINS, (load_oracle, load_writer)):
            source = oracle / relative
            old = source.read_bytes()
            source.write_bytes(old + b"\n# changed")
            refuses(lambda: load(oracle), "untrusted public EXLR8")
            source.write_bytes(old)
        atomic_faults(work)
        for mixed in (False, True):
            root = work / ("mixed" if mixed else "single")
            root.mkdir()
            files = write_example(root, api, inputs, mixed)
            assert [sha(p) for p in files] == GOLDEN_RELEASE[root.name]
            lock, manifest = save_lock(root, files)
            output = work / f"{root.name}.safetensors"
            script = str(Path(extract_expert.__file__).resolve())
            def cli(target, **overrides):
                options = dict(oracle=oracle, release=root, release_manifest=lock, release_manifest_sha256=sha(lock),
                               layer=1, expert=0, output=target)
                options.update(overrides)
                return [script, "--format-witness", *[s for key,val in options.items()
                        for s in ("--"+key.replace("_","-"), str(val))]]
            subprocess.run([sys.executable, *cli(output)], check=True)
            inspect_stage(output, root, inputs, ref)
            invalid = work / "invalid.safetensors"
            def reject(match, target=invalid, **overrides):
                with mock.patch.object(sys, "argv", cli(target, **overrides)):
                    refuses(extract_expert.main, match)
                assert not invalid.exists()
            reject(str(output), target=output)
            reject("untrusted Kimi", release_manifest_sha256="a"*64)
            reject("outside verified layer", expert=2)
            reject("002", layer=2)
            if mixed:
                reject("expert selects mcg", expert=1)
            else:
                with mock.patch.object(sys, "argv", [v for v in cli(invalid) if v != "--format-witness"]):
                    refuses(extract_expert.main, "origin")
            original = lock.read_bytes()
            for bad, why in ((dict(manifest, source_revision="a"*40), "origin"),
                             (dict(manifest, names=dict(tensor_prefix=PREFIX, expert_names=dict(NAMES,
                              up=NAMES["gate"], gate=NAMES["up"]))), "swapped")):
                lock.write_text(json.dumps(bad))
                reject(why)
            lock.write_bytes(original.replace(b'{', b'{"job":"duplicate",', 1))
            reject("duplicate")
            lock.write_bytes(original)
            for path in files:
                saved = path.with_suffix(".saved")
                path.rename(saved)
                reject("No such file")
                path.symlink_to(saved)
                reject("symbolic links")
                path.unlink()
                os.link(saved, path)
                reject("multiple hard links")
                path.unlink()
                path.write_bytes(saved.read_bytes()[:-1])
                reject("size mismatch")
                path.write_bytes(saved.read_bytes())
                with path.open("r+b") as stream:
                    stream.seek(-1, 2)
                    byte = stream.read(1)
                    stream.seek(-1, 2)
                    stream.write(bytes([byte[0]^1]))
                reject("digest mismatch")
                saved.replace(path)
                # Re-sign the public fixture after swapping the same-size names
                # in this file only. A trust digest alone would accept it.
                body = path.read_bytes()
                path.write_bytes(body.replace(b'.{e}.w1', b'.{e}.wX').replace(b'.{e}.w3', b'.{e}.w1').replace(b'.{e}.wX', b'.{e}.w3'))
                save_lock(root, files)
                reject("mapping differs")
                path.write_bytes(body)
                lock.write_bytes(original)
            # Re-sign a genuine index after changing its offset or checksum.
            # The byte mapping and unit integrity checks must still reject it.
            idx = ref.SafeFile(str(files[0]))
            for field, expected in (("k2.index", "outside"), ("k2.checksum", "XXH64 mismatch")):
                offset = idx.start + idx.header[field]["data_offsets"][0]
                with files[0].open("r+b") as target:
                    target.seek(offset)
                    byte = target.read(1)
                    target.seek(offset)
                    target.write(bytes([byte[0]^1]))
                save_lock(root, files)
                reject(expected)
                with files[0].open("r+b") as target:
                    target.seek(offset)
                    target.write(byte)
                lock.write_bytes(original)
            # Replace all three source paths after their descriptors are opened.
            # The approved manifest and both hashed files must still be used.
            @contextmanager
            def replace_after_open(path):
                with regular_file(path) as stream:
                    Path(path).rename(str(path)+".original")
                    Path(path).write_bytes(b"substituted")
                    yield stream
            with mock.patch("verified_release.regular_file", replace_after_open):
                argv = cli(invalid)
                with mock.patch.object(sys, "argv", argv):
                    extract_expert.main()
            for path in (*files, lock):
                Path(str(path)+".original").replace(path)
            inspect_stage(invalid, root, inputs, ref)
            invalid.unlink()
            print(json.dumps(dict(generated=root.name, fixture_hashes=FIXTURES, source_pins=PINS,
                                  example_sha256=manifest["sha256"], verified_units=72, decoded_units=6)))
        refuses(lambda: release_lock({"release": None}, {}, {}), "not published")
    print("All generated-format, named-decode, provenance and atomic publication checks passed.")


if __name__ == "__main__":
    main()
