#!/usr/bin/env python3
"""Compare head-grouped attention on actual native local and global Ergo layer inputs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_windows import (
    admit_reference_memory,
    canonical,
    load_set,
    log_reference_cuda_memory,
    verify_snapshot,
)
from families.ergo import sources
from families.ergo.golden import Family, native_state_entry
from families.ergo.window_reference import FULL_ATTENTION_LIMIT, grouped_attention, independent_geometry


def bits_equal(expected, actual, operation):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(f"head-group {operation} shape or dtype differs")
    raw = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[expected.dtype]
    if not torch.equal(expected.contiguous().view(raw), actual.contiguous().view(raw)):
        raise ValueError(f"head-group {operation} differs from native bits")


@contextmanager
def memory_phase(q, label, additional_bytes):
    """Admit the next diagnostic temporaries after releasing unused CUDA blocks."""
    print(f"Ergo attention {label}: additional_bytes={additional_bytes}", flush=True)
    if q.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        log_reference_cuda_memory(torch.cuda, label + " start")
        admit_reference_memory(torch.cuda, additional_bytes)
        torch.cuda.reset_peak_memory_stats()
    yield
    if q.is_cuda:
        torch.cuda.synchronize()
        print(
            f"Ergo attention {label}: peak_allocated={torch.cuda.max_memory_allocated()} "
            f"peak_reserved={torch.cuda.max_memory_reserved()}",
            flush=True,
        )


def compare_segmented(vendor, module, q, k, v, mask, args, kwargs, label):
    """Compare independent native geometries with one full score bank live at a time."""
    official = vendor.eager_attention_forward
    group = module.num_key_value_groups
    batch, all_heads, tokens, _ = q.shape
    elements = batch * tokens * k.shape[-2]
    bf16 = q.element_size()
    if q.dtype != torch.bfloat16 or mask.dtype != torch.float32:
        raise ValueError("unexpected native attention score/mask precision")
    # Account for a repeated full K/V plus full-size output/concatenation.
    vectors = 3 * q.numel() * bf16

    def qk(query, key):
        return torch.matmul(query, vendor.repeat_kv(key, group).transpose(2, 3))

    with memory_phase(q, label + " full QK", elements * (all_heads + group) * bf16 + vectors):
        scores = qk(q, k)
        for idx in range(k.shape[1]):
            start, end = idx * group, (idx + 1) * group
            one_group = qk(q[:, start:end], k[:, idx : idx + 1])
            bits_equal(scores[:, start:end], one_group, "full 64-head QK")
            del one_group
        del scores

    # FP32 masked scores and softmax output plus the BF16 cast overlap inside
    # the pinned eager function (10 bytes/element). The stored probability
    # bank is allocated only after freeing the previous full QK allocation.
    with memory_phase(
        q, label + " group-8 probabilities and full PV", elements * (all_heads * bf16 + group * 10) + vectors
    ):
        probs = q.new_empty((batch, all_heads, tokens, k.shape[-2]))
        start = 0

        def store_probabilities(mod, query, key, value, attention_mask, *a, **kw):
            nonlocal start
            out, weights = official(mod, query, key, value, attention_mask, *a, **kw)
            end = start + query.shape[1]
            probs[:, start:end].copy_(weights)
            start = end
            return out, weights

        actual, _ = grouped_attention(store_probabilities)(module, q, k, v, mask, *args, **kwargs)
        if start != all_heads:
            raise ValueError("incomplete native probability bank")
        full_pv = torch.matmul(probs, vendor.repeat_kv(v, group)).transpose(1, 2).contiguous()
        bits_equal(full_pv, actual, "full 64-head PV")
        del full_pv, probs

    # Compare probabilities directly, with at most a 16-head group held. No
    # full bank is needed here, so the largest live score allocation shrinks.
    with memory_phase(q, label + " group-16 versus group-8", elements * 2 * group * 10 + vectors):

        def compare_subgroups(mod, query, key, value, attention_mask, *a, **kw):
            out16, weights16 = official(mod, query, key, value, attention_mask, *a, **kw)
            for sub in range(2):
                first, end = sub * group, (sub + 1) * group
                out8, weights8 = official(
                    mod,
                    query[:, first:end],
                    key[:, sub : sub + 1],
                    value[:, sub : sub + 1],
                    attention_mask,
                    *a,
                    **kw,
                )
                bits_equal(weights16[:, first:end], weights8, "attention probabilities")
                bits_equal(out16[:, :, first:end], out8, "16-head versus 8-head attention")
                del weights8, out8
            return out16, weights16

        independent, _ = grouped_attention(compare_subgroups, 2)(module, q, k, v, mask, *args, **kwargs)
        bits_equal(independent, actual, "16-head versus 8-head attention")
    return actual


def compare_attention(vendor, module, q, k, v, mask, args, kwargs, label, cpu_smoke):
    official = vendor.eager_attention_forward
    length = q.shape[-2]
    if length > FULL_ATTENTION_LIMIT:
        return (
            compare_segmented(vendor, module, q, k, v, mask, args, kwargs, label),
            "full-64-head-QK-PV-and-16-versus-8-head-attention",
        )
    start = 0
    with memory_phase(
        q,
        label + " direct 64-head",
        10 * q.shape[0] * q.shape[1] * length * k.shape[-2] + 3 * q.numel() * q.element_size(),
    ):
        expected, probabilities = official(module, q, k, v, mask, *args, **kwargs)

        def compare(mod, query, key, value, attention_mask, *a, **kw):
            nonlocal start
            out, weights = official(mod, query, key, value, attention_mask, *a, **kw)
            end = start + query.shape[1]
            bits_equal(probabilities[:, start:end], weights, "attention probabilities")
            start = end
            return out, weights

        actual, _ = grouped_attention(compare)(module, q, k, v, mask, *args, **kwargs)
        bits_equal(expected, actual, "full attention")
        del probabilities, actual
    if cpu_smoke:
        segmented = compare_segmented(vendor, module, q, k, v, mask, args, kwargs, label + " CPU path exercise")
        bits_equal(expected, segmented, "segmented CPU exercise versus full")
    return expected, "full-64-head"


def global_attention_layer(family):
    """Load only tensors reached by layer 3 before its eager attention returns."""
    with torch.device("meta"):
        layer = family.vendor.ErgoDecoderLayer(family.config, 3)
    state = dict(
        native_state_entry(key, family.checkpoint.load("layers.3." + key, native=True))
        for key in (
            "attention_norm.weight",
            "attention.wqkv.weight",
            "attention.q_norm.weight",
            "attention.k_norm.weight",
        )
    )
    # ErgoDecoderLayer reads this weight's dtype before attention. Map the actual
    # output tensor too, maintaining native BF16 module metadata.
    name = "attention.wo.weight"
    target, value = native_state_entry(name, family.checkpoint.load("layers.3." + name, native=True))
    state[target] = value
    layer.load_state_dict(state, strict=False, assign=True)
    return layer.eval()


def embeddings(family, cases):
    name = "tok_embeddings.weight"
    descriptor = family.checkpoint.descriptor(name)
    shard = family.checkpoint.index[name]
    start = family.checkpoint.header_offsets[shard] + descriptor["data_offsets"][0]
    width = 4 * sources.HIDDEN
    ids = {token for window, n in cases for token in window["tokens"][:n]}
    with (family.snapshot / shard).open("rb", buffering=0) as stream:
        rows = {token: os.pread(stream.fileno(), width, start + token * width) for token in sorted(ids)}
    if any(len(row) != width for row in rows.values()):
        raise ValueError("short native embedding read")
    states = []
    for window, n in cases:
        raw = bytearray(b"".join(rows[token] for token in window["tokens"][:n]))
        states.append(
            torch.frombuffer(raw, dtype=torch.float32).reshape(1, n, sources.HIDDEN).to(family.device)
        )
    return states, len(ids) * width


def save_inputs(destination, binding, cases, states, evidence):
    """Publish the real residual streams atomically after the precursor layers."""
    if destination.exists():
        raise ValueError("a saved attention-input directory already exists")
    pending = Path(tempfile.mkdtemp(prefix=destination.name + ".pending-", dir=destination.parent))
    entries = []
    for index, ((w, n), state) in enumerate(zip(cases, states, strict=True)):
        path = pending / f"window-{index}.bin"
        if state.shape != (1, n, sources.HIDDEN) or state.dtype != torch.float32:
            raise ValueError("unexpected residual dtype or shape")
        digest = hashlib.sha256()
        with path.open("xb") as file:
            for rows in state.split(128, dim=1):
                raw = rows.contiguous().cpu().numpy()
                digest.update(raw)
                raw.tofile(file)
            file.flush()
            os.fsync(file.fileno())
        entries.append(
            dict(
                window=w["id"],
                tokens_sha256=hashlib.sha256(canonical(w["tokens"][:n])).hexdigest(),
                length=n,
                shape=list(state.shape),
                dtype="<f4",
                sha256=digest.hexdigest(),
                bytes=path.stat().st_size,
            )
        )
    record = dict(
        schema="cuteafd.ergo.attention-inputs/1", binding=binding, entries=entries, local_evidence=evidence
    )
    with (pending / "manifest.json").open("xb") as f:
        f.write(canonical(record) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    from layer_major import sync_directory

    sync_directory(pending)
    pending.rename(destination)
    sync_directory(destination.parent)
    print(f"saved attention input manifest={sources.digest(destination/'manifest.json')}", flush=True)


def load_inputs(directory, binding, cases, device):
    import numpy as np

    record = json.loads((directory / "manifest.json").read_bytes())
    if record.get("schema") != "cuteafd.ergo.attention-inputs/1" or record.get("binding") != binding:
        raise ValueError("saved attention inputs have a different runtime, source or panel")
    evidence = record["local_evidence"]
    if len(record["entries"]) != len(cases) or len(evidence) != len(cases):
        raise ValueError("saved local evidence or residual coverage differs")
    states = []
    for index, ((w, n), entry, row) in enumerate(zip(cases, record["entries"], evidence, strict=True)):
        path = directory / f"window-{index}.bin"
        token_hash = hashlib.sha256(canonical(w["tokens"][:n])).hexdigest()
        expected_method = (
            "full-64-head" if n <= FULL_ATTENTION_LIMIT else "full-64-head-QK-PV-and-16-versus-8-head-attention"
        )
        if (
            row["layer"] != 0
            or row["window"] != w["id"]
            or row["length"] != n
            or row["tokens_sha256"] != token_hash
            or row["attention"] != "sliding_attention"
            or row["method"] != expected_method
            or entry["window"] != w["id"]
            or entry["tokens_sha256"] != token_hash
            or entry["length"] != n
            or entry["shape"] != [1, n, sources.HIDDEN]
            or entry["dtype"] != "<f4"
            or entry["bytes"] != path.stat().st_size
            or entry["bytes"] != 4 * n * sources.HIDDEN
        ):
            raise ValueError("wrong saved window, residual extent or local evidence")
        value = np.fromfile(path, dtype="<f4")
        if hashlib.sha256(value).hexdigest() != entry["sha256"] or not np.isfinite(value).all():
            raise ValueError("saved attention input integrity check failed")
        states.append(torch.from_numpy(value.reshape(entry["shape"])).to(device))
    return states, evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--cpu-smoke", action="store_true", help="512 real tokens in layer 0, checking both diagnostic paths"
    )
    p.add_argument(
        "--resume-global-inputs",
        type=Path,
        help="reuse verified real layer-2 residuals and their local evidence",
    )
    a = p.parse_args()
    if a.cpu_smoke and a.resume_global_inputs:
        p.error("a CPU smoke cannot resume a GPU qualification")
    panel = load_set(a.windows)
    snapshot = verify_snapshot(panel, a.snapshot)
    if not a.cpu_smoke and (
        list(torch.cuda.get_device_capability()) != [12, 1]
        or not os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256")
    ):
        raise ValueError("the Ergo attention proof requires the pinned Kakapo runtime")
    family = Family(a.snapshot, "cpu" if a.cpu_smoke else "cuda")
    family.configure()
    chosen = {w["id"]: w for w in panel["windows"]}
    maximum = max(panel["windows"], key=lambda w: len(w["tokens"]))
    feasible = max(
        (w for w in panel["windows"] if len(w["tokens"]) <= FULL_ATTENTION_LIMIT),
        key=lambda w: len(w["tokens"]),
    )
    cases = [(chosen["a00"], 512)]
    if not a.cpu_smoke:
        cases.extend(((feasible, len(feasible["tokens"])), (maximum, len(maximum["tokens"]))))
    if a.out.exists():
        raise ValueError("attention qualification output already exists")
    evidence = []
    input_directory = a.out.with_suffix(".global-inputs")
    if input_directory.exists() and not a.resume_global_inputs:
        raise ValueError("existing diagnostic inputs require explicit resume or a new output")
    binding = dict(
        set_sha256=panel["set_sha256"],
        snapshot_identity=snapshot,
        source_pin=family.provenance(),
        image_sha256=os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", ""),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        capability=[] if a.cpu_smoke else list(torch.cuda.get_device_capability()),
        completed_layer=0 if a.cpu_smoke else 2,
        cpu_smoke=a.cpu_smoke,
    )

    class ComparedGlobal(Exception):
        pass

    with torch.inference_mode():
        if a.resume_global_inputs:
            states, evidence = load_inputs(a.resume_global_inputs, binding, cases, family.device)
            embed_bytes = 0
            first_layer = 3
        else:
            states, embed_bytes = embeddings(family, cases)
            first_layer = 0
        official = family.vendor.eager_attention_forward
        for i in range(first_layer, 1 if a.cpu_smoke else 4):
            layer = global_attention_layer(family) if i == 3 else family.load_layer(i)
            for ix, (w, n) in enumerate(cases):

                if not a.cpu_smoke:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    log_reference_cuda_memory(torch.cuda, f"before layer {i} window {w['id']} length {n}")

                def check(module, q, k, v, mask, *args, **kwargs):
                    # Temporarily restore the actual vendor function inside the comparison.
                    with patch.object(family.vendor, "eager_attention_forward", official):
                        out, method = compare_attention(
                            family.vendor,
                            module,
                            q,
                            k,
                            v,
                            mask,
                            args,
                            kwargs,
                            f"layer {i} window {w['id']} length {n}",
                            a.cpu_smoke,
                        )
                    if not torch.isfinite(out).all():
                        raise ValueError("nonfinite attention output")
                    row = dict(
                        layer=i,
                        attention=family.config.layer_types[i],
                        window=w["id"],
                        length=n,
                        tokens_sha256=hashlib.sha256(canonical(w["tokens"][:n])).hexdigest(),
                        method=method,
                        output_sha256=hashlib.sha256(
                            out.contiguous().view(torch.uint8).cpu().numpy()
                        ).hexdigest(),
                    )
                    evidence.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    if i == 3:
                        raise ComparedGlobal
                    return out, None

                ctx = (
                    patch.object(family.vendor, "eager_attention_forward", check)
                    if i in (0, 3)
                    else independent_geometry(family.vendor, n)
                )
                with ctx:
                    try:
                        states[ix] = family.forward(layer, i, states[ix], {})[0]
                    except ComparedGlobal:
                        pass
            family.release_layer(layer)
            del layer
            if i == binding["completed_layer"]:
                save_inputs(input_directory, binding, cases, states, evidence)
                if a.cpu_smoke:
                    loaded, _ = load_inputs(input_directory, binding, cases, family.device)
                    bits_equal(states[0], loaded[0], "saved true CPU residual round trip")
            if not a.cpu_smoke:
                torch.cuda.empty_cache()
    result = dict(
        schema="cuteafd.ergo.head-group-attention/1",
        cpu_smoke=a.cpu_smoke,
        set_sha256=panel["set_sha256"],
        snapshot_identity=snapshot,
        source_pin=family.provenance(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        evidence=evidence,
        capability=[] if a.cpu_smoke else list(torch.cuda.get_device_capability()),
        image_sha256=os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", ""),
        attention_code_sha256=sources.digest(Path(__file__).with_name("window_reference.py")),
        probe_code_sha256=sources.digest(__file__),
        logical_payload_bytes=embed_bytes + family.checkpoint.read_bytes,
        global_input_manifest_sha256=sources.digest(
            (a.resume_global_inputs or input_directory) / "manifest.json"
        ),
    )
    with a.out.open("xb") as stream:
        stream.write(canonical(result) + b"\n")


if __name__ == "__main__":
    main()
