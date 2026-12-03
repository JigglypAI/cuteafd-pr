"""Validate the distinct Ergo independent-window reference evidence without Torch."""

import hashlib
import re
from pathlib import Path

from families.ergo import sources

GEOMETRY = "independent-windows"
PROOF_KEY = "independent_windows"
FULL_ATTENTION_LIMIT = 8448
RAW_SHA = re.compile(r"[0-9a-f]{64}")


def token_hash(tokens):
    from fidelity_windows import canonical

    return hashlib.sha256(canonical(tokens)).hexdigest()


def qualification_cases(manifest):
    windows = manifest["windows"]
    a00 = next(w for w in windows if w["id"] == "a00")
    feasible = max(
        (w for w in windows if len(w["tokens"]) <= FULL_ATTENTION_LIMIT), key=lambda w: len(w["tokens"])
    )
    longest = max(windows, key=lambda w: len(w["tokens"]))
    return [(a00, 512), (feasible, len(feasible["tokens"])), (longest, len(longest["tokens"]))]


def validate_attention(receipt, manifest, identity, pins):
    if (
        manifest.get("family") != "ergo"
        or manifest.get("checkpoint") != sources.CHECKPOINT
        or identity.get("snapshot_revision") != sources.REVISION
        or receipt.get("schema") != "cuteafd.ergo.head-group-attention/1"
        or receipt.get("cpu_smoke") is not False
        or receipt.get("set_sha256") != manifest["set_sha256"]
        or receipt.get("snapshot_identity") != identity
        or receipt.get("source_pin") != pins
        or receipt.get("capability") != [12, 1]
        or not RAW_SHA.fullmatch(receipt.get("image_sha256", "").removeprefix("sha256:"))
        or receipt.get("attention_code_sha256")
        != sources.digest(Path(__file__).with_name("window_reference.py"))
        or receipt.get("probe_code_sha256") != sources.digest(Path(__file__).with_name("qualify_attention.py"))
    ):
        raise ValueError("invalid or differently bound Ergo head-group attention receipt")
    expected = []
    for layer, kind in ((0, "sliding_attention"), (3, "full_attention")):
        for window, n in qualification_cases(manifest):
            method = (
                "full-64-head"
                if n <= FULL_ATTENTION_LIMIT
                else "full-64-head-QK-PV-and-16-versus-8-head-attention"
            )
            expected.append((layer, kind, window["id"], n, token_hash(window["tokens"][:n]), method))
    actual = []
    fields = ("layer", "attention", "window", "length", "tokens_sha256", "method")
    for row in receipt.get("evidence", []):
        if not RAW_SHA.fullmatch(row.get("output_sha256", "")):
            raise ValueError("missing Ergo raw attention output hash")
        actual.append(tuple(row.get(k) for k in fields))
    if actual != expected or len(set(expected)) != 6 or max(row[3] for row in expected) <= FULL_ATTENTION_LIMIT:
        raise ValueError("incomplete pinned local/global Ergo attention comparison")


def validate_reference(meta, manifest):
    identity = meta["snapshot_identity"]
    proof = meta.get(PROOF_KEY, {})
    if (
        meta.get("geometry") != GEOMETRY
        or any(k in meta for k in ("prefix_qualification", "official_full", "fixed_rows", "official_forward"))
        or meta.get("attention") != "eager"
        or meta.get("use_cache") is not False
        or meta.get("mtp") is not False
        or proof.get("schema") != "cuteafd.ergo.independent-windows/1"
        or proof.get("completed_layers") != sources.LAYERS
        or proof.get("set_sha256") != manifest["set_sha256"]
        or proof.get("snapshot_identity") != identity
        or proof.get("cross_window_state_reuse") is not False
        or proof.get("cross_shape_prefix_invariance") is not False
        or proof.get("native_full_length_head") is not True
    ):
        raise ValueError("invalid independent-window Ergo provenance")
    validate_attention(proof.get("attention_qualification", {}), manifest, identity, meta.get("source_pin"))
    expected = {
        w["id"]: {
            "tokens": len(w["tokens"]),
            "tokens_sha256": token_hash(w["tokens"]),
            "query_heads_per_call": sources.HEADS if len(w["tokens"]) <= FULL_ATTENTION_LIMIT else 8,
        }
        for w in manifest["windows"]
    }
    if proof.get("windows") != expected or {w.get("vocab") for w in meta.get("windows", [])} != {sources.VOCAB}:
        raise ValueError("independent Ergo window or vocabulary inventory differs")
    anchor = proof.get("official_anchor", {})
    a00 = qualification_cases(manifest)[0][0]
    if (
        anchor.get("tokens_sha256") != token_hash(a00["tokens"][:512])
        or anchor.get("tokens") != 512
        or anchor.get("head_rows") != 512
        or not RAW_SHA.fullmatch(anchor.get("original_hidden_sha256", ""))
        or anchor.get("original_hidden_sha256") != anchor.get("actual_hidden_sha256")
        or not RAW_SHA.fullmatch(anchor.get("recomputed_logits_sha256", ""))
        or anchor.get("recomputed_logits_sha256") != anchor.get("actual_logits_sha256")
    ):
        raise ValueError("independent Ergo native geometry anchor differs")
    return sources.VOCAB
