"""Memory-bounded pinned Ergo attention for independent, full-length text windows."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from families.ergo import sources
from families.ergo.window_proof import FULL_ATTENTION_LIMIT

# All 46 short windows of the native Ergo panel can use the original 64-head call.
# At the 15,325-token maximum, the pinned eager function's full attention scores
# and softmax temporaries alone exceed GB10 unified memory.


def grouped_attention(official, kv_heads_per_call=1):
    """Call the unchanged eager function on whole GQA groups, keeping every token."""
    if kv_heads_per_call < 1 or sources.KV_HEADS % kv_heads_per_call:
        raise ValueError("a head call must contain a whole number of native GQA groups")

    def attention(module, query, key, value, attention_mask, *args, **kwargs):
        group = module.num_key_value_groups
        if (
            module.training
            or kwargs.get("dropout", 0.0)
            or group != sources.HEADS // sources.KV_HEADS
            or query.shape[1] != sources.HEADS
            or key.shape[1] != sources.KV_HEADS
            or key.shape != value.shape
            or attention_mask is None
            or attention_mask.shape[1] != 1
        ):
            raise ValueError("unsupported pinned Ergo eager attention geometry")
        outputs = []
        for k in range(0, sources.KV_HEADS, kv_heads_per_call):
            stop = k + kv_heads_per_call
            output, weights = official(
                module,
                query[:, k * group : stop * group],
                key[:, k:stop],
                value[:, k:stop],
                attention_mask,
                *args,
                **kwargs
            )
            outputs.append(output)
            del weights
        return torch.cat(outputs, dim=2), None

    return attention


@contextmanager
def independent_geometry(vendor, tokens):
    if tokens <= FULL_ATTENTION_LIMIT:
        yield
    else:
        with patch.object(vendor, "eager_attention_forward", grouped_attention(vendor.eager_attention_forward)):
            yield


class IndependentWindows:
    """Private native-window run with a saved official trajectory and real attention evidence."""

    anchor_id = "__ergo_official_anchor__"

    def __init__(self, args, family, manifest, identity):
        import json
        import os
        from families.ergo.window_proof import qualification_cases, token_hash, validate_attention

        self.manifest = manifest
        self.identity = identity
        self.receipt = json.loads(args.attention_receipt.read_bytes())
        validate_attention(self.receipt, manifest, identity, family.provenance())
        if (
            self.receipt["image_sha256"] != os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256")
            or self.receipt["torch"] != torch.__version__
            or self.receipt["cuda"] != torch.version.cuda
        ):
            raise ValueError("independent windows require the qualified attention runtime")
        source, n = qualification_cases(manifest)[0]
        self.anchor = {
            **source,
            "id": self.anchor_id,
            "tokens": source["tokens"][:n],
            "score_from": 1,
            "roles": ["ctx"] * n,
        }
        if any(w["id"] == self.anchor_id for w in manifest["windows"]):
            raise ValueError("reserved independent-window anchor ID in panel")
        baseline = json.loads(args.official_anchor_state.read_bytes())
        self.bindings = {
            "attention_receipt_sha256": sources.digest(args.attention_receipt),
            "official_anchor_state_sha256": sources.digest(args.official_anchor_state),
        }
        binding = baseline["binding"]
        if (
            baseline["layer"] != sources.LAYERS - 1
            or binding["snapshot_identity"] != identity
            or binding["image_sha256"] != self.receipt["image_sha256"]
            or binding["torch"] != torch.__version__
            or binding["arithmetic"] != family.configure()
            or binding["compute_capability"] != [12, 1]
            or binding["windows"].get("official_short") != token_hash(self.anchor["tokens"])
            or binding["source_pin"].get("transformers_files") != sources.TRANSFORMERS_FILES
        ):
            raise ValueError("saved official window differs from the native anchor")
        root = args.official_anchor_state.parent.resolve()
        blob = baseline["windows"]["official_short"]["hidden"]
        self.anchor_path = (root / blob["path"]).resolve()
        self.anchor_sha = blob["sha256"]
        if (
            not self.anchor_path.is_relative_to(root)
            or blob["shape"] != [1, 512, sources.HIDDEN]
            or blob["dtype"] != "<f4"
            or self.anchor_path.stat().st_size != 512 * sources.HIDDEN * 4
            or sources.digest(self.anchor_path) != self.anchor_sha
        ):
            raise ValueError("original native anchor bytes differ")

    def work_bytes(self, family, tokens):
        heads = sources.HEADS if tokens <= FULL_ATTENTION_LIMIT else sources.HEADS // sources.KV_HEADS
        return family.work_bytes(tokens) + tokens * tokens * 4 * 3 * heads

    def compare_anchor(self, family, hidden, state, out):
        import hashlib
        import numpy as np
        from families.ergo.window_proof import token_hash

        current = state.latest["windows"][self.anchor_id]["hidden"]
        if current["sha256"] != self.anchor_sha:
            raise ValueError("independently propagated window differs from the saved official hidden state")
        raw = np.fromfile(self.anchor_path, dtype="<f4").reshape(512, sources.HIDDEN)
        saved = family.official_final(torch.from_numpy(raw).to(family.device)).float().cpu().numpy()
        actual = family.official_final(hidden[0]).float().cpu().numpy()
        ref_hash = hashlib.sha256(saved).hexdigest()
        actual_hash = hashlib.sha256(actual).hexdigest()
        if ref_hash != actual_hash or not np.isfinite(actual).all():
            raise ValueError("native full-length anchor head differs from recomputed official state logits")
        out.mkdir(exist_ok=True)
        raw.tofile(out / "original-hidden.bin")
        hidden.float().contiguous().cpu().numpy().tofile(out / "actual-hidden.bin")
        saved.tofile(out / "recomputed-logits.bin")
        actual.tofile(out / "actual-logits.bin")
        return {
            **self.bindings,
            "tokens": 512,
            "tokens_sha256": token_hash(self.anchor["tokens"]),
            "head_rows": 512,
            "original_hidden_sha256": self.anchor_sha,
            "actual_hidden_sha256": current["sha256"],
            "head_reference": "full-length official head recomputed from saved native hidden state",
            "recomputed_logits_sha256": ref_hash,
            "actual_logits_sha256": actual_hash,
        }

    def proof(self, layers, anchor):
        from families.ergo.window_proof import token_hash

        return {
            "schema": "cuteafd.ergo.independent-windows/1",
            "completed_layers": layers,
            "set_sha256": self.manifest["set_sha256"],
            "snapshot_identity": self.identity,
            "cross_window_state_reuse": False,
            "cross_shape_prefix_invariance": False,
            "native_full_length_head": True,
            "attention_qualification": self.receipt,
            "official_anchor": anchor,
            "windows": {
                w["id"]: {
                    "tokens": len(w["tokens"]),
                    "tokens_sha256": token_hash(w["tokens"]),
                    "query_heads_per_call": sources.HEADS if len(w["tokens"]) <= FULL_ATTENTION_LIMIT else 8,
                }
                for w in self.manifest["windows"]
            },
        }
