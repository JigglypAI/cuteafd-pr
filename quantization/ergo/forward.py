"""Instrument the official Ergo decoder at its causal quantization boundaries."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch


REFERENCE_FILES = {
    "families/ergo/golden.py": "ec6b80e861f7ec46af7c3283fd89c5bd11e872b1dc57dfefb0eae915a9250386",
    "families/ergo/sources.py": "251a51fa0db8dda04c19e67e607d756ec5a8d8ae6f183139f2b1df68ea028417",
    "families/hy4_common.py": "36ebeb729423d5df82ce5ee0fd07ee1f9bd9dfcb7af444bb0cf90db799c5db24",
}


def load_family(reference, snapshot, device):
    """Use #178's unchanged official model mapping and mixed-precision loader."""
    root = Path(reference).resolve() / "python/reference"
    for name, digest in REFERENCE_FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Ergo reference source differs from frozen implementation: {name}")
    sys.path.insert(0, str(root))
    from families.ergo.golden import Family
    if Path(sys.modules[Family.__module__].__file__).resolve() != root / "families/ergo/golden.py":
        raise ValueError("unexpected Ergo reference import path")
    Family.configure()
    return Family(snapshot, device)


def attention_input(module, hidden):
    return module.input_layernorm(hidden).to(module.self_attn.o_proj.weight.dtype)


class _ReachedProjection(Exception):
    pass


def output_projection_input(family, module, index, hidden):
    """Stop the pinned vendor execution immediately before its output projection."""
    def reached(_projection, inputs):
        raise _ReachedProjection(inputs[0])

    hook = module.self_attn.o_proj.register_forward_pre_hook(reached)
    try:
        family.forward(module, index, hidden, {})
    except _ReachedProjection as result:
        return result.args[0]
    finally:
        hook.remove()
    raise RuntimeError("Ergo attention bypassed its output projection")


def attention_residual(module, hidden, output_input):
    projected = module.self_attn.o_proj(output_input)
    return module.attention_residual_gate(module.post_attention_layernorm(projected.float()), hidden)


def feed_forward_input(module, residual):
    return module.pre_feedforward_layernorm(residual).to(module.self_attn.o_proj.weight.dtype)


def feed_forward_residual(module, residual):
    output = module.mlp(feed_forward_input(module, residual))
    return module.feedforward_residual_gate(module.post_feedforward_layernorm(output.float()), residual)


def feed_forward_from_inputs(module, residual, inputs, routed=None):
    """Finish one original record with already normalized BF16 FFN input.

    Routed is the vendor's summed slot output, already cast to BF16. The
    shared branch and residual gate retain the original per-record shape.
    """
    x = inputs.reshape(*residual.shape[:-1], inputs.shape[-1])
    if routed is None:
        output = module.mlp(x)
    else:
        output = routed.reshape_as(x) + module.mlp.shared_experts(x)
    return module.feedforward_residual_gate(module.post_feedforward_layernorm(output.float()), residual)


def split_forward(family, module, index, hidden):
    pre_o = output_projection_input(family, module, index, hidden)
    post_attention = attention_residual(module, hidden, pre_o)
    return feed_forward_residual(module, post_attention)


def qualify_forward(family, module, index, hidden):
    expected, _, _ = family.forward(module, index, hidden, {})
    actual = split_forward(family, module, index, hidden)
    if not torch.equal(actual, expected) or not torch.isfinite(actual).all():
        raise ValueError(f"Ergo layer {index}: staged native forward diverged from the official decoder")
    return actual, dict(layer=index, rows=hidden.shape[1], dtype=str(actual.dtype), bitwise=True)
