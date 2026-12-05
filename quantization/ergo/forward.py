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


class AttentionContext:
    """Precomputed layer causal mask and RoPE cache for exact pre-o_proj attention.

    Eliminates per-record causal mask construction, FP64 RoPE recomputation,
    forward pre-hook registration, and exception dispatch while preserving
    bitwise equivalence with the pinned official eager decoder path.
    """

    def __init__(self, family, index: int, max_len: int, *, attn_impl: str = "eager"):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if attn_impl not in ("eager", "sdpa"):
            raise ValueError(f"unsupported Ergo attention implementation: {attn_impl}")
        self.family = family
        self.index = index
        self.max_len = int(max_len)
        self.attn_impl = attn_impl
        self.kind = family.config.layer_types[index]
        self.apply_rotary_pos_emb = family.vendor.apply_rotary_pos_emb
        self.eager_attention_forward = family.vendor.eager_attention_forward
        self.attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_impl, self.eager_attention_forward
        )
        positions = torch.arange(self.max_len, device=family.device).unsqueeze(0)
        dummy = torch.empty((1, self.max_len, 1), dtype=torch.float32, device=family.device)
        mask_fn = create_causal_mask if self.kind == "full_attention" else create_sliding_window_causal_mask
        prev_impl = family.config._attn_implementation
        try:
            family.config._attn_implementation = attn_impl
            self.mask = mask_fn(
                config=family.config,
                inputs_embeds=dummy,
                attention_mask=None,
                cache=None,
                position_ids=positions,
            )
        finally:
            family.config._attn_implementation = prev_impl
        self.rope = (
            family.rotary(dummy, positions, self.kind)
            if self.kind in family.rotary.rope_type
            else None
        )

    def pre_o(self, module, hidden: torch.Tensor) -> torch.Tensor:
        """Compute the exact input tensor to self_attn.o_proj for one record."""
        seq_len = hidden.shape[1]
        if seq_len > self.max_len:
            raise ValueError(f"Ergo sequence length {seq_len} exceeds AttentionContext max_len {self.max_len}")
        attn = module.self_attn
        branch_dtype = attn.o_proj.weight.dtype
        hidden_states = module.input_layernorm(hidden).to(branch_dtype)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        qkv_states = attn.qkv_proj(hidden_states).view(hidden_shape)
        num_kv_heads = attn.config.num_key_value_heads
        query_states, key_states, value_states = qkv_states.split(
            (attn.config.num_attention_heads, num_kv_heads, num_kv_heads), dim=-2
        )
        query_states = attn.q_norm(query_states).transpose(1, 2)
        key_states = attn.k_norm(key_states).transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        if self.rope is not None:
            cos, sin = self.rope
            query_states, key_states = self.apply_rotary_pos_emb(
                query_states, key_states, cos[:, :seq_len], sin[:, :seq_len]
            )
        if attn.qk_scale is not None:
            qk_scale = attn.qk_scale.to(query_states.dtype)
            query_states = query_states * qk_scale
            key_states = key_states * qk_scale
        mask = None if self.mask is None else self.mask[:, :, :seq_len, :seq_len]
        attn_output, _ = self.attention_interface(
            attn,
            query_states,
            key_states,
            value_states,
            mask,
            dropout=0.0,
            scaling=attn.scaling,
            sliding_window=attn.sliding_window,
        )
        return attn_output.reshape(*input_shape, -1).contiguous()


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
