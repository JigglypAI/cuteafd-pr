"""Bound the pinned Ergo decoder's execution shapes for prefix-qualified scoring."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from families.muse_spark.model import causal_tiles, fixed_rows
from shape_invariant import linear


class ExpertProjectionTiles(TorchDispatchMode):
    """Tile only the two dense matmuls in the official eager expert projection loop."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # PyTorch leaves the vendor's 2-D @ as aten.matmul in inference_mode,
        # while no_grad dispatches the same expression as aten.mm.
        if func in (torch.ops.aten.matmul.default, torch.ops.aten.mm.default):
            left, right = args
            if left.ndim != 2 or right.ndim != 2:
                raise ValueError("unexpected pinned Ergo expert projection rank")
            # Keep the published input-major weight, operator, accumulation and dtype.
            # Only its row extent varies with the number of tokens routed to this expert.
            return fixed_rows(lambda weight, rows: func(rows, weight))(right, left)
        return func(*args, **(kwargs or {}))


@contextmanager
def geometry(vendor):
    project = vendor.ErgoExpertProjections.forward

    def expert_forward(module, *args, **kwargs):
        with ExpertProjectionTiles():
            return project(module, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(F, "linear", linear))
        stack.enter_context(patch.object(vendor, "eager_attention_forward", causal_tiles(vendor.eager_attention_forward)))
        stack.enter_context(patch.object(vendor.ErgoExpertProjections, "forward", expert_forward))
        for cls in (vendor.ErgoRMSNorm, vendor.ErgoLinearWithFP32Output):
            stack.enter_context(patch.object(cls, "forward", fixed_rows(cls.forward)))
        yield
