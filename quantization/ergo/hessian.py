"""Fast bounded IEEE FP32 X^T X accumulation with an FP64 running sum."""
from __future__ import annotations

import os

import torch


DEFAULT_BLOCK_ROWS = 2048


class FastHessianAccumulator:
    """Accumulate bounded IEEE FP32 X^T X products into an FP64 running sum.

    Reuses a single FP32 product matrix and a bounded FP32 staging buffer so
    accumulation does not churn 256 MiB temporary allocations or stall on
    per-chunk host synchronizations. Keeps TF32 strictly disabled on CUDA and
    verifies input, product, FP64 sum, and FP32 snapshot finiteness in one
    final device-to-host readback at snapshot().
    """

    def __init__(self, width: int, device="cuda:0", *, block_rows: int | None = None,
                 workspace: dict[str, torch.Tensor] | None = None):
        if type(width) is not int or width <= 0:
            raise ValueError("Hessian width must be a positive integer")
        self.device = torch.device(device)
        if block_rows is None:
            block_rows = DEFAULT_BLOCK_ROWS if self.device.type == "cuda" else 128
        if type(block_rows) is not int or block_rows <= 0:
            raise ValueError("Hessian block_rows must be a positive integer")
        self.width = width
        self.block_rows = block_rows
        if workspace is not None:
            self._sum = workspace["sum"]
            self._product = workspace["product"]
            self._stage = workspace["stage"]
            self._flags = workspace["flags"]
            if (self._sum.shape != (width, width) or self._sum.dtype != torch.float64
                    or self._sum.device != self.device
                    or self._product.shape != (width, width) or self._product.dtype != torch.float32
                    or self._product.device != self.device
                    or self._stage.shape != (block_rows, width) or self._stage.dtype != torch.float32
                    or self._stage.device != self.device
                    or self._flags.shape != (2,) or self._flags.dtype != torch.bool
                    or self._flags.device != self.device):
                raise ValueError("incompatible FastHessianAccumulator workspace")
            self._sum.zero_()
            self._flags.fill_(True)
        else:
            self._sum = torch.zeros((width, width), device=self.device, dtype=torch.float64)
            self._product = torch.empty((width, width), device=self.device, dtype=torch.float32)
            self._stage = torch.empty((block_rows, width), device=self.device, dtype=torch.float32)
            self._flags = torch.ones((2,), dtype=torch.bool, device=self.device)
        self._buffered = 0
        self.count = 0
        self._failed = False

    @staticmethod
    def allocate_workspace(width: int, device, block_rows: int = DEFAULT_BLOCK_ROWS) -> dict[str, torch.Tensor]:
        dev = torch.device(device)
        return {
            "sum": torch.empty((width, width), device=dev, dtype=torch.float64),
            "product": torch.empty((width, width), device=dev, dtype=torch.float32),
            "stage": torch.empty((block_rows, width), device=dev, dtype=torch.float32),
            "flags": torch.ones((2,), dtype=torch.bool, device=dev),
        }

    def _check_ieee_fp32(self):
        if self.device.type == "cuda" and (
            torch.backends.cuda.matmul.allow_tf32
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
        ):
            raise ValueError("Hessian products require IEEE FP32 matmul with TF32 disabled")

    def _flush(self):
        if self._buffered == 0:
            return
        self._check_ieee_fp32()
        val = self._stage[:self._buffered]
        torch.mm(val.T, val, out=self._product)
        self._flags[1].logical_and_(torch.isfinite(self._product).all())
        self._sum.add_(self._product)
        self._buffered = 0

    @torch.inference_mode()
    def add(self, inputs: torch.Tensor) -> int:
        if self._failed:
            raise RuntimeError("cannot reuse a Hessian after a failed partial update")
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim < 2
                or inputs.shape[-1] != self.width
                or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Hessian inputs require native FP16/BF16/FP32 rows of the declared width")
        rows = inputs.reshape(-1, self.width)
        n = len(rows)
        if not n:
            raise ValueError("Hessian observations must be nonempty and finite")
        self._check_ieee_fp32()
        try:
            pos = 0
            while pos < n:
                take = min(self.block_rows - self._buffered, n - pos)
                chunk = rows[pos:pos + take]
                if chunk.device != self.device:
                    chunk = chunk.to(device=self.device, non_blocking=True)
                target = self._stage[self._buffered:self._buffered + take]
                target.copy_(chunk)
                self._flags[0].logical_and_(torch.isfinite(target).all())
                self._buffered += take
                pos += take
                if self._buffered == self.block_rows:
                    self._flush()
        except BaseException:
            self._failed = True
            raise
        self.count += n
        return n

    update = add

    @torch.inference_mode()
    def snapshot(self) -> torch.Tensor:
        """Flush any buffered tail, check finiteness once, and return owned FP32 H."""
        if self._failed:
            raise RuntimeError("cannot export a Hessian after a failed partial update")
        try:
            self._flush()
            result = self._sum.to(dtype=torch.float32)
            status = (
                self._flags[0].to(torch.uint8)
                + 2 * self._flags[1].to(torch.uint8)
                + 4 * torch.isfinite(self._sum).all().to(torch.uint8)
                + 8 * torch.isfinite(result).all().to(torch.uint8)
            ).item()
            if not (status & 1):
                raise ValueError("Hessian observations must be nonempty and finite")
            if not (status & 2):
                raise ValueError("nonfinite FP32 covariance product")
            if not (status & 4):
                raise ValueError("nonfinite FP64 covariance sum")
            if not (status & 8):
                raise ValueError("covariance cannot be represented as finite FP32 storage")
        except BaseException:
            self._failed = True
            raise
        return result
