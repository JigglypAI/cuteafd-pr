"""Ergo output RMS sensitivity and the learned normalization used by down projections."""
import torch
import torch.nn.functional as F


SENSITIVITY = "native-down-inverse-rms-per-token-v1"
GATE = "native-learned-post-expert-rms-v1"


def inverse_rms(native_output, eps):
    return torch.rsqrt(native_output.float().square().mean(dim=-1, keepdim=True) + eps)


def normalized_output(output, scale, eps):
    norm = F.rms_norm(output.float(), (output.shape[-1],), eps=eps)
    return (norm * scale).to(output.dtype)


class RMSWorkspace:
    """Bounded FP32 work for inverse native RMS and normalized BF16 output."""
    def __init__(self, rows, width, device):
        self.work = torch.empty((rows, width), dtype=torch.float32, device=device)
        self.factor = torch.empty((rows, 1), dtype=torch.float32, device=device)

    def inverse(self, native_output, eps):
        rows = len(native_output)
        work = self.work[:rows].copy_(native_output)
        factor = self.factor[:rows]
        torch.mean(work.square_(), dim=-1, keepdim=True, out=factor)
        return factor.add_(eps).rsqrt_()

    def normalize_(self, output, scale, eps):
        factor = self.inverse(output, eps)
        work = self.work[:len(output)].copy_(output)
        output.copy_(work.mul_(factor).mul_(scale))
        return output
