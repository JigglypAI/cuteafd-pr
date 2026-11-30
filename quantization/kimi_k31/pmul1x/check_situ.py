"""Labelled activation math cases. These rows test the formula's limits."""
import argparse
import ctypes
from pathlib import Path
import torch
from check_expert import activation_params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    args = p.parse_args()
    beta, linear = activation_params(args.config)
    g = torch.tensor([-40., -9., -2., 0., 1., 2., 8., 40., 40., 40., 40.])
    u = torch.tensor([1., 1., 1., 15., 100., -100., 1., 1., -100., 25., 100.])
    fn = ctypes.CDLL(str(args.library.resolve())).pmul1x_check_situ
    ptr, flt = ctypes.c_void_p, ctypes.c_float
    fn.argtypes = [ptr,ptr,ctypes.c_int,flt,flt,ptr]
    reference = (beta * torch.tanh(g.double()/beta) * g.double().sigmoid()) * (linear * torch.tanh(u.double()/linear))
    def launch(b,l):
        gate, up = g.cuda(), u.cuda()
        if fn(gate.data_ptr(),up.data_ptr(),len(gate),b,l,torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("SiTU launch failed")
        return gate.cpu().double()
    torch.testing.assert_close(launch(beta,linear),reference,rtol=2e-6,atol=1e-12)
    variants = {
        "wrong_beta": launch(2*beta,linear),
        "wrong_linear_beta": launch(beta,2*linear),
        "without_up_tanh": (beta * torch.tanh(g/beta) * g.sigmoid()) * u,
        "without_gate_tanh": g * g.sigmoid() * (linear * torch.tanh(u/linear)),
        "without_sigmoid": beta * torch.tanh(g/beta) * (linear * torch.tanh(u/linear)),
    }
    for name, mutant in variants.items():
        difference = (mutant-reference).abs().max().item()
        if difference < 1:
            raise ValueError(f"insensitive activation witness: {name}")
        print(name, "maximum_absolute_difference", difference)


if __name__ == "__main__":
    main()
