"""Compare full phase-mask design, depth sweep, and QR decoding."""
from functools import partial
from statistics import median
from time import perf_counter

import torch

from demo import main
from propagate import detector_loss, phase_gradient


def torch_gradient(phase, real, imag, target, weights):
    phase = phase.detach().requires_grad_()
    c, s = phase.cos(), phase.sin()
    x = real @ c - imag @ s
    y = imag @ c + real @ s
    loss = ((x.square() + y.square() + 0.003).sqrt() - (target + 0.003).sqrt()).square()
    return torch.autograd.grad(loss, phase, weights)[0]


def compare(case):
    torch.set_float32_matmul_precision("highest")
    gradient, label = torch_gradient, "PyTorch autograd reference"
    if case.variant != "original":
        gradient = partial(phase_gradient, reverse=case.autodiff(detector_loss))
        label = "Triton AD"
    generator = torch.Generator(device="cuda").manual_seed(42)
    phase = torch.randn(6400, device="cuda", generator=generator)
    re, im = torch.randn(2, 16, 6400, device="cuda", generator=generator) / 80
    targets, weights = torch.rand(2, 16, device="cuda", generator=generator)
    ref = torch_gradient(*(t.double() for t in (phase, re, im, targets, weights)))
    torch.testing.assert_close(gradient(phase, re, im, targets, weights).double(), ref, rtol=1e-3, atol=1e-5)
    times = []
    for _ in range(4):
        start = perf_counter()
        main(["--message", "HELLO MODAL", "--output", str(case.output)], gradient)
        times.append(perf_counter() - start)
    case.record("Hologram", "360 Adam steps, 21 depths and QR decode", label, median(times[1:]) * 1e6)
