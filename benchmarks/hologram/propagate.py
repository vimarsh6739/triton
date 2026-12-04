"""Differentiate the image error at one detector sample per Triton program."""

import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff


@triton.jit
def detector_loss(phase, transfer_real, transfer_imag, target, loss, N: tl.constexpr, BLOCK: tl.constexpr):
    sample = tl.program_id(0)
    emitter = tl.arange(0, BLOCK)
    valid = emitter < N
    offset = sample.to(tl.int64) * N + emitter
    angle = tl.load(phase + emitter, valid, other=0)
    real = tl.load(transfer_real + offset, valid, other=0)
    imag = tl.load(transfer_imag + offset, valid, other=0)
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    field_real = tl.sum(real * cosine - imag * sine, axis=0)
    field_imag = tl.sum(imag * cosine + real * sine, axis=0)
    intensity = field_real * field_real + field_imag * field_imag
    # Compare amplitudes with a small floor so a dark sample has a finite slope.
    error = tl.sqrt(intensity + 0.003) - tl.sqrt(tl.load(target + sample) + 0.003)
    tl.store(loss + sample, error * error)


_reverse = autodiff(detector_loss, mode="ReverseModeCombined")


def phase_gradient(phase, transfer_real, transfer_imag, target, weights, reverse=_reverse):
    """Differentiate the weighted sum of per-sample losses with respect to phase."""
    samples, emitters = transfer_real.shape
    losses = torch.empty_like(target)
    grad_phase = torch.zeros_like(phase)
    # The store pullback consumes its seed. Keep the weights for the next step.
    reverse[(samples,)](
        Duplicated(phase, grad_phase), Const(transfer_real), Const(transfer_imag),
        Const(target), Duplicated(losses, weights.clone()), N=emitters, BLOCK=triton.next_power_of_2(emitters),
    )
    return grad_phase
