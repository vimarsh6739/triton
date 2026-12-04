"""Direct closure-phase data term and its TTIR-generated image gradient."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff


@triton.jit
def closure_phase_loss(image, real, imag, measured_cos, measured_sin, sigma, loss,
                       TRIANGLES: tl.constexpr, PIXELS: tl.constexpr, BLOCK: tl.constexpr):
    triangle = tl.program_id(0)
    pixel = tl.arange(0, BLOCK)
    valid = pixel < PIXELS
    brightness = tl.load(image + pixel, valid, other=0.0)
    product_re, product_im = 1.0, 0.0
    for baseline in tl.static_range(3):
        offset = (baseline * TRIANGLES + triangle.to(tl.int64)) * PIXELS + pixel
        re = tl.sum(tl.load(real + offset, valid, other=0.0) * brightness, 0)
        im = tl.sum(tl.load(imag + offset, valid, other=0.0) * brightness, 0)
        amplitude = tl.sqrt(re * re + im * im)
        unit_re, unit_im = re / amplitude, im / amplitude
        product_re, product_im = (product_re * unit_re - product_im * unit_im,
                                  product_re * unit_im + product_im * unit_re)
    error_re = product_re - tl.load(measured_cos + triangle)
    error_im = product_im - tl.load(measured_sin + triangle)
    std = tl.load(sigma + triangle)
    tl.store(loss + triangle, (error_re * error_re + error_im * error_im) / (std * std))


_reverse = autodiff(closure_phase_loss, mode="ReverseModeCombined")


def value_grad(image, matrices, observed_deg, sigma_deg, reverse=_reverse):
    """Return eht-imaging's mean closure-phase chi-squared and its FP64 image gradient."""
    image = np.asarray(image, dtype=np.float64)
    matrices = np.asarray(matrices, dtype=np.complex128)
    observed = np.deg2rad(np.asarray(observed_deg, dtype=np.float64))
    sigma = np.deg2rad(np.asarray(sigma_deg, dtype=np.float64))
    if (image.ndim != 1 or not image.size or observed.ndim != 1 or not observed.size
            or sigma.shape != observed.shape or matrices.shape != (3, observed.size, image.size)):
        raise ValueError("Expected one image, three [triangles, pixels] matrices and one measurement per triangle.")
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Each closure phase needs a finite, positive uncertainty.")

    def device(values):
        return torch.from_numpy(np.ascontiguousarray(values)).to("cuda")

    pixels = device(image)
    grad = torch.zeros_like(pixels)
    errors = pixels.new_empty(observed.size)
    seed = torch.full_like(errors, 1.0 / observed.size)
    reverse[(observed.size,)](
        Duplicated(pixels, grad), Const(device(matrices.real)), Const(device(matrices.imag)),
        Const(device(np.cos(observed))), Const(device(np.sin(observed))), Const(device(sigma)),
        Duplicated(errors, seed), TRIANGLES=observed.size, PIXELS=image.size, BLOCK=triton.next_power_of_2(image.size),
    )
    value = errors.mean().item()
    derivative = grad.cpu().numpy()
    if not np.isfinite(value) or not np.all(np.isfinite(derivative)):
        raise ValueError("Nonfinite closure phase or gradient. All model visibility amplitudes must be nonzero.")
    return value, derivative
