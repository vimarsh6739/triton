"""Run the same four-start UVFITS fit with the upstream or generated image gradient."""
from functools import partial
from statistics import median
from time import perf_counter

from ehtim.imaging import imager_utils
from closure_phase import closure_phase_loss, value_grad
from rotate import compare as fit


def upstream(image, matrices, phase, sigma):
    return (imager_utils.chisq_cphase(image, matrices, phase, sigma),
            imager_utils.chisqgrad_cphase(image, matrices, phase, sigma))


def compare(case):
    gradient, name = upstream, "eht-imaging direct Fourier CPU"
    if case.variant != "original":
        gradient = partial(value_grad, reverse=case.autodiff(closure_phase_loss))
        name = "Triton AD FP64 GPU"
    times = []
    for _ in range(4):
        start = perf_counter()
        fit(case.assets["m87_uvfits"], case.output / "rotation.png", gradient)
        times.append(perf_counter() - start)
    case.record("M87", "read UVFITS, fit on 86 triangles, score 31 held-out triangles and plot",
                name, median(times[1:]) * 1e6)
