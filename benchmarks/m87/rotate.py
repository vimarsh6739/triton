"""Can a telescope omitted from a crescent fit tell the model from its 180° rotation?"""

import argparse
from pathlib import Path

import ehtim as eh
import numpy as np
from ehtim.imaging import imager_utils
from scipy.optimize import minimize

from closure_phase import value_grad
from figure import save_comparison


SIDE = 32
FOV_UAS = 128


def observations(path):
    raw = eh.obsdata.load_uvfits(str(path))
    raw.add_scans()
    obs = raw.avg_coherent(0, scan_avg=True)
    sites = np.union1d(obs.data["t1"], obs.data["t2"])
    obs.tarr = obs.tarr[np.isin(obs.tarr["site"], sites)]
    obs.reorder_tarr_snr()
    grid = eh.image.make_square(obs, SIDE, FOV_UAS * eh.RADPERUAS)
    phases, sigma, matrices = imager_utils.chisqdata_cphase(
        obs, grid, np.ones(SIDE**2, dtype=bool), maxset=False, snrcut=3,
    )
    triangles = obs.c_phases(mode="all", count="min", snrcut=3)
    np.testing.assert_array_equal(triangles["cphase"], phases)
    holdout = (triangles["t1"] == "PV") | (triangles["t2"] == "PV") | (triangles["t3"] == "PV")
    if not holdout.any() or holdout.all():
        raise ValueError("The fit needs triangle measurements both with and without Pico Veleta (PV).")
    return np.stack(matrices), phases, sigma, holdout


def crescent(angle):
    # Flux per pixel in a trial ring. Only the angle of its bright side varies.
    coord = (np.arange(SIDE) - (SIDE - 1) / 2) * (FOV_UAS / SIDE)
    x, y = np.meshgrid(coord, coord)
    profile = np.exp(-0.5 * ((np.hypot(x, y) - 21.0) / 5.0) ** 2)
    profile *= 0.6 / profile.sum()
    azimuth = np.arctan2(y, x) - angle
    image = profile * (1 + 0.6 * np.cos(azimuth))
    tangent = profile * 0.6 * np.sin(azimuth)
    return image.ravel(), tangent.ravel()


def compare(path, plot, value_and_grad=value_grad):
    matrices, phase, sigma, holdout = observations(path)
    train = matrices[:, ~holdout], phase[~holdout], sigma[~holdout]
    test = matrices[:, holdout], phase[holdout], sigma[holdout]

    def train_loss(angles):
        image, tangent = crescent(angles[0])
        loss, image_grad = value_and_grad(image, *train)
        return loss, np.array([image_grad @ tangent])

    starts = (0, np.pi / 2, np.pi, 3 * np.pi / 2)
    fits = [minimize(train_loss, [start], jac=True, method="BFGS", options={"gtol": 1e-5}) for start in starts]
    converged = [fit for fit in fits if fit.success]
    if not converged:
        raise RuntimeError("The brightness-angle fit did not converge.")
    fit = min(converged, key=lambda result: result.fun)
    image, _ = crescent(fit.x[0])
    rotated = image.reshape(SIDE, SIDE)[::-1, ::-1].copy().ravel()
    np.testing.assert_allclose(np.abs(matrices @ image), np.abs(matrices @ rotated), rtol=1e-10, atol=1e-12)

    # Score the two models with the unmodified upstream objective on the missing telescope.
    score = imager_utils.chisq_cphase(image, *test)
    flipped_score = imager_utils.chisq_cphase(rotated, *test)
    value, grad = value_and_grad(image, matrices, phase, sigma)
    reference = imager_utils.chisqgrad_cphase(image, matrices, phase, sigma)
    np.testing.assert_allclose(value, imager_utils.chisq_cphase(image, matrices, phase, sigma), rtol=1e-10)
    np.testing.assert_allclose(grad, reference, rtol=1e-9, atol=2e-8)
    print(f"Fit on {(~holdout).sum()} closure phases, held out {holdout.sum()}")
    print(f"Held-out mean closure chi-squared: {score:.3f} fitted, {flipped_score:.3f} rotated")
    print(f"Relative L2 error of the image gradient: {np.linalg.norm(grad - reference) / np.linalg.norm(reference):.3g}")
    save_comparison(plot, image.reshape(SIDE, SIDE), rotated.reshape(SIDE, SIDE),
                    score, flipped_score, (~holdout).sum(), holdout.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uvfits", type=Path, help="EHT April 11, 2017 M87 low-band netcal UVFITS")
    parser.add_argument("--plot", type=Path, default=Path("m87-rotation.png"))
    args = parser.parse_args()
    compare(args.uvfits, args.plot)
