"""Plot two M87* crescent models against the held-out telescope observations."""

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def save_comparison(path, fitted, rotated, fit_score, rotated_score, train_count, holdout_count):
    """Use one intensity scale and report the normalized closure-phase chi-squared."""
    figure = Figure(figsize=(8.2, 6.2), facecolor="white")
    figure.subplots_adjust(left=0.07, right=0.93, bottom=0.25, top=0.78, wspace=0.16)
    figure.text(0.07, 0.93, "What did the telescope we left out see?", size=20)
    figure.text(0.07, 0.875, "M87*  ·  Event Horizon Telescope  ·  11 April 2017", size=12, color="0.35")

    norm = Normalize(vmin=0, vmax=max(np.max(fitted), np.max(rotated)))
    panels = (("Fitted crescent model", fitted, fit_score), ("Same model rotated 180°", rotated, rotated_score))
    for axis, (title, image, score) in zip(figure.subplots(1, 2), panels):
        axis.imshow(image, cmap="inferno", norm=norm, origin="upper", interpolation="nearest")
        axis.set_axis_off()
        axis.set_title(title, loc="left", pad=10, fontsize=14)
        axis.text(0, -0.10, f"Held-out χ² = {score:.1f}", transform=axis.transAxes, fontsize=15)

    figure.text(0.07, 0.115, f"The fit used {train_count} closure phases from triangles without Pico Veleta.", size=12)
    figure.text(0.07, 0.07, f"The test used {holdout_count} closure phases from triangles including it. Lower χ² is better.",
                size=12)
    figure.savefig(path, dpi=150)
