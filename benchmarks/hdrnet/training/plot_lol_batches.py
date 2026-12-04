"""Compare the bilateral operator's source size and full LoL epoch wall times."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("compiled", "cuda", "ttir")
LABELS = ("Compiled PyTorch", "Handwritten CUDA", "Triton + TTIR AD")
COLORS = ("#515b72", "#aa6c41", "#157a70")


def operator_lines():
    files = ["torch_impl.py", "cuda_warp/kernel.cu", "cuda_warp/__init__.py", "triton_ad.py"]
    output = subprocess.check_output(["cloc", "--quiet", "--csv", "--by-file", *files], cwd=HERE.parent, text=True)
    counts = {r["filename"]: int(r["code"]) for r in csv.DictReader(output.splitlines())}
    return [counts[files[0]], counts[files[1]] + counts[files[2]], counts[files[3]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.results.open() as f:
        rows = list(csv.DictReader(f))
    sizes = sorted({int(row["batch_size"]) for row in rows})
    fig, axes = plt.subplots(1, 1 + len(sizes), figsize=(3.4 * (1 + len(sizes)), 2.7),
                             sharey=True, layout="constrained")
    axes[0].set_yticks(range(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    axes[0].set_title("Bilateral operator")
    axes[0].set_xlabel("Source lines")
    counts = operator_lines()
    axes[0].barh(range(3), counts, color=COLORS, height=.5)
    for y, count in enumerate(counts):
        axes[0].text(count + .03 * max(counts), y, str(count), va="center")
    axes[0].set_xlim(0, max(counts) * 1.28)

    limit = max(float(row["total_s"]) for row in rows) * 1.23
    for ax, size in zip(axes[1:], sizes):
        ax.set_title(f"Full LoL epoch, batch {size}")
        ax.set_xlabel("Wall time (s)")
        ax.set_xlim(0, limit)
        for y, (method, color) in enumerate(zip(METHODS, COLORS)):
            samples = [float(r["total_s"]) for r in rows if r["batch_size"] == str(size) and r["method"] == method]
            median = statistics.median(samples)
            ax.barh(y, median, color=color, height=.5)
            # Vertical offsets separate trials whose wall times nearly coincide.
            ys = y + np.linspace(-.18, .18, len(samples))
            ax.scatter(samples, ys, s=12, facecolor="#263039", edgecolor="white", linewidth=.45, zorder=3)
            ax.text(max(samples) + limit * .025, y, f"{median:.3f}", va="center")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
