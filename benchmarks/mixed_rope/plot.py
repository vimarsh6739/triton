"""Plot warmed GPU operator and host-to-SGD times from a benchmark output directory."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np


def load(directory, name):
    with (directory / name).open() as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    operator, steps = load(args.results, "timings.csv"), load(args.results, "model-steps.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    methods = (
        ("published_torch", "PyTorch complex"),
        ("compiled_real", "Compiled real"),
        ("hand_tile", "Hand Triton"),
        ("ttir_tile", "Triton AD"),
    )
    colors = ["#666666", "#a98139", "#6786a2", "#136f60"]
    for i, (key, label) in enumerate(methods):
        vals = []
        for b, side in [(1, 14), (8, 14), (8, 24)]:
            vals.append(
                median(
                    float(r["us"])
                    for r in operator
                    if r["method"] == key and int(r["batch"]) == b and int(r["patch_side"]) == side
                )
            )
        axes[0].bar(np.arange(3) + 0.18 * (i - 1.5), vals, 0.18, label=label, color=colors[i])
        times = [float(r["wall_ms"]) for r in steps if r["method"] == key.removesuffix("_tile")]
        axes[1].bar(i, median(times), color=colors[i])
        axes[1].scatter([i] * len(times), times, s=6, color="#222222", alpha=0.65)
    axes[0].set(
        xticks=range(3),
        xticklabels=["224², B=1\nFP32", "224², B=8\nBF16", "384², B=8\nBF16"],
        ylabel="Forward + VJP (µs)",
        title="Mixed rotary embedding",
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        xticks=range(4),
        xticklabels=["Complex", "Compiled", "Hand", "AD"],
        ylabel="Single-image SGD step (ms)",
        title="12-block ImageNet RoPE-ViT-S",
    )
    fig.savefig(args.results / "timings.png", dpi=170)
