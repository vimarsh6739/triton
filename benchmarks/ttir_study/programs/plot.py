"""Plot speed ratios from paired wall-clock runs of complete workloads."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.samples.open() as stream:
        for row in csv.DictReader(stream):
            groups[(row["workload"], row["reference"])].append(float(row["reference_ms"]) / float(row["ad_ms"]))
    rng = np.random.default_rng(19)
    fig, ax = plt.subplots(figsize=(8.0, 1.8 + 0.56 * len(groups)))
    labels = []
    ax.axvline(1, color="#89939b", lw=1, linestyle="--")
    for y, ((workload, control), observations) in enumerate(groups.items()):
        values = np.array(observations)
        ratio = np.median(values)
        lower, upper = np.percentile(np.median(rng.choice(values, (20000, len(values))), axis=1), [2.5, 97.5])
        ink = "#175e68" if lower > 1 else "#484f59"
        ax.plot([lower, upper], [y, y], color=ink, lw=2.1)
        ax.scatter([ratio], [y], s=28, color=ink, zorder=3)
        ax.annotate(f"{ratio:.3f}×", (upper, y), xytext=(8, 0), textcoords="offset points",
                    va="center", color=ink, fontsize=9)
        labels.append(f"{workload}\nvs. {control}")
    ax.set_yticks(range(len(groups)), labels, fontsize=9)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    ax.set_xlabel("Reference time / Triton AD time    (higher is faster)")
    ax.set_title("Does a generated gradient make the whole program faster?", loc="left", pad=14, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.18)
    fig.tight_layout()
    fig.savefig(args.output, dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
