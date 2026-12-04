"""Plot measured GPU timings of the kernel and complete iMF-B/2 JVP."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def load(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    kernels = load(args.results / "kernel.csv")
    model = load(args.results / "compiled-model.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    batches = sorted({int(r["batch"]) for r in kernels})
    colors = {"compiled": "#52677b", "hand": "#bd7444", "generated": "#117b6d"}
    labels = {"compiled": "Compiled PyTorch", "hand": "Handwritten Triton", "generated": "Triton AD"}
    for i, method in enumerate(colors):
        values = [median(float(r["us"]) for r in kernels if r["method"] == method and int(r["batch"]) == b)
                  for b in batches]
        left.bar([j + .24 * (i - 1) for j in range(len(batches))], values, width=.23,
                 color=colors[method], label=labels[method])
    left.set_xticks(range(len(batches)), batches)
    left.set_xlabel("Images per batch")
    left.set_ylabel("GPU time (µs, log scale)")
    left.set_yscale("log")
    left.set_title("One normalized rotary JVP")
    left.legend(frameon=False, fontsize=8)
    for i, (key, color) in enumerate([("native", colors["compiled"]),
                                              ("generated", colors["generated"])]):
        times = [float(r["ms"]) for r in model if r["method"] == key]
        right.bar(i, median(times), color=color, width=.57)
        right.text(i, median(times) * 1.025, f"{median(times):.2f}", ha="center")
    right.set_xticks([0, 1], ["Native", "Triton AD"])
    right.set_ylabel("Wall time (ms)")
    right.set_title("Compiled iMF-B/2 model JVP")
    right.set_ylim(0, max(right.get_ylim()[1] * 1.08, 1))
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.figure, dpi=160)


if __name__ == "__main__":
    main()
