"""Summarize tile selection on one seed and paired evaluation on another."""

import argparse
import csv
import statistics
from collections import defaultdict


def summarize(path, plot=None):
    samples = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            length = int(row["length"])
            key = (row["phase"], row["mode"], (int(row["tile"]), int(row["warps"])))
            samples[key].append(float(row["us"]))
    winners = {}
    for mode in ("primal", "ad", "hand"):
        candidates = {cfg: statistics.median(arr) for (phase, m, cfg), arr in samples.items()
                      if phase == "select" and m == mode}
        winners[mode] = min(candidates, key=lambda cfg: (candidates[cfg], cfg))
    for cfg in sorted({*winners.values(), (8, 1)}):
        us = [statistics.median(samples["held_out", mode, cfg]) for mode in ("primal", "ad", "hand")]
        print(path, cfg, *(f"{v:.3f}" for v in us), sep="\t")
    ad_times = samples["held_out", "ad", winners["ad"]]
    primal_tile_times = samples["held_out", "ad", winners["primal"]]
    print("Selected tile/warps", winners)
    print("AD tile faster than primal tile", sum(a < b for a, b in zip(ad_times, primal_tile_times)),
          "of", len(ad_times), "paired rounds")
    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(9.5, 4), layout="constrained")
        tiles = (2, 4, 8, 16, 32)
        warps = (1, 2, 4)
        for ax, mode, label in zip(axes, ("primal", "ad", "hand"), ("Forward", "Generated JVP", "Handwritten JVP")):
            medians = [[statistics.median(samples["select", mode, (tile, w)]) for w in warps] for tile in tiles]
            best = min(map(min, medians))
            ratios = [[v / best for v in row] for row in medians]
            ax.imshow(ratios, cmap="Blues", vmin=1, vmax=2.5, aspect="auto")
            for i, row in enumerate(ratios):
                for j, ratio in enumerate(row):
                    ax.text(j, i, f"{ratio:.2f}×", ha="center", va="center",
                            color="white" if ratio > 1.9 else "black", fontsize=8)
            ax.set(title=label, xlabel="Warps", xticks=range(3), xticklabels=warps,
                   yticks=range(5), yticklabels=tiles)
        axes[0].set_ylabel("Value channels per program")
        fig.suptitle(f"Gated DeltaNet, {length} tokens\n"
                     "GPU time relative to the fastest configuration for each method")
        fig.savefig(plot, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--plot", help="plot the selection sweep, for a single input file")
    args = p.parse_args()
    if args.plot and len(args.files) != 1:
        p.error("--plot expects one input file")
    print("file\ttile/warps\tprimal_us\tad_us\thand_us")
    for filename in args.files:
        summarize(filename, args.plot)
