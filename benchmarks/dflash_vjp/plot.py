"""Plot median 4,096-key VJP latency from the recorded warp-count sweep."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure


def plot(timings, output):
    samples = defaultdict(list)
    with timings.open() as source:
        for row in csv.DictReader(source):
            if int(row["keys"]) == 4096:
                samples[row["variant"], int(row["num_warps"])].append(float(row["us_per_launch"]))

    figure = Figure(figsize=(6.5, 3.9), layout="constrained")
    axis = figure.subplots()
    series = [("hand", "Handwritten", "#232833", "s"), ("ad_default", "Default AD", "#287cb5", "o"),
              ("ad_detached", "AD, detached shift", "#b04322", "^")]
    warps = sorted({w for _, w in samples})
    for key, label, color, marker in series:
        axis.plot(warps, [median(samples[key, w]) for w in warps], marker=marker, color=color, label=label)
    axis.set_xscale("log", base=2)
    axis.set_xticks(warps, labels=[str(w) for w in warps])
    axis.set_ylim(bottom=0)
    axis.set(xlabel="Warps per Triton program", ylabel="Median kernel time (µs)",
             title="One-query attention VJP · 4,096 keys · RTX 5090")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(output, dpi=160)


if __name__ == "__main__":
    here = Path(__file__).parent / "results"
    plot(here / "rtx5090-warps.csv", here / "rtx5090-warps.png")
