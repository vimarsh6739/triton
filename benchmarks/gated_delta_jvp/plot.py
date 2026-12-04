"""Plot the measured latency of a value and its JVP at each workload."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = defaultdict(list)
    for path in args.results.glob("*-times.csv"):
        with path.open() as f:
            for row in csv.DictReader(f):
                workload = int(row["length"]), int(row["directions"])
                samples[workload, row["method"]].append(float(row["us"]))
    if not samples:
        raise ValueError("no paired timing CSVs found")
    workloads = sorted({w for w, _ in samples})
    labels = {"ttir": "Generated recurrent", "hand_recurrent": "Handwritten recurrent",
              "fla_chunk": "FLA handwritten chunked", "torch_compiled": "Compiled PyTorch"}
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    for i, (name, label) in enumerate(labels.items()):
        positions, medians = [], []
        for j, workload in enumerate(workloads):
            if (workload, name) in samples:
                positions.append(j + (i - 1.5) * .19)
                medians.append(statistics.median(samples[workload, name]))
        ax.bar(positions, medians, width=.18, label=label)
    ax.set_xticks(range(len(workloads)), [f"{t} / {d}" for t, d in workloads])
    ax.set_xlabel("Sequence length / tangent directions")
    ax.set_ylabel("Value + JVP per call (µs, log scale)")
    ax.set_yscale("log")
    ax.set_title("Gated DeltaNet on one RTX 5090")
    ax.legend(ncols=2, fontsize=9)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
