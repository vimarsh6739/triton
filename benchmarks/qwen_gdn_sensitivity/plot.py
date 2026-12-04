"""Plot a one-token embedding interpolation and the complete-decoder JVP latency."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def load(folder, name):
    with (folder / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    series = load(args.results, "interpolation.csv")
    slopes = load(args.results, "method_slopes.csv")
    times = load(args.results, "timings.csv")
    fig, (response, runtime) = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")

    for answer, color in ((" Rome", "#215589"), (" Madrid", "#ba5730")):
        rows = [r for r in series if r["source"] == "Italy" and r["answer"] == answer]
        record = next(r for r in slopes if r["source"] == "Italy" and r["answer"] == answer and r["method"] == "native")
        positions = [float(r["fraction"]) for r in rows]
        values = [float(r["logit"]) for r in rows]
        response.plot(positions, values, "o-", color=color, label=answer.strip())
        response.plot([0, .25], [values[0], values[0] + .25 * float(record["local_slope"])],
                      "--", color=color, label="Native JVP at Italy" if answer == " Madrid" else None)
    response.set_xlabel("Fraction of Italy → Spain embedding edit")
    response.set_ylabel("Next-token logit")
    response.set_title("Full Qwen3.5-0.8B text decoder")
    response.legend(frameon=False)
    for i, (method, color) in enumerate((("fla", "#727e8a"), ("hand", "#bd7444"), ("ttir", "#117b6d"))):
        samples = [float(r["ms"]) for r in times if r["dispatch"] == "graph" and r["method"] == method]
        duration = median(samples)
        runtime.bar(i, duration, color=color, width=.6)
        runtime.text(i, duration * 1.025, f"{duration:.2f}", ha="center")
    runtime.set_xticks([0, 1, 2], ["FLA chunk", "Handwritten\nrecurrence", "Triton AD"])
    runtime.set_title("Primal + 248,320 logit derivatives")
    runtime.set_ylabel("CUDA graph time (ms)")
    runtime.set_ylim(0, runtime.get_ylim()[1] * 1.08)
    for panel in (response, runtime):
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
