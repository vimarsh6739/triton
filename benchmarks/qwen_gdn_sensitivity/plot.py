"""Plot one embedding edit and the measured whole-decoder JVPs."""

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
    if (args.results / "method_slopes.csv").exists():
        slopes = {(r["source"], r["answer"]): float(r["local_slope"]) for r in load(args.results, "method_slopes.csv")
                  if r["method"] == "native"}
    else:  # The original published run stored the same reference under scores.csv.
        slopes = {(r["source"], r["answer"]): float(r["native_local_slope"]) for r in load(args.results, "scores.csv")}

    fig, (response, runtime) = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    source = next((r["source"] for r in series if r["source"] == "Italy"), series[0]["source"])
    rows = [r for r in series if r["source"] == source]
    for i, answer in enumerate(dict.fromkeys(r["answer"] for r in rows)):
        values = [(float(r["fraction"]), float(r["logit"])) for r in rows if r["answer"] == answer]
        positions, logits = zip(*values)
        line, = response.plot(positions, logits, "o-", label=answer.strip())
        response.plot([0, .25], [logits[0], logits[0] + .25 * slopes[source, answer]], "--",
                      color=line.get_color(), label="Native JVP" if i == 0 else None)
    response.set(xlabel=f"Fraction of {source} → {rows[0]['target']} embedding edit", ylabel="Next-token logit")
    response.legend(frameon=False)

    times = load(args.results, "timings.csv")
    dispatch = "graph" if any(r["dispatch"] == "graph" for r in times) else "eager"
    names = {"fla": "FLA chunk", "hand": "Handwritten\nrecurrence", "ttir": "Triton AD", "native": "PyTorch"}
    for method in dict.fromkeys(r["method"] for r in times):
        samples = [float(r["ms"]) for r in times if r["method"] == method and r["dispatch"] == dispatch]
        bars = runtime.bar(names.get(method, method), median(samples), width=.6)
        runtime.bar_label(bars, fmt="%.2f")
    runtime.set(title="Primal + 248,320 logit derivatives", ylabel=f"Time per {dispatch} call (ms)")
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
