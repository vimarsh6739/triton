"""Plot operator source lines alongside measured full HDRNet job times."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
BILATERAL = HERE.parent.parent


def operator_lines():
    files = ["torch_impl.py", "cuda_warp/kernel.cu", "cuda_warp/__init__.py", "triton_ad.py"]
    raw = subprocess.check_output(["cloc", "--quiet", "--csv", "--by-file", *files], cwd=BILATERAL, text=True)
    counts = {r["filename"]: int(r["code"]) for r in csv.DictReader(raw.splitlines())}
    return [counts[files[0]], counts[files[1]] + counts[files[2]], counts[files[3]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    methods = ["compiled", "cuda", "ttir"]
    names = ["PyTorch + compile", "Handwritten CUDA", "Triton + TTIR AD"]
    colors = ["#515b72", "#aa6c41", "#157a70"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.7), sharey=True, layout="constrained")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    panels = [("Bilateral operator", "Source lines", operator_lines(), None)]
    for edge, title in [(832, "1.04 MP fit"), (1664, "4.15 MP fit")]:
        with (args.results / str(edge) / "timings.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        samples = [[1000 * float(r["training_and_eval_seconds"]) for r in rows if r["method"] == method]
                   for method in methods]
        panels.append((title, "Wall time (ms)", [statistics.median(s) for s in samples], samples))
    for ax, (title, unit, values, samples) in zip(axes, panels):
        ax.barh(range(3), values, height=0.46, color=colors)
        for y, val in enumerate(values):
            if samples is not None:
                ax.plot(samples[y], [y - 0.27] * len(samples[y]), "|", color=colors[y], markersize=5)
            ax.text(val + 0.025 * max(values), y, f"{val:.0f}", va="center", fontsize=9)
        ax.set_xlim(0, max(values) * 1.23)
        ax.set_xlabel(unit)
        ax.set_title(title, loc="left", size=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(args.output, bbox_inches="tight", dpi=180)


if __name__ == "__main__":
    main()
