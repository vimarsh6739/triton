"""Print paired latency ratios and render the measured primal-plus-JVP timings."""

import argparse
import csv
from pathlib import Path
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    groups = {}
    for path in sorted(args.results.glob("*.csv")):
        for row in csv.DictReader(path.open()):
            key = (row["seed"], row["round"])
            groups.setdefault(row["case"], {}).setdefault(row["method"], {})[key] = float(row["us"])
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(len(groups), 1, figsize=(8.3, 2.3 * len(groups)), squeeze=False)
    labels = {
        "flex_ttir": "Generated FlexAttention",
        "flex_ttir_zero_buffers": "Generated, explicit zero tangents",
        "compiled_torch_jvp": "Compiled dense PyTorch",
        "rcm": "rCM handwritten",
        "rcm_query_specialized": "rCM handwritten, query only",
        "sdpa_twice": "Two fused PyTorch SDPA calls",
        "rcm_value_specialized": "rCM handwritten, value only",
        "rcm_score_modified": "rCM handwritten, score modified",
        "flex_ttir_primal_tile": "Generated, primal-selected tile",
        "flex_ttir_query_tile": "Generated, tuned query-only tile",
    }
    for index, (case, methods) in enumerate(groups.items()):
        generated = methods.get("flex_ttir_query_tile", methods["flex_ttir"])
        for i, (name, values) in enumerate(methods.items()):
            assert generated.keys() == values.keys()
            ratio = median(v / generated[k] for k, v in values.items())
            wins = sum(v > generated[k] for k, v in values.items())
            print(
                f"{case:20} {name:26} {median(values.values()):10.3f} µs    {ratio:.3f}×    {wins}/{len(values)}"
            )
            if args.plot:
                ax = axes[index, 0]
                color = "#00796b" if name == "flex_ttir" else "#687887"
                ax.barh(i, median(values.values()), color=color)
                ax.plot(list(values.values()), [i] * len(values), "|", color="black", alpha=0.22)
        if args.plot:
            ax.set_yticks(range(len(methods)), [labels[k] for k in methods])
            ax.set_title(case)
            ax.set_xlabel("Forward + JVP (µs)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.invert_yaxis()
    if args.plot:
        fig.tight_layout()
        fig.savefig(args.plot, dpi=145)


if __name__ == "__main__":
    main()
