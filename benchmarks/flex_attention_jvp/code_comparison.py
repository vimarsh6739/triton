"""Compare maintained Python source and measured latency of two rCM-shaped attention implementations."""

import argparse
import ast
import csv
import hashlib
from pathlib import Path
from statistics import median


# Count physical source lines, including signatures and decorators. Exclude empty
# lines, standalone comments and the adapter's module-level documentation string.
def count(lines):
    return sum(bool(s.strip()) and not s.lstrip().startswith("#") for s in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcm", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    adapter = Path(__file__).with_name("flex_jvp.py").read_text()
    handwritten = (args.rcm / "rcm/utils/flash_attention_jvp_triton.py").read_text()
    from rcm_control import SOURCE_SHA, specialize_query

    if hashlib.sha256(handwritten.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError("Use the rCM revision pinned in README.md")
    lines = handwritten.splitlines()
    nodes = ast.parse(handwritten).body
    configs = next(n for n in nodes if isinstance(n, ast.Assign) and n.targets[0].id == "configs")
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "_attn_fwd")
    handwritten_lines = lines[configs.lineno - 1 : fn.end_lineno]
    adapter_lines = count(adapter.splitlines()[ast.parse(adapter).body[0].end_lineno :])
    counts = [
        count(handwritten_lines),
        count(specialize_query("\n".join(handwritten_lines)).splitlines()),
        adapter_lines,
        adapter_lines,
    ]
    with (args.results / "wan-cross.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    methods = ("rcm", "rcm_query_specialized", "flex_ttir_primal_tile", "flex_ttir_query_tile")
    times = [median(float(r["us"]) for r in rows if r["method"] == m) for m in methods]
    labels = ["rCM as shipped", "rCM query specialization", "Flex TTIR, primal tile", "Flex TTIR, JVP tile"]
    for name, n, t in zip(labels, counts, times):
        print(f"{name}: {n} physical source lines, {t:.2f} µs")
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), constrained_layout=True)
        for i, (ax, values, title) in enumerate(
            zip(axes, (counts, times), ("Maintained Python lines", "Forward + JVP (µs)"))
        ):
            bars = ax.barh(range(4), values, color=["#687887", "#687887", "#00796b", "#00796b"])
            ax.bar_label(bars, fmt="%.0f" if i == 0 else "%.1f", padding=3)
            ax.set_yticks(range(4), labels if i == 0 else [])
            ax.set_xlim(0, max(values) * 1.2)
            ax.set_title(title)
            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(args.plot, dpi=145)


if __name__ == "__main__":
    main()
