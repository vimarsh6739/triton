"""Compare generated and original attention JVPs against the same FP64 oracle."""
import csv
from statistics import median

from benchmark import main


def compare(case):
    names = main(["--rcm", str(case.assets["rcm"]), "--output", str(case.output)], case=case)
    for name in names:
        path = case.output / f"{name}.csv"
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if case.variant == "original":
            method = "rcm" if any(row["method"] == "rcm" for row in rows) else "compiled_torch_jvp"
        else:
            method = "flex_ttir_query_tile" if path.stem.startswith("wan-cross") else "flex_ttir"
        rows = [row for row in rows if row["method"] == method]
        error = max(float(row["tangent_rel_l2"]) for row in rows)
        case.record(path.stem, "attention output and JVP", method,
                    median(float(row["us"]) for row in rows), detail=f"FP64 tangent relative L2 {error:.3g}.")
