"""Compare input/time JVPs of the released velocity predictor at fixed seeds."""
import csv
from collections import defaultdict
from statistics import median

from benchmark import main as operator
from model import main as model
from compiled_model import main as compiled_model


def compare(case):
    original = case.variant == "original"
    methods = ["released", "corrected"] if original else ["generated"]
    model([str(case.assets["imeanflow"]), str(case.assets["imeanflow_checkpoint"]), str(case.output)],
         timed_methods=methods, differentiate=None if original else case.fwddiff)
    groups = defaultdict(list)
    with (case.output / "model.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["seed"], row["method"]].append(row)
    for (seed, method), rows in groups.items():
        error = max(float(row["du_relative"]) for row in rows)
        us = median(float(row["ms"]) * 1000 for row in rows)
        case.record(f"iMF-B/2 seed {seed}", "velocity predictor JVP", method, us,
                    check="pass" if error <= 3e-4 else "failed",
                    detail=f"Relative tangent error {error:.3g} against corrected PyTorch.")

    operator([str(case.output)], case=case)
    groups = defaultdict(list)
    with (case.output / "kernel.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["batch"], row["method"]].append(float(row["us"]))
    for (batch, method), times in groups.items():
        case.record(f"batch {batch}, 276 tokens", "RMSNorm and RoPE output and JVP", method,
                    median(times), detail="Both outputs checked against the FP64 PyTorch JVP.")

    compiled_model([str(case.assets["imeanflow"]), str(case.assets["imeanflow_checkpoint"]), str(case.output)],
                   case=case)
    groups = defaultdict(list)
    with (case.output / "compiled-model.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["seed"], row["method"]].append(float(row["ms"]) * 1000)
    for (seed, method), times in groups.items():
        case.record(f"iMF-B/2 seed {seed}", "compiled velocity predictor JVP", method, median(times),
                    detail="Compared fullgraph Inductor primal and tangent with corrected eager PyTorch.")
