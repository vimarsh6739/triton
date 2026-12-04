"""Time the eight-epoch MovieLens fit under each derivative pipeline."""
import csv
from statistics import median

from time_movielens_fit import main


def compare(case):
    out = case.output / "fits.csv"
    method = "hand_triton" if case.variant == "original" else "ttir_ad"
    # The original runner also checks each first update and held-out RMSE against Inductor.
    main([str(case.assets["movielens_100k"]), "--output", str(out), "--rounds", "5"],
         methods=(method, "inductor"), ad=case.autodiff)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    labels = {"hand_triton": "handwritten Triton", "inductor": "compiled PyTorch"} if method == "hand_triton" else {"ttir_ad": "Triton AD"}
    for seed in sorted({r["seed"] for r in rows}, key=int):
        for name, label in labels.items():
            values = [float(r["ms"]) for r in rows if r["seed"] == seed and r["method"] == name]
            case.record(f"MovieLens 100K seed {seed}", "eight epochs and held-out RMSE", label, median(values) * 1000)
