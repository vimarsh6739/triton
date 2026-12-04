"""Time the active derivative on identical held-out inputs and fixed launch shape."""
import csv
from statistics import median

from sweep import main


def compare(case):
    for length in (16, 64, 2048):
        path = case.output / f"t{length}.csv"
        main(["--length", str(length), "--output", str(path)], case=case)
        with path.open() as stream:
            rows = [row for row in csv.DictReader(stream) if row["phase"] == "held_out"]
        fixed = [float(row["us"]) for row in rows if row["tile"] == "8" and row["warps"] == "1"]
        case.record(f"T={length}, tile=8, warps=1", "held-out recurrent JVP", rows[0]["mode"], median(fixed),
                    detail="All 15 launch configurations on the selection seed checked against FP64.")
