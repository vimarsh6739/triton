"""Compare the FLA chunk JVP with AD of the released recurrent forward."""
import csv
from statistics import median

from benchmark import main


def compare(case):
    for length, directions in [(16, 1), (64, 1), (256, 1), (2048, 1), (2048, 8)]:
        main(["--fla", str(case.assets["fla"]), "--length", str(length), "--directions", str(directions),
              "--output", str(case.output)], case=case)
        with (case.output / f"t{length}-d{directions}-times.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        case.record(f"T={length}, directions={directions}", "output and five-input JVP", rows[0]["method"],
                    median(float(row["us"]) for row in rows), detail="Two seeds checked against FP64.")
