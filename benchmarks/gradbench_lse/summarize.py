"""Check GradBench's JSONL transcript against the FP64 softmax gradient."""

import argparse
import csv
import json
import math
import statistics
import sys


def summarize(stream):
    requests = {}
    measurements = {}
    for line in stream:
        event = json.loads(line)
        if "message" in event:
            message = event["message"]
            if message["kind"] == "evaluate":
                requests[message["id"]] = message
            elif message["kind"] == "analysis":
                row = measurements.pop(message["of"])
                if not message["valid"]:
                    raise ValueError(f"GradBench rejected {row}")
                yield row
            continue
        response = event["response"]
        request = requests.pop(response["id"], None)
        if request is None:
            continue
        if not response["success"]:
            raise ValueError(response["error"])
        x = request["input"]["x"]
        shift = max(x)
        exps = [math.exp(v - shift) for v in x]
        total = math.fsum(exps)
        output = response["output"]
        if request["function"] == "primal":
            error = abs(output - (shift + math.log(total)))
            mass_error = None
        else:
            if len(output) != len(exps):
                raise ValueError("gradient shape mismatch")
            # Each component is small on large vectors. Check relative error
            # per component and the total mass, in addition to the suite's test.
            error = max(abs(value / (weight / total) - 1) for value, weight in zip(output, exps))
            mass_error = abs(math.fsum(output) - 1)
        if not error < 1e-10 or (mass_error is not None and not mass_error < 1e-12):
            raise ValueError((request["function"], len(x), error, mass_error))
        ns = [v["nanoseconds"] for v in response["timings"] if v["name"] == "evaluate"]
        measurements[response["id"]] = (len(x), request["function"], True, error, mass_error, statistics.median(ns))
    if requests or measurements:
        raise ValueError("incomplete GradBench transcript")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=argparse.FileType("r"))
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("n", "function", "gradbench_valid", "error", "gradient_mass_error", "median_ns"))
    writer.writerows(summarize(args.transcript))
