"""Time Whisper's DTW and TTIR AD from resident GPU costs to the same CPU path."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import triton
import whisper
from whisper.timing import dtw_cuda

from alignment import alignment_gradient, alignment_path


def check_ties():
    # Whisper's CUDA stores prefer diagonal, then up, then left. A zero 4 x 7
    # rectangle therefore consumes four frames on the first token.
    zeros = torch.zeros((4, 7), device="cuda", dtype=torch.float32)
    expected = np.array([[0, 0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6]])
    np.testing.assert_array_equal(dtw_cuda(zeros), expected)
    np.testing.assert_array_equal(alignment_path(zeros), expected)
    rng = np.random.default_rng(101)
    cases = [np.zeros((1, 1)), np.zeros((1, 9)), np.zeros((17, 1)), np.zeros((8, 8))]
    cases.extend(rng.integers(-1, 2, size=(9, 17)) for _ in range(16))
    for field in cases:
        costs = torch.as_tensor(field, device="cuda", dtype=torch.float32)
        np.testing.assert_array_equal(alignment_path(costs), dtw_cuda(costs))
    offset_view = torch.arange(19, dtype=torch.float32, device="cuda")[1:].view(3, 6)
    np.testing.assert_array_equal(alignment_path(offset_view), dtw_cuda(offset_view))
    print(f"Matched Whisper CUDA on {len(cases) + 2} tie, boundary and storage-offset cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("costs", type=Path, help="float32 NumPy array of token-by-frame local costs")
    parser.add_argument("--reference", type=Path, help="optional saved 2 × path-length Whisper indices")
    parser.add_argument("--output", type=Path, help="write metadata and all wall times as JSON")
    parser.add_argument("--check-ties", action="store_true", help="also compare tied and singleton cases")
    parser.add_argument("--include-python-sweep", action="store_true", help="also time the launch-per-diagonal version")
    parser.add_argument("--rounds", type=int, default=41)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.check_ties:
        check_ties()

    costs = torch.from_numpy(np.load(args.costs)).cuda()
    expected = dtw_cuda(costs)
    expected_mask = np.zeros(tuple(costs.shape), dtype=np.float32)
    expected_mask[tuple(expected)] = 1
    _, gradient = alignment_gradient(costs)
    np.testing.assert_array_equal(gradient.cpu().numpy(), expected_mask)
    if args.reference:
        np.testing.assert_array_equal(expected, np.load(args.reference))
    methods = {"whisper_cuda": dtw_cuda, "persistent_ad": alignment_path}
    if args.include_python_sweep:
        methods["python_sweep_ad"] = lambda x: alignment_path(x, persistent=False)

    samples = {name: [] for name in methods}
    for method in methods.values():
        for _ in range(3):
            np.testing.assert_array_equal(method(costs), expected)
    order = list(methods)
    rng = random.Random(1)
    for _ in range(args.rounds):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            path = methods[name](costs)
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(path, expected)

    measurements = {}
    for name, times in samples.items():
        p10, median, p90 = np.percentile(times, [10, 50, 90])
        print(f"{name:18s} {median:.3f} ms median (P10 {p10:.3f}, P90 {p90:.3f})")
        measurements[name] = {"p10_ms": p10, "median_ms": median, "p90_ms": p90, "samples_ms": times}
    if args.output:
        result = {
            "input": args.costs.name,
            "shape": list(costs.shape),
            "path_cells": expected.shape[1],
            "gpu": torch.cuda.get_device_name(),
            "pytorch": str(torch.__version__),
            "triton": triton.__version__,
            "whisper": whisper.__version__,
            "cpu_threads": torch.get_num_threads(),
            "warmups": 3,
            "rounds": args.rounds,
            "measurements": measurements,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
