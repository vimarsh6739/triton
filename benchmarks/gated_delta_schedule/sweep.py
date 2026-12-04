"""Does the fastest tile for the recurrent forward also give the fastest JVP?"""

import argparse
import csv
import functools
import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gated_delta_jvp"))
from benchmark import device_bench, fp64_oracle, make_inputs, relative_error
from kernels import recurrence, recurrent_jvp


def run(inputs, directions, *, mode, tile, warps, jvp=recurrent_jvp):
    if mode != "primal":
        return jvp(inputs, directions, hand=mode == "hand", tile=tile, warps=warps)
    q = inputs[0]
    batch, length, heads, width = q.shape
    value = torch.empty_like(q)
    grid = (batch * heads * triton.cdiv(width, tile),)
    recurrence[grid](*inputs, value, length, heads, width, tile, width**-0.5,
                     num_warps=warps, num_stages=3)
    return (value,)


def measure(modes, configs, inputs, directions, rounds, writer, phase, jvp=recurrent_jvp):
    methods = {}
    reference = fp64_oracle(inputs, directions)
    for mode, (tile, warps) in configs:
        fn = functools.partial(run, mode=mode, tile=tile, warps=warps, jvp=jvp)
        results = fn(inputs, directions)
        for actual, expected in zip(results, reference):
            err = relative_error(actual, expected)
            if not err < 2e-6:
                raise ValueError((mode, tile, warps, err))
        methods[mode, tile, warps] = fn
    times = {key: [] for key in methods}
    length = inputs[0].shape[1]
    for trial, order, key, us in device_bench(methods, inputs, directions, rounds):
        mode, tile, warps = key
        writer.writerow((length, phase, trial, order, mode, tile, warps, us))
        times[key].append(us)
    winners = {}
    for mode in modes:
        times_for_mode = {key[1:]: statistics.median(values) for key, values in times.items() if key[0] == mode}
        winners[mode] = min(times_for_mode, key=lambda cfg: (times_for_mode[cfg], cfg))
    return winners


def main(argv=None, *, case=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("length", "phase", "round", "order", "mode", "tile", "warps", "us"))
        modes = ("primal", "ad", "hand")
        jvp = recurrent_jvp
        if case is not None:
            if case.variant == "original":
                modes = ("hand",)
            else:
                modes = ("ad",)
                jvp = functools.partial(recurrent_jvp, derivative=case.fwddiff(recurrence))
        configs = [(mode, (tile, w)) for mode in modes for tile in (2, 4, 8, 16, 32) for w in (1, 2, 4)]
        winners = measure(modes, configs, *make_inputs(args.length, 1, 42), 7, writer, "select", jvp)
        print("Selected tile and warp count", winners, flush=True)
        # Compare the released shape and each winner on a fresh input.
        selected = sorted({(8, 1), *winners.values()})
        configs = [(mode, config) for mode in modes for config in selected]
        measure(modes, configs, *make_inputs(args.length, 1, 123), 21, writer, "held_out", jvp)


if __name__ == "__main__":
    main()
