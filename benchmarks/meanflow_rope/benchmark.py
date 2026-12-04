"""Compare primal plus JVP of one iMF Q/K normalization and rotation."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
import statistics

import torch

from kernels import _apply, generated, torch_pair


def capture(fn, args, repeats):
    fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    with torch.cuda.graph(graph):
        start.record()
        for _ in range(repeats):
            fn(*args)
        end.record()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()

    def sample():
        graph.replay()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000 / repeats

    return sample


def main(argv=None, *, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    args = parser.parse_args(argv)
    args.output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(19)
    compiled = torch.compile(torch_pair, fullgraph=True)
    variants = {"eager": torch_pair, "compiled": compiled, "hand": partial(generated, hand=True), "generated": generated}
    if case is not None:
        if case.variant == "original":
            variants = {"compiled": compiled}
        else:
            variants = {"generated": partial(generated, derivative=case.fwddiff(_apply))}
    with (args.output / "kernel.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["batch", "tokens", "heads", "width", "method", "round", "us", "primal_relative", "jvp_relative"])
        for b in args.batches:
            t, h, d = 276, 12, 64
            x = torch.randn(b, t, h, d, device="cuda")
            dx = torch.randn_like(x)
            w = torch.randn(d, device="cuda")
            positions = torch.arange(t, device="cuda").float()
            frequencies = 10000 ** (-torch.arange(0, d, 2, device="cuda").float() / d)
            phases = torch.outer(positions, frequencies)
            freq = torch.stack((phases.cos(), phases.sin()), dim=-1)
            vals = (x, dx, w, freq)
            refs = torch_pair(*(a.double() for a in vals))
            clocks, errors = {}, {}
            for name, fn in variants.items():
                observed = fn(*vals)
                errors[name] = [(y.double() - ref).norm().div(ref.norm()).item() for y, ref in zip(observed, refs)]
                for y, ref in zip(observed, refs):
                    torch.testing.assert_close(y, ref.float(), atol=1.0e-5, rtol=1.0e-5)
                clocks[name] = capture(fn, vals, repeats=8)
            order = list(variants)
            samples = {name: [] for name in variants}
            for rnd in range(args.rounds):
                random.Random(71 + rnd).shuffle(order)
                for name in order:
                    us = clocks[name]()
                    samples[name].append(us)
                    writer.writerow([b, t, h, d, name, rnd, us, *errors[name]])
            stream.flush()
            print(b, {n: round(statistics.median(s), 3) for n, s in samples.items()}, flush=True)
            del clocks


if __name__ == "__main__":
    main()
