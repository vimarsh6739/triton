"""Compare the placement of the TTIR optimization pipeline on a recurrent weight gradient."""
import argparse
import csv
from pathlib import Path
import random
from statistics import median
import sys

import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_utils import PLACEMENTS, pass_placement


@triton.jit
def recurrent_projection(w, x, out, decay, steps, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = row * WIDTH + tl.arange(0, WIDTH)
    weight = tl.load(w + i)
    feature = tl.load(x + i)
    state = 0.
    for _ in range(steps):
        state = decay * state + tl.sum(weight * feature, axis=0)
    tl.store(out + row, state)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(23)
    w = torch.randn(args.rows, args.width, device="cuda") / args.width**0.5
    x = torch.randn_like(w)
    seeds = torch.linspace(-0.75, 0.5, args.rows, device="cuda")
    out = torch.empty(args.launches, args.rows, device="cuda")
    dout = torch.empty_like(out)
    dw = torch.empty(args.launches, *w.shape, device="cuda")
    decay = 0.984375
    factor = (1 - decay**args.steps) / (1 - decay)
    expected_out = (w.double() * x.double()).sum(-1) * factor
    expected_dw = 0.125 + x.double() * (factor * seeds.double())[:, None]

    def reset():
        out.fill_(float("nan"))
        dout.copy_(seeds.expand_as(dout))
        dw.fill_(0.125)

    graphs = {}
    diff = autodiff(recurrent_projection)

    def launch(slot):
        return diff[(args.rows,)](Duplicated(w, dw[slot]), Const(x), Duplicated(out[slot], dout[slot]),
                                  Const(decay), Const(args.steps), WIDTH=args.width, num_warps=4)

    for placement in PLACEMENTS:
        with pass_placement(placement):
            reset()
            compiled = launch(0)
            (args.output / f"{placement}.ttir").write_text(compiled.asm["ttir"])
            reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for slot in range(args.launches):
                    launch(slot)
        for _ in range(4):
            reset()
            graph.replay()
        for slot in range(args.launches):
            torch.testing.assert_close(out[slot].double(), expected_out, rtol=4e-5, atol=6e-5)
            torch.testing.assert_close(dw[slot].double(), expected_dw, rtol=1e-5, atol=2e-5)
        assert torch.count_nonzero(dout).item() == 0
        graphs[placement] = graph

    rng = random.Random(73)
    times = {p: [] for p in graphs}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.output / "timings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("schedule", "rows", "width", "steps", "sample", "order", "us"))
        for trial in range(args.rounds):
            order = list(graphs)
            rng.shuffle(order)
            for position, placement in enumerate(order):
                reset()
                start.record()
                graphs[placement].replay()
                end.record()
                end.synchronize()
                us = start.elapsed_time(end) * 1000 / args.launches
                times[placement].append(us)
                writer.writerow((placement, args.rows, args.width, args.steps, trial, position, us))
    for placement, values in times.items():
        print(f"{placement:4} {median(values):.3f} us")
    ratios = [p / b for p, b in zip(times["post"], times["both"])]
    print(f"PostRev / BothRev median paired speedup {median(ratios):.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--launches", type=int, default=12)
    args = parser.parse_args()
    if min(args.rows, args.width, args.steps, args.rounds, args.launches) < 1 or args.width & (args.width - 1):
        parser.error("use positive sizes and a power of two for --width")
    run(args)
