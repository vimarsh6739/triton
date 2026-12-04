"""Time the rotation and all first derivatives for one RoPE-ViT attention block."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median

import torch
from torch.func import vjp

from kernels import run


def apply_cis(q, k, cis):
    def rotate(x):
        value = torch.view_as_complex(x.to(cis.real.dtype).unflatten(-1, (-1, 2)))
        return torch.view_as_real(value * cis).flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)


def original(q, k, freq, tx, ty):
    phase = tx[:, None] * freq[0, :, None] + ty[:, None] * freq[1, :, None]
    return apply_cis(q, k, torch.polar(torch.ones_like(phase), phase))


def real(q, k, freq, tx, ty):
    phase = tx[:, None] * freq[0, :, None] + ty[:, None] * freq[1, :, None]
    c, s = phase.cos(), phase.sin()

    def rotate(x):
        even, odd = x[..., ::2].to(freq.dtype), x[..., 1::2].to(freq.dtype)
        return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)


def forward_backward(fn):
    def call(q, k, freq, tx, ty, seed):
        value, back = vjp(lambda a, b, f: fn(a, b, f, tx, ty), q, k, freq)
        return *value, *back((seed[0], seed[1]))

    return call


def graph(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    item = torch.cuda.CUDAGraph()
    with torch.cuda.graph(item):
        result = fn()
    return item, result


def run_case(batch, width, dtype, rounds, writers, case=None):
    n, heads, dim = width**2, 6, 64
    x = torch.randn(batch, n + 1, 3, heads, dim, device="cuda", dtype=dtype)
    q, k = (x[:, 1:, col].transpose(1, 2) for col in (0, 1))
    freq = torch.randn(2, heads, dim // 2, device="cuda") * 0.3
    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    tx, ty = idx % width, idx.div(width, rounding_mode="floor")
    seed = torch.randn(2, batch, heads, n, dim, device="cuda", dtype=dtype)
    ref = forward_backward(original)(
        q.double(), k.double(), freq.double(), tx.double(), ty.double(), seed.double()
    )
    # Real-valued control avoids Inductor's limited complex code generation.
    compiled = torch.compile(forward_backward(real), fullgraph=True, dynamic=False)
    methods = {
        "published_torch": lambda: forward_backward(original)(q, k, freq, tx, ty, seed),
        "compiled_real": lambda: compiled(q, k, freq, tx, ty, seed),
        "hand_tile": lambda: run(x, freq, seed, width, "hand"),
        "ttir_tile": lambda: run(x, freq, seed, width, "ttir"),
    }
    if case is not None:
        if case.variant == "original":
            methods = {"published_torch": methods["published_torch"]}
        else:
            methods = {"ttir_tile": lambda: run(x, freq, seed, width, "ttir", case.pipeline)}
    captured = {}
    for name, fn in methods.items():
        print("checking", batch, width, dtype, name, flush=True)
        values = fn()
        for field, a, b in zip(("q_out", "k_out", "dq", "dk", "dfreq"), values, ref, strict=True):
            diff = a.double() - b
            rel = (diff.norm() / b.norm()).item()
            writers[1].writerow((batch, width, str(dtype), name, field, rel, diff.abs().max().item()))
            tolerance = 0.004 if dtype == torch.bfloat16 and field != "dfreq" else 0.00002
            if rel > tolerance or not torch.isfinite(diff).all():
                raise AssertionError((name, field, rel, tolerance))
        captured[name] = graph(fn)
    rng = random.Random(131)
    samples = {name: [] for name in methods}
    for round_id in range(rounds):
        names = list(methods)
        rng.shuffle(names)
        for place, name in enumerate(names):
            item, result = captured[name]
            # Prime this same graph so transitions do not time caching a new set of pointers.
            item.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(12):
                item.replay()
            end.record()
            end.synchronize()
            us = 1000 * start.elapsed_time(end) / 12
            writers[0].writerow((batch, width, str(dtype), round_id, place, name, us))
            samples[name].append(us)
    print(
        "medians",
        batch,
        width,
        dtype,
        {name: round(median(s), 3) for name, s in samples.items()},
        flush=True,
    )


def main(argv=None, *, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--cases", default="1:14:fp32,8:14:bf16,8:24:bf16")
    args = parser.parse_args(argv)
    torch.manual_seed(1701)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "timings.csv").open("w", newline="") as tf,
        (args.output / "checks.csv").open("w", newline="") as cf,
    ):
        writers = [csv.writer(stream, lineterminator="\n") for stream in (tf, cf)]
        writers[0].writerow(("batch", "patch_side", "dtype", "round", "order", "method", "us"))
        writers[1].writerow(("batch", "patch_side", "dtype", "method", "tensor", "relative_l2", "max_abs"))
        for spec in args.cases.split(","):
            b, side, dtype = spec.split(":")
            run_case(
                int(b),
                int(side),
                {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype],
                args.rounds,
                writers,
                case,
            )
            tf.flush()
            cf.flush()


if __name__ == "__main__":
    main()
