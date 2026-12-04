"""Screen FlexAttention tile shapes on a held-out Wan cross-attention direction."""

import argparse
import csv
from statistics import median

import torch
from triton.runtime.errors import OutOfResources

from benchmark import capture, oracle
from flex_jvp import emitted_kernel, make_jvp


def latency(launch, outputs, expected):
    graph, _ = capture(launch)
    for actual, ref in zip(outputs, expected):
        torch.testing.assert_close(
            ((actual.double() - ref).norm() / ref.norm()).item(), 0.0, rtol=0, atol=0.015
        )
    times = []
    for _ in range(7):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(12):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 12)
    return median(times)


def trial(tile, primals, tangents, expected):
    torch.compiler.reset()
    kernel = emitted_kernel(*primals, tile=tile)

    def primal():
        return kernel.fn[kernel.grid](
            *primals,
            *kernel.auxiliary,
            kernel.output,
            num_warps=kernel.config.num_warps,
            num_stages=kernel.config.num_stages
        )

    primal_us = latency(primal, (kernel.output,), expected[:1])
    try:
        launch, outputs, binary = make_jvp(kernel, primals, tangents)
        return primal_us, latency(launch, outputs, expected), binary.metadata.shared, ""
    except OutOfResources as e:
        return primal_us, "", "", str(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    torch.manual_seed(101)

    def sample(sequence):
        return torch.randn((1, sequence, 12, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)

    primals = sample(1560), sample(512), sample(512)
    tangents = sample(1560), None, None
    expected = oracle(primals, tangents, None)
    with open(args.output, "w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(("M", "N", "primal_us", "jvp_us", "jvp_shared_bytes", "failure"))
        for tile in (
            (64, 32),
            (16, 32),
            (32, 32),
            (16, 64),
            (16, 128),
            (32, 64),
            (64, 64),
            (32, 128),
            (64, 128),
            (128, 32),
            (128, 64),
        ):
            try:
                row = (*tile, *trial(tile, primals, tangents, expected))
            except OutOfResources as e:
                row = (*tile, "", "", "", str(e))
            w.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
