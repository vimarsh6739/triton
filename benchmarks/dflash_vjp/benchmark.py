"""Benchmark a per-request, scalar-query attention VJP with fixed keys and values."""

import argparse
import csv
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff


@triton.jit
def serve(q, k, v, out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    key = tl.load(k + row * N + i, i < N, other=0.)
    value = tl.load(v + row * N + i, i < N, other=0.)
    query = tl.load(q + row)
    prob = tl.softmax(tl.where(i < N, query * key, -float("inf")))
    tl.store(out + row, tl.sum(prob * value, 0))


@triton.jit
def hand_combined(q, k, v, out, dout, dq, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    key = tl.load(k + row * N + i, i < N, other=0.)
    value = tl.load(v + row * N + i, i < N, other=0.)
    query = tl.load(q + row)
    prob = tl.softmax(tl.where(i < N, query * key, -float("inf")))
    result = tl.sum(prob * value, 0)
    tl.store(out + row, result)
    seed = tl.load(dout + row)
    tl.store(dout + row, 0.)
    derivative = tl.sum(prob * (value - result) * key, 0)
    # Each program exclusively owns its row of dq.
    tl.store(dq + row, tl.load(dq + row) + seed * derivative)


def make_launchers(q, k, v, warps, detach_shift, *, differentiate=autodiff, method=None):
    rows, keys = k.shape
    options = dict(N=keys, BLOCK=triton.next_power_of_2(keys), num_warps=warps)

    def hand(out, dout, dq):
        return hand_combined[(rows,)](q, k, v, out, dout, dq, **options)

    def generated(**kwargs):
        reverse = differentiate(serve, mode="ReverseModeCombined", **kwargs)

        def launch(out, dout, dq):
            return reverse[(rows,)](Duplicated(q, dq), Const(k), Const(v), Duplicated(out, dout), **options)

        return launch

    if method == "hand":
        return {"hand": hand}
    if method == "generated":
        return {"generated": generated()}

    # An explicit empty hook keeps the pre-existing reverse pipeline. Omitting
    # hooks exercises the public default on the fixed-pipeline frontend.
    launchers = {"hand": hand, "ad_previous": generated(pre_ad=""), "ad_default": generated()}
    if detach_shift:
        launchers["ad_detached"] = generated(
            pre_ad="loop-invariant-code-motion,detach-triton-softmax-shift", post_ad="cse")
    return launchers


def reference(q, k, v, seed):
    query = q.double().requires_grad_()
    weights = torch.softmax(query[:, None] * k.double(), dim=1)
    out = (weights * v.double()).sum(dim=1)
    grad, = torch.autograd.grad(out, query, seed.double())
    return out.detach(), grad


def measure_shape(args, keys, warps, writer, metadata, *, differentiate=autodiff, method=None):
    rows, launches = args.rows, args.launches
    gen = torch.Generator(device="cuda").manual_seed(137 + keys)
    q = torch.randn(rows, generator=gen, device="cuda").clamp(-2.5, 2.5)
    k = torch.randn(rows, keys, generator=gen, device="cuda")
    v = torch.randn(rows, keys, generator=gen, device="cuda")
    seed = torch.randn(rows, generator=gen, device="cuda")
    initial = torch.randn(rows, generator=gen, device="cuda")
    expected_out, expected_grad = reference(q, k, v, seed)

    # Each launch in a graph consumes a fresh seed and accumulates the adjoint into
    # its own nonzero dq. All methods use the same buffers, including the K/V cache.
    seeds = seed.repeat(launches, 1)
    initial_grads = initial.repeat(launches, 1)
    douts = torch.empty_like(seeds)
    grads = torch.empty_like(seeds)
    outputs = torch.empty_like(seeds)
    launchers = make_launchers(q, k, v, warps, args.detach_shift, differentiate=differentiate, method=method)
    graphs = {}
    timing = {name: [] for name in launchers}
    shape_metadata = {}
    for name, launch in launchers.items():
        douts.copy_(seeds)
        grads.copy_(initial_grads)
        compiled = launch(outputs[0], douts[0], grads[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for output, dout, dq in zip(outputs.unbind(), douts.unbind(), grads.unbind()):
                launch(output, dout, dq)
        graphs[name] = graph
        outputs.fill_(float("nan"))
        douts.copy_(seeds)
        grads.copy_(initial_grads)
        graph.replay()
        delta = grads.double() - initial_grads.double()
        torch.testing.assert_close(outputs.double(), expected_out.expand_as(outputs), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(delta, expected_grad.expand_as(delta), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(douts, torch.zeros_like(douts), rtol=0., atol=0.)
        shape_metadata[name] = {
            "cubin_sha256": hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
            "registers_per_thread": compiled.n_regs, "spills": compiled.n_spills,
            "ttir_reductions": compiled.asm["ttir"].count('"tt.reduce"'),
            "ttir_atomics": compiled.asm["ttir"].count("tt.atomic_rmw"),
            "ptx_block_barriers": compiled.asm["ptx"].count("bar.sync"),
            "ptx_shuffles": compiled.asm["ptx"].count("shfl.sync"),
            "max_abs_output_error": (outputs.double() - expected_out).abs().max().item(),
            "max_abs_dq_error": (delta - expected_grad).abs().max().item(),
        }
        if args.dump_ir:
            args.dump_ir.mkdir(parents=True, exist_ok=True)
            for stage in ("ttir", "ptx", "sass"):
                (args.dump_ir / f"{name}-{keys}-w{warps}.{stage}").write_text(compiled.asm[stage])
            shape_metadata[name]["sass_sha256"] = hashlib.sha256(compiled.asm["sass"].encode()).hexdigest()
            (args.dump_ir / f"{name}-{keys}-w{warps}.cubin").write_bytes(compiled.asm["cubin"])

    # CUDA graph capture records launches and consumes no timed Python dispatch.
    # Reset on the event stream before every replay. Events enclose only the graph.
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    schedule = random.Random(943 + keys)

    def sample_round():
        order = list(graphs)
        schedule.shuffle(order)
        for name in order:
            douts.copy_(seeds)
            grads.copy_(initial_grads)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            yield name, 1000 * start.elapsed_time(end) / launches

    warmups = 0
    deadline = time.perf_counter() + 0.25
    while warmups < args.warmup or time.perf_counter() < deadline:
        list(sample_round())
        warmups += 1
    shape_metadata["warmup_rounds"] = warmups
    schedule.seed(943 + keys)
    for rep in range(args.rounds):
        for name, us in sample_round():
            timing[name].append(us)
            writer.writerow([rows, keys, warps, launches, rep, name, f"{us:.6f}"])

    metadata[f"{keys}-w{warps}"] = shape_metadata
    summary = [f"{name} {statistics.median(times):.3f} us" for name, times in timing.items()]
    print(f"keys={keys:5d} warps={warps:2d}  " + "  ".join(summary), flush=True)


    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--keys", type=int, nargs="+", default=[2, 64, 256, 1024, 4096, 8192])
    parser.add_argument("--warps", type=int, nargs="+", choices=(1, 2, 4, 8, 16, 32), default=[4])
    parser.add_argument("--launches", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=41)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--detach-shift", action="store_true", help="include the optional softmax shift derivative pass")
    parser.add_argument("--csv", type=Path, required=True, help="write per-replay timings and sibling JSON metadata")
    parser.add_argument("--dump-ir", type=Path, help="dump the compared TTIR, PTX, SASS and cubins")
    args = parser.parse_args()
    if min(args.rows, *args.keys, args.rounds, args.launches) < 1 or args.warmup < 0:
        parser.error("rows, key counts, rounds and launches must be positive, and warmup nonnegative")
    device = torch.cuda.get_device_properties(0)
    metadata = {
        "device": device.name, "compute_capability": [device.major, device.minor],
        "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
        "rows": args.rows, "num_warps": args.warps, "launches_per_replay": args.launches,
        "minimum_warmup_rounds": args.warmup, "minimum_warmup_seconds": 0.25, "rounds": args.rounds,
        "detach_shift": args.detach_shift,
        "kernels": {},
    }
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["rows", "keys", "num_warps", "launches", "round", "variant", "us_per_launch"])
        for keys in args.keys:
            for warps in args.warps:
                measure_shape(args, keys, warps, writer, metadata["kernels"])
                output.flush()
    args.csv.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
