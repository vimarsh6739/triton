"""Measure paired forward-plus-tangent attention calls with CUDA graph replay."""

import argparse
import csv
import random
from pathlib import Path

import torch

from flex_jvp import emitted_kernel, make_jvp
from triton.experimental import fwddiff
from rcm_control import load_kernel, make_control


def softcap(score, batch, head, q_pos, kv_pos):
    return 3 * torch.tanh(score / 3)


def relative_bias(score, batch, head, q_pos, kv_pos):
    return score + (q_pos - kv_pos)


def math_attention(q, k, v, mod):
    scores = (q @ k.mT).float() * (q.size(-1) ** -0.5)
    if mod == "softcap":
        scores = 3 * torch.tanh(scores / 3)
    elif mod == "relative":
        rows = torch.arange(q.shape[2], device=q.device)
        cols = torch.arange(k.shape[2], device=k.device)
        scores = scores + (rows[:, None] - cols[None, :])
    return scores.softmax(-1).to(v.dtype) @ v


def dense_jvp(primals, tangents, mod):
    q, k, v = primals
    if tangents[0] is None:
        return torch.func.jvp(lambda x: math_attention(q, k, x, mod), (v,), (tangents[2],))
    if tangents[1] is None:
        return torch.func.jvp(lambda x: math_attention(x, k, v, mod), (q,), (tangents[0],))
    return torch.func.jvp(lambda q, k, v: math_attention(q, k, v, mod), primals, tangents)


def oracle(primals, tangents, mod):
    q, k, v = [x.double() for x in primals]
    dq, dk, dv = [dx.double() if dx is not None else None for dx in tangents]
    ks = k.mT * q.size(-1) ** -0.5
    oe, de = [], []
    # Bound FP64 temporary storage independently of the video length.
    for start in range(0, q.size(2), 128):
        block = q[:, :, start : start + 128]
        s = block @ ks
        ds = dq[:, :, start : start + 128] @ ks if dq is not None else torch.zeros_like(s)
        if dk is not None:
            ds = ds + (block @ dk.mT) * q.size(-1) ** -0.5
        if mod == "relative":
            rows = torch.arange(start, start + block.shape[2], device=q.device)
            cols = torch.arange(k.shape[2], device=k.device)
            s = s + (rows[:, None] - cols[None, :])
        if mod == "softcap":
            u = torch.tanh(s / 3)
            ds = ds * (1 - u.square())
            s = 3 * u
        p = s.softmax(-1)
        dp = p * (ds - (ds * p).sum(-1, keepdim=True))
        oe.append(p @ v)
        de.append(dp @ v if dv is None else dp @ v + p @ dv)
    return torch.cat(oe, 2), torch.cat(de, 2)


def capture(launch):
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = launch()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def run(args, *, case=None):
    outdir = args.output
    outdir.mkdir(parents=True, exist_ok=True)
    run_controls = case is None or case.variant == "original"
    run_ad = case is None or case.variant != "original"
    differentiate = fwddiff if case is None else case.fwddiff
    if run_controls:
        shipped = load_kernel(args.rcm)
        pruned = load_kernel(args.rcm, query_only=True)
    cases = {
        "wan-cross": (1560, 512, 12, 128, "q", None),
        "wan-cross-4frames": (6240, 512, 12, 128, "q", None),
        "dense-self": (512, 512, 12, 128, "qkv", None),
        "softcap": (512, 512, 12, 128, "qkv", "softcap"),
        "tritonbench-value": (128, 128, 16, 128, "v", None),
        "tritonbench-noop": (128, 128, 16, 128, "qkv", None),
        "tritonbench-rel": (128, 128, 16, 128, "qkv", "relative"),
    }
    fields = ("case", "seed", "round", "method", "us", "primal_rel_l2", "tangent_rel_l2", "ttir_dots")
    for name in args.cases:
        torch.compiler.reset()
        queries, keys, heads, width, active, mod = cases[name]
        with (outdir / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            for seed in args.seeds:
                torch.manual_seed(seed)

                def sample(s):
                    if name.startswith("tritonbench-"):
                        return torch.rand((8, heads, s, width), device="cuda", dtype=torch.bfloat16)
                    return torch.randn((1, s, heads, width), device="cuda", dtype=torch.bfloat16).transpose(
                        1, 2
                    )

                primals = (sample(queries), sample(keys), sample(keys))
                tangents = tuple(
                    sample(n) if arg in active else None for arg, n in zip("qkv", (queries, keys, keys))
                )
                expected = oracle(primals, tangents, mod)
                launches = {}
                dots = {}
                if run_ad:
                    kernel = emitted_kernel(
                        *primals,
                        score_mod={"relative": relative_bias, "softcap": softcap, None: None}[mod],
                        tile=(64, 32),
                    )
                    launch, out, compiled = make_jvp(kernel, primals, tangents, differentiate=differentiate)
                    launches["flex_ttir"] = launch, out
                    dots["flex_ttir"] = compiled.asm["ttir"].count("tt.dot ")
                    if active == "q":
                        zeros = tuple(
                            dx if dx is not None else torch.zeros_like(x) for dx, x in zip(tangents, primals)
                        )
                        launch, out, compiled = make_jvp(kernel, primals, zeros, differentiate=differentiate)
                        launches["flex_ttir_zero_buffers"] = launch, out
                        dots["flex_ttir_zero_buffers"] = compiled.asm["ttir"].count("tt.dot ")
                        for method, tile in (
                            ("flex_ttir_query_tile", args.query_tile),
                            ("flex_ttir_primal_tile", args.primal_tile),
                        ):
                            if tile is not None:
                                candidate = emitted_kernel(*primals, tile=tile)
                                launch, out, compiled = make_jvp(candidate, primals, tangents, differentiate=differentiate)
                                launches[method] = launch, out
                                dots[method] = compiled.asm["ttir"].count("tt.dot ")
                if run_controls:
                    if active == "v":
                        sdpa = torch.nn.functional.scaled_dot_product_attention
                        q, k, v = primals
                        launches["sdpa_twice"] = lambda: (sdpa(q, k, v), sdpa(q, k, tangents[2])), None
                        launches["rcm_value_specialized"] = make_control(
                            load_kernel(args.rcm, value_only=True), primals, tangents
                        )
                    if mod is None:
                        launches["rcm"] = make_control(shipped, primals, tangents)
                        if active == "q":
                            launches["rcm_query_specialized"] = make_control(pruned, primals, tangents)
                    elif mod == "relative":
                        modified = load_kernel(args.rcm, score_mod=mod)
                        launches["rcm_score_modified"] = make_control(modified, primals, tangents)
                    dense = torch.compile(
                        lambda: dense_jvp(primals, tangents, mod), fullgraph=True, dynamic=False
                    )
                    launches["compiled_torch_jvp"] = dense, None
                graphs, errors, outputs = {}, {}, {}
                for method, (launch, out) in launches.items():
                    graph, returned = capture(launch)
                    graphs[method] = graph
                    outputs[method] = returned if out is None else out
                    e = tuple(
                        ((x.double() - ref).norm() / ref.norm()).item()
                        for x, ref in zip(outputs[method], expected)
                    )
                    if not all(v < 0.015 for v in e):
                        raise ValueError(f"{name}/{method} missed 1.5% FP64 relative L2 threshold: {e}")
                    errors[method] = e
                    print(name, seed, method, "checked", e, flush=True)
                rng = random.Random(seed)
                for rep in range(args.rounds):
                    order = list(graphs)
                    rng.shuffle(order)
                    for method in order:
                        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start.record()
                        for _ in range(args.replays):
                            graphs[method].replay()
                        end.record()
                        end.synchronize()
                        us = start.elapsed_time(end) * 1000 / args.replays
                        primal, tangent = errors[method]
                        writer.writerow(
                            dict(
                                case=name,
                                seed=seed,
                                round=rep,
                                method=method,
                                us=us,
                                primal_rel_l2=primal,
                                tangent_rel_l2=tangent,
                                ttir_dots=dots.get(method, ""),
                            )
                        )
                stream.flush()
                print("timed", name, seed, flush=True)
                del graphs, outputs
    return args.cases


def main(argv=None, *, case=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rcm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cases",
        nargs="+",
        default=[
            "wan-cross",
            "wan-cross-4frames",
            "dense-self",
            "tritonbench-noop",
            "tritonbench-value",
            "tritonbench-rel",
        ],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 43])
    p.add_argument(
        "--query-tile",
        default=(128, 32),
        nargs=2,
        type=int,
        metavar=("M", "N"),
        help="also time a held-out tile on query-only cases",
    )
    p.add_argument(
        "--primal-tile",
        default=(128, 64),
        nargs=2,
        type=int,
        metavar=("M", "N"),
        help="also time the tile selected for the primal on query-only cases",
    )
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--replays", type=int, default=12)
    return run(p.parse_args(argv), case=case)


if __name__ == "__main__":
    main()
