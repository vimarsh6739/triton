"""Time the output and all-five-input JVP of FLA's gated delta rule."""

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path
from functools import partial

import torch
import torch.nn.functional as F
import triton
from fla.ops.gated_delta_rule.chunk_jvp import chunk_gated_delta_rule_jvp_ref
from fla.ops.gated_delta_rule.custom_ops import chunk_gated_delta_rule_jvp_op
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

from kernels import recurrence, recurrent_jvp


def make_inputs(length, count, seed):
    torch.manual_seed(seed)
    shape = (1, length, 16, 128)
    q, k, v = (torch.randn(shape, device="cuda") for _ in range(3))
    g = F.logsigmoid(torch.randn(shape[:-1], device="cuda"))
    beta = torch.rand_like(g)
    inputs = (q, F.normalize(k, dim=-1), v, g, beta)
    directions = tuple(torch.randn(count, *x.shape, device="cuda") for x in inputs)
    return inputs, directions


def chunked_torch(source):
    spec = importlib.util.spec_from_file_location("fla_comparison", source / "benchmarks/ops/benchmark_gdn_jvp.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Dynamo imports the traced function's module by name.
    spec.loader.exec_module(module)

    def value(q, k, v, g, beta):
        return module.torch_chunk_gdn(q, k, v, g, beta, q.shape[-1] ** -0.5)

    def apply(inputs, tangents):
        # The primal is independent of direction, so return a single copy.
        return torch.vmap(lambda *d: torch.func.jvp(value, inputs, d), out_dims=(None, 0))(*tangents)

    return torch.compile(apply, fullgraph=True, dynamic=False)


def fp64_oracle(inputs, directions):
    x = tuple(v.double() for v in inputs)
    d = tuple(v.double() for v in directions)
    if x[0].shape[1] <= 64:
        def value(q, k, v, g, beta):
            return naive_recurrent_gated_delta_rule(q, k, v, beta, g)[0]
        return torch.vmap(lambda *dv: torch.func.jvp(value, x, dv), out_dims=(None, 0))(*d)
    return chunk_gated_delta_rule_jvp_ref(*x, *d)


def relative_error(actual, reference):
    assert actual.shape == reference.shape, (actual.shape, reference.shape)
    return ((actual.double() - reference).norm() / reference.norm()).item()


def check(methods, inputs, directions, seed, length, count):
    reference = fp64_oracle(inputs, directions)
    rows = []
    for name, fn in methods.items():
        outputs = fn(inputs, directions)
        value_error, tangent_error = (relative_error(a, b) for a, b in zip(outputs, reference))
        if not (value_error < 0.005 and tangent_error < 0.005):
            raise AssertionError((name, seed, length, count, value_error, tangent_error))
        rows.append((length, count, seed, name, value_error, tangent_error))
    return rows


def device_bench(methods, inputs, directions, rounds):
    graphs = {}
    for name, fn in methods.items():
        fn(inputs, directions)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = fn(inputs, directions)
        graphs[name] = (graph, outputs)
    rng = random.Random(901)
    methods_in_order = list(graphs)
    for trial in range(rounds):
        rng.shuffle(methods_in_order)
        for order, name in enumerate(methods_in_order):
            graph, _ = graphs[name]
            for _ in range(2):
                graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(8):
                graph.replay()
            end.record()
            end.synchronize()
            yield trial, order, name, start.elapsed_time(end) * 1000 / 8


def write(path, columns, rows):
    with path.open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def main(argv=None, *, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fla", type=Path, required=True, help="FLA checkout containing PR 1784")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--directions", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--torch-compiled", action="store_true", help="include the author's chunked torch.func.jvp control")
    a = parser.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    methods = {"ttir": recurrent_jvp, "hand_recurrent": lambda x, d: recurrent_jvp(x, d, hand=True),
               "fla_chunk": lambda x, d: chunk_gated_delta_rule_jvp_op(*x, *d)}
    if case is not None:
        if case.variant == "original":
            methods = {"fla_chunk": methods["fla_chunk"]}
        else:
            methods = {"ttir": partial(recurrent_jvp, derivative=case.fwddiff(recurrence))}
    if a.torch_compiled:
        methods["torch_compiled"] = chunked_torch(a.fla)
    prefix = f"t{a.length}-d{a.directions}"
    checks = []
    for seed in (42, 123):
        inputs, directions = make_inputs(a.length, a.directions, seed)
        checks.extend(check(methods, inputs, directions, seed, a.length, a.directions))
    write(a.output / f"{prefix}-checks.csv", ("length", "directions", "seed", "method", "value_rel_l2", "jvp_rel_l2"), checks)
    timings = [(a.length, a.directions, *sample) for sample in device_bench(methods, inputs, directions, a.rounds)]
    write(a.output / f"{prefix}-times.csv", ("length", "directions", "round", "order", "method", "us"), timings)
    print(prefix, {m: round(sorted(r[-1] for r in timings if r[-2] == m)[a.rounds // 2], 3) for m in methods}, flush=True)
    env = {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(), "dtype": str(inputs[0].dtype)}
    (a.output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
