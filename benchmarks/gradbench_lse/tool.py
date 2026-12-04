"""A GradBench JSON-lines tool for the FP64 LogSumExp primal and gradient."""

from functools import partial
import json
import sys
import traceback

from gradbench.wrap import multiple_runs
import torch
import triton
import triton.language as tl
from triton.experimental import Duplicated, autodiff


@triton.jit
def tile_lse(X, Y, N, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    index = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, mask=index < N, other=-float("inf"))
    shift = tl.max(x, axis=0)
    result = shift + tl.log(tl.sum(tl.exp(x - shift), axis=0))
    tl.store(Y + block, result)


reverse_tile = autodiff(tile_lse)


def evaluate(x, gradient, reverse=reverse_tile):
    # logsumexp(logsumexp(blocks)) is the logsumexp over the original vector.
    levels = [x]
    block = 256
    while True:
        src = levels[-1]
        count = triton.cdiv(src.numel(), block)
        dst = src.new_empty(count)
        tile_lse[(count,)](src, dst, src.numel(), block, num_warps=1)
        levels.append(dst)
        if count == 1:
            break
    if not gradient:
        return levels[-1][0]
    seed = torch.ones_like(levels[-1])
    for i in reversed(range(len(levels) - 1)):
        src, dst = levels[i:i + 2]
        grad = torch.zeros_like(src)
        reverse[(dst.numel(),)](Duplicated(src, grad), Duplicated(dst, seed),
                                      src.numel(), block, num_warps=1)
        seed = grad
    return seed


def evaluator(gradient, method=evaluate):
    def prepare(raw):
        x = torch.tensor(raw["x"], device="cuda", dtype=torch.float64)
        if not x.numel():
            raise ValueError("the input vector must be nonempty")
        method(x, gradient)  # Warm the compiled kernels outside the timer.
        torch.cuda.synchronize()
        return x

    @multiple_runs(pre=prepare, post=lambda out: out.tolist(), min_runs=lambda raw: max(1, raw["min_runs"]))
    def run(x):
        output = method(x, gradient)
        torch.cuda.synchronize()
        return output

    return run.wrapped


functions = {"primal": evaluator(False), "gradient": evaluator(True)}


def handle(msg, functions=functions):
    if msg["kind"] == "start":
        return {"tool": "triton-ttir-ad"}
    if msg["kind"] == "define":
        return {"success": msg["module"] == "lse"}
    if msg["kind"] == "evaluate":
        if msg["module"] != "lse":
            raise ValueError("expected the lse module")
        return functions[msg["function"]](msg["input"])
    return {}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--placement", choices=("none", "pre", "post", "both"))
    group.add_argument("--upstream-torch", action="store_true", help="time GradBench's PyTorch derivative on CUDA")
    args = parser.parse_args()
    if args.placement is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from test_utils import Pipeline

        reverse = Pipeline(args.placement).autodiff(tile_lse)
        functions = {"primal": evaluator(False), "gradient": evaluator(True, partial(evaluate, reverse=reverse))}
    elif args.upstream_torch:
        from gradbench.tools.pytorch.lse import logsumexp
        from torch.autograd.functional import vjp

        def upstream(x, gradient):
            if gradient:
                return vjp(logsumexp, x, v=x.new_tensor(1.0))[1]
            return logsumexp(x)

        functions = {"primal": evaluator(False, method=upstream), "gradient": evaluator(True, method=upstream)}

    for line in sys.stdin:
        message = json.loads(line)
        try:
            response = handle(message)
            result = json.dumps({"id": message["id"], **response}, allow_nan=False)
        except Exception:
            result = json.dumps({"id": message["id"], "success": False, "error": traceback.format_exc()})
        print(result, flush=True)
