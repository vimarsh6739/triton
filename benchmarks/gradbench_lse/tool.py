"""A GradBench JSON-lines tool for the FP64 LogSumExp primal and gradient."""

import json
import sys
import time
import traceback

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


def evaluate(x, gradient):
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
        reverse_tile[(dst.numel(),)](Duplicated(src, grad), Duplicated(dst, seed),
                                      src.numel(), block, num_warps=1)
        seed = grad
    return seed


def handle(msg):
    kind = msg["kind"]
    if kind == "start":
        return {"tool": "triton-ttir-ad"}
    if kind == "define":
        return {"success": msg["module"] == "lse"}
    if kind != "evaluate":
        return {}
    if msg["module"] != "lse" or msg["function"] not in ("primal", "gradient"):
        raise ValueError("expected lse::primal or lse::gradient")
    raw = msg["input"]
    x = torch.tensor(raw["x"], device="cuda", dtype=torch.float64)
    if not x.numel():
        raise ValueError("the input vector must be nonempty")
    gradient = msg["function"] == "gradient"
    evaluate(x, gradient)
    torch.cuda.synchronize()
    timings = []
    elapsed_ns = 0
    while len(timings) < max(1, raw["min_runs"]) or elapsed_ns < raw["min_seconds"] * 1e9:
        start = time.perf_counter_ns()
        output = evaluate(x, gradient)
        torch.cuda.synchronize()
        duration = time.perf_counter_ns() - start
        elapsed_ns += duration
        timings.append({"name": "evaluate", "nanoseconds": duration})
    if not torch.isfinite(output).all().item():
        raise ArithmeticError("nonfinite result")
    return {"success": True, "output": output.tolist(), "timings": timings}


if __name__ == "__main__":
    for line in sys.stdin:
        message = json.loads(line)
        try:
            response = handle(message)
        except Exception:
            response = {"success": False, "error": traceback.format_exc()}
        print(json.dumps({"id": message["id"], **response}, allow_nan=False), flush=True)
