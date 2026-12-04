"""Print the generated reverse TTIR and check the gradient of SAXPY with respect to y."""

import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff


@triton.jit
def saxpy(s, x, y, a, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, i < n, other=0)
    bias = tl.load(y + i, i < n, other=0)
    tl.store(s + i, a * value + bias, i < n)


@triton.jit
def saxpy_time(s, x, y, a, n, steps, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, i < n, other=0)
    bias = tl.load(y + i, i < n, other=0)
    for _ in range(steps):
        value = a * value + bias
    tl.store(s + i, a * value + bias, i < n)


def run(steps):
    n, block, a = 257, 64, 2.0
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.ones_like(x)
    s = torch.empty_like(x)
    seed = torch.linspace(-1, 1, n, device=x.device)
    ds = seed.clone()
    dy = torch.zeros_like(y)

    kernel = saxpy if steps is None else saxpy_time
    args = () if steps is None else (Const(steps),)
    vjp = autodiff(kernel, mode="ReverseModeCombined")
    compiled = vjp[(triton.cdiv(n, block),)](
        Duplicated(s, ds), Const(x), Duplicated(y, dy), Const(a), Const(n), *args, BLOCK=block,
    )
    print(compiled.asm["ttir"])

    y_ref = y.detach().requires_grad_()
    value = a * x + y_ref
    for _ in range(steps or 0):
        value = a * value + y_ref
    (expected_dy,) = torch.autograd.grad(value, y_ref, seed)
    torch.testing.assert_close(s, value)
    torch.testing.assert_close(dy, expected_dy)
    torch.testing.assert_close(ds, torch.zeros_like(ds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, help="run this many SAXPY updates before the final store")
    options = parser.parse_args()
    if options.steps is not None and options.steps < 0:
        parser.error("--steps must be nonnegative")
    run(options.steps)
