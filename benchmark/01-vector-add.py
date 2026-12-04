#!/usr/bin/env python3
"""Forward-mode autodiff runtime benchmark for vector addition."""

import torch

import triton
import triton.experimental as texp

from _common import assert_close, check_ir, load_tutorial, run


tutorial = load_tutorial(__file__)
DEVICE = tutorial.DEVICE
add_kernel = tutorial.add_kernel


def benchmark():
    torch.manual_seed(100)
    size = 98432
    x = torch.rand(size, device=DEVICE)
    y = torch.rand(size, device=DEVICE)
    dx = torch.full_like(x, 2.0)
    dy = torch.full_like(y, 3.0)
    output = torch.empty_like(x)
    doutput = torch.empty_like(x)
    grid = (triton.cdiv(size, 1024),)
    compiled = texp.fwddiff(add_kernel)[grid](
        texp.Duplicated(x, dx),
        texp.Duplicated(y, dy),
        texp.Duplicated(output, doutput),
        texp.Const(size),
        BLOCK_SIZE=1024,
    )
    torch.cuda.synchronize()

    check_ir(compiled, "add_kernel", ("arith.addf",))
    assert_close("primal", output, x + y, atol=0, rtol=0)
    assert_close("tangent", doutput, dx + dy, atol=0, rtol=0)


if __name__ == "__main__":
    run("vector_add", benchmark)
