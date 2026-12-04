#!/usr/bin/env python3
"""Forward-mode autodiff runtime benchmark for fused softmax."""

import torch

import triton
import triton.experimental as texp

from _common import assert_close, check_ir, load_tutorial, run


tutorial = load_tutorial(__file__)
DEVICE = tutorial.DEVICE
softmax_kernel = tutorial.softmax_kernel


def benchmark():
    torch.manual_seed(101)
    rows, cols, block_size = 13, 781, 1024
    x = torch.randn((rows, cols), device=DEVICE, dtype=torch.float32)
    dx = torch.randn_like(x)
    y = torch.empty_like(x)
    dy = torch.zeros_like(x)
    compiled = texp.fwddiff(softmax_kernel, keep_temps=True)[(3,)](
        texp.Duplicated(y, dy),
        texp.Duplicated(x, dx),
        texp.Const(x.stride(0)),
        texp.Const(y.stride(0)),
        texp.Const(rows),
        texp.Const(cols),
        BLOCK_SIZE=block_size,
        num_stages=2,
        num_warps=4,
    )
    torch.cuda.synchronize()

    ref_y = torch.softmax(x, dim=1)
    ref_dy = ref_y * (dx - (ref_y * dx).sum(dim=1, keepdim=True))
    check_ir(compiled, "softmax_kernel", ("scf.for", "tt.reduce"))
    assert_close("primal", y, ref_y, atol=2e-6, rtol=1e-5)
    assert_close("tangent", dy, ref_dy, atol=3e-6, rtol=1e-5)


if __name__ == "__main__":
    run("softmax", benchmark)
