#!/usr/bin/env python3
"""Forward-mode autodiff runtime benchmark for matrix multiplication."""

import torch

import triton
import triton.experimental as texp

from _common import assert_close, check_ir, load_tutorial, run


tutorial = load_tutorial(__file__)
DEVICE = tutorial.DEVICE
matmul_kernel = tutorial.matmul_kernel.fn


def benchmark():
    torch.manual_seed(102)
    M = N = 32
    K = 64
    a = (torch.randn((M, K), device=DEVICE, dtype=torch.float16) * 0.2).contiguous()
    b = (torch.randn((K, N), device=DEVICE, dtype=torch.float16) * 0.2).contiguous()
    da = (torch.randn((M, K), device=DEVICE, dtype=torch.float16) * 0.1).contiguous()
    db = (torch.randn((K, N), device=DEVICE, dtype=torch.float16) * 0.1).contiguous()
    c = torch.empty((M, N), device=DEVICE, dtype=torch.float16)
    dc = torch.zeros_like(c)
    compiled = texp.fwddiff(matmul_kernel)[(1,)](
        texp.Duplicated(a, da),
        texp.Duplicated(b, db),
        texp.Duplicated(c, dc),
        texp.Const(M),
        texp.Const(N),
        texp.Const(K),
        texp.Const(a.stride(0)),
        texp.Const(a.stride(1)),
        texp.Const(b.stride(0)),
        texp.Const(b.stride(1)),
        texp.Const(c.stride(0)),
        texp.Const(c.stride(1)),
        BLOCK_SIZE_M=32,
        BLOCK_SIZE_N=32,
        BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        ACTIVATION="",
        num_warps=4,
        num_stages=2,
    )
    torch.cuda.synchronize()

    ref_c = (a.float() @ b.float()).half()
    ref_dc = (da.float() @ b.float() + a.float() @ db.float()).half()
    check_ir(compiled, "matmul_kernel", ("scf.for", "tt.dot"))
    assert_close("primal", c, ref_c, atol=2e-2)
    assert_close("tangent", dc, ref_dc, atol=2e-2)


if __name__ == "__main__":
    run("matmul", benchmark)
