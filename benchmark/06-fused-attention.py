#!/usr/bin/env python3
"""Forward-mode autodiff runtime benchmark for fused attention."""

import torch

import triton
import triton.experimental as texp

from _common import assert_close, check_ir, load_tutorial, run


DEVICE = triton.runtime.driver.active.get_active_torch_device()


_attn_fwd = load_tutorial(__file__)._attn_fwd.fn


def benchmark():
    torch.manual_seed(105)
    Z, H = 4, 2
    N_CTX, HEAD_DIM = 128, 64
    sm_scale = 0.5
    shape = (Z, H, N_CTX, HEAD_DIM)
    q = (torch.randn(shape, device=DEVICE, dtype=torch.float16) * 0.2).contiguous()
    k = (torch.randn(shape, device=DEVICE, dtype=torch.float16) * 0.2).contiguous()
    v = (torch.randn(shape, device=DEVICE, dtype=torch.float16) * 0.2).contiguous()
    dq = (torch.randn_like(q) * 0.1).contiguous()
    dk = (torch.randn_like(k) * 0.1).contiguous()
    dv = (torch.randn_like(v) * 0.1).contiguous()
    o, do = torch.empty_like(q), torch.zeros_like(q)
    softmax_lse = torch.empty((Z, H, N_CTX), device=DEVICE, dtype=torch.float32)
    dsoftmax_lse = torch.zeros_like(softmax_lse)

    def alloc_fn(size, align, stream):
        del align, stream
        return torch.empty(size, dtype=torch.int8, device=DEVICE)

    triton.set_allocator(alloc_fn)
    grid = (triton.cdiv(N_CTX, 64), Z * H, 1)
    compiled = texp.fwddiff(_attn_fwd)[grid](
        texp.Const(sm_scale),
        texp.Duplicated(softmax_lse, dsoftmax_lse),
        texp.Const(Z),
        texp.Const(H),
        texp.Duplicated(q, dq),
        texp.Duplicated(k, dk),
        texp.Duplicated(v, dv),
        texp.Duplicated(o, do),
        N_CTX=N_CTX,
        HEAD_DIM=HEAD_DIM,
        BLOCK_M=64,
        BLOCK_N=32,
        FP8_OUTPUT=False,
        STAGE=1,
        warp_specialize=False,
        IS_HOPPER=False,
        num_warps=4,
        num_stages=2,
    )
    torch.cuda.synchronize()

    def reference(q_arg, k_arg, v_arg):
        scores = torch.matmul(q_arg, k_arg.transpose(2, 3)) * sm_scale
        probs = torch.softmax(scores.float(), dim=-1).to(q_arg.dtype)
        return torch.matmul(probs, v_arg).half()

    ref_o, ref_do = torch.func.jvp(reference, (q, k, v), (dq, dk, dv))
    check_ir(compiled, "_attn_fwd", ("scf.for", "tt.dot"))
    assert_close("primal", o, ref_o, atol=1e-2)
    assert_close("tangent", do, ref_do, atol=3e-2, rtol=1e-2)


if __name__ == "__main__":
    run("attention", benchmark)
