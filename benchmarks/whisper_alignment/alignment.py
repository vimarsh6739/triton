"""Recover Whisper's word-alignment path by differentiating its final DTW cost."""

import atexit
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.experimental import Duplicated, autodiff


@triton.jit
def diagonal(costs, distance, k, TOKENS: tl.constexpr, FRAMES: tl.constexpr, WIDTH: tl.constexpr):
    token = 1 + tl.arange(0, WIDTH)
    frame = k - token
    valid = (token <= TOKENS) & (frame >= 1) & (frame <= FRAMES)
    stride = FRAMES + 1
    cell = token * stride + frame
    diagonal_cost = tl.load(distance + cell - stride - 1, valid, other=float("inf"))
    up = tl.load(distance + cell - stride, valid, other=float("inf"))
    left = tl.load(distance + cell - 1, valid, other=float("inf"))
    # Whisper's CUDA traceback prefers diagonal, then up, then left on equal costs.
    best = tl.minimum(tl.minimum(diagonal_cost, up), left)
    local = tl.load(costs + (token - 1) * FRAMES + frame - 1, valid, other=0.0)
    tl.store(distance + cell, best + local, valid)


diagonal_vjp = autodiff(diagonal)


@triton.jit
def _forward(costs, distance, TOKENS: tl.constexpr, FRAMES: tl.constexpr, WIDTH: tl.constexpr):
    for k in range(2, TOKENS + FRAMES + 1):
        tl.debug_barrier()
        diagonal(costs, distance, k, TOKENS, FRAMES, WIDTH)


def alignment_gradient(costs, *, persistent=True, step_vjp=diagonal_vjp):
    """Return the terminal DTW cost and its gradient for finite, float32 CUDA costs."""
    if costs.ndim != 2 or min(costs.shape) < 1 or not costs.is_cuda or costs.dtype != torch.float32:
        raise ValueError("expected a nonempty float32 CUDA tensor with shape [tokens, frames]")
    costs = costs.contiguous()
    # The cached kernels were specialized with a 16-byte-aligned CUDA allocation.
    if persistent and costs.data_ptr() % 16:
        costs = costs.clone()
    tokens, frames = costs.shape
    distance = costs.new_full((tokens + 1, frames + 1), float("inf"))
    distance[0, 0] = 0
    dcosts = torch.zeros_like(costs)
    ddistance = torch.zeros_like(distance)
    ddistance[-1, -1] = 1
    with torch.cuda.device(costs.device):
        if persistent:
            forward, reverse = _persistent_kernels(tokens, frames, costs.device, step_vjp)
            forward[(1, 1, 1)](costs, distance)
            reverse[(1, 1, 1)](costs, dcosts, distance, ddistance)
        else:
            options = dict(TOKENS=tokens, FRAMES=frames, WIDTH=triton.next_power_of_2(tokens), num_warps=1)
            for k in range(2, tokens + frames + 1):
                diagonal[(1,)](costs, distance, k, **options)
            for k in range(tokens + frames, 1, -1):
                step_vjp[(1,)](Duplicated(costs, dcosts), Duplicated(distance, ddistance), k, **options)
    return distance[-1, -1], dcosts


def alignment_path(costs, *, persistent=True, step_vjp=diagonal_vjp):
    """Return Whisper's 2 x path-length CPU array of token and frame indices."""
    _, gradient = alignment_gradient(costs, persistent=persistent, step_vjp=step_vjp)
    # Both coordinates are nondecreasing, so row-major nonzeros are already in path order.
    return np.stack(np.nonzero(gradient.cpu().numpy()))


@lru_cache
def _persistent_kernels(tokens, frames, device, step_vjp=diagonal_vjp):
    options = dict(TOKENS=tokens, FRAMES=frames, WIDTH=triton.next_power_of_2(tokens), num_warps=1)
    dummy = torch.empty(1, dtype=torch.float32, device=device)
    forward = _forward.warmup(dummy, dummy, grid=(1,), **options)
    # Compile the generic integer specialization so every diagonal can call the same step.
    step = step_vjp.warmup(Duplicated(dummy, dummy), Duplicated(dummy, dummy), 3, grid=(1,), **options)
    with TemporaryDirectory() as work:
        reverse = _reverse_sweep(step.asm["ttir"], tokens + frames, Path(work))
    return forward, reverse


atexit.register(_persistent_kernels.cache_clear)


def _reverse_sweep(step_ttir, last, work):
    """Inline Enzyme's generated step into a one-block reverse wavefront."""
    context = ir.context()
    ir.load_dialects(context)
    source = work / "step.ttir"
    source.write_text(step_ttir)
    step = ir.parse_mlir_module(str(source), context)
    step_name = step.get_entry_func_name()
    # Strip source locations and make the step callable by the new kernel.
    body, closing = step.str_nodebug().rsplit("}", 1)
    body = body.replace("tt.func public", "tt.func private", 1)
    ptr = "!tt.ptr<f32>"
    loop = f"""
  tt.func public @reverse(%costs: {ptr}, %dcosts: {ptr}, %distance: {ptr}, %ddistance: {ptr}) {{
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %last = arith.constant {last} : i32
    %count = arith.constant {last - 1} : i32
    scf.for %i = %zero to %count step %one : i32 {{
      ttg.barrier all
      %k = arith.subi %last, %i : i32
      tt.call @{step_name}(%costs, %dcosts, %distance, %ddistance, %k) : ({ptr}, {ptr}, {ptr}, {ptr}, i32) -> ()
    }}
    tt.return
  }}
"""
    source = work / "reverse.ttir"
    source.write_text(body + loop + "}" + closing)
    module = ir.parse_mlir_module(str(source), context)
    manager = ir.pass_manager(context)
    passes.common.add_inliner(manager)
    passes.common.add_symbol_dce(manager)
    manager.run(module, "inline_dtw_vjp")
    source.write_text(module.str_nodebug())
    return triton.compile(str(source), options={"num_warps": 1})
