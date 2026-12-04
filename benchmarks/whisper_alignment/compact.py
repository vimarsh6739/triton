"""Compile a compact DTW trace using the Enzyme-generated derivative of a Triton helper."""

import atexit
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import triton
import triton.language as tl
from enzyme_ad.jax import enzyme_call
from numba import njit
from triton._C.libtriton import ir, passes
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.runtime import driver


@triton.jit
def perturbed_min(diagonal, up, left, shift, HF: tl.constexpr):
    # At zero shift this returns the predecessor chosen by the implementation.
    # The shift derivative records 0 for diagonal, 1 for up and 2 for left.
    up = up + shift
    left = left + 2.0 * shift
    if HF:
        # Transformers v5.24.1 falls back to left for every tied comparison.
        return tl.where((diagonal < up) & (diagonal < left), diagonal,
                        tl.where((up < diagonal) & (up < left), up, left))
    return tl.minimum(tl.minimum(diagonal, up), left)


@triton.jit
def manual_vjp(diagonal, up, left, shift, seed, HF: tl.constexpr):
    up = up + shift
    left = left + 2.0 * shift
    if HF:
        return tl.where((diagonal < up) & (diagonal < left), 0.0,
                        tl.where((up < diagonal) & (up < left), seed, 2.0 * seed))
    return tl.where(tl.minimum(diagonal, up) > left, 2.0 * seed, tl.where(diagonal > up, seed, 0.0))


@triton.jit
def trace_kernel(costs, trace, TOKENS: tl.constexpr, FRAMES: tl.constexpr, WIDTH: tl.constexpr, HF: tl.constexpr):
    token = tl.arange(0, WIDTH)
    previous = tl.full((WIDTH,), float("inf"), tl.float32)
    previous2 = tl.full((WIDTH,), float("inf"), tl.float32)
    zero = tl.full((WIDTH,), 0.0, tl.float32)
    one = tl.full((WIDTH,), 1.0, tl.float32)
    for k in range(TOKENS + FRAMES - 1):
        frame = k - token
        valid = (token < TOKENS) & (frame >= 0) & (frame < FRAMES)
        cell = token * FRAMES + frame
        local_cost = tl.load(costs + cell, valid, other=0.0)
        prior_token = tl.maximum(token - 1, 0)
        diagonal = tl.gather(previous2, prior_token, axis=0)
        up = tl.gather(previous, prior_token, axis=0)
        diagonal = tl.where(token > 0, diagonal, tl.where(frame == 0, 0.0, float("inf")))
        up = tl.where(token > 0, up, float("inf"))
        left = previous
        best = perturbed_min(diagonal, up, left, zero, HF)
        # The AD build replaces this call with the generated pullback before inlining.
        choice = manual_vjp(diagonal, up, left, zero, one, HF)
        tl.store(trace + cell, choice.to(tl.uint8), valid)
        previous2 = previous
        # HF adds its float64 local cost before rounding the distance table to float32.
        previous = tl.where(valid, (local_cost + best).to(tl.float32), float("inf"))


def local_symbol(module, function):
    match = re.search(r"tt\.func private @([\w.]*" + function.fn.__name__ + r"\w*)\(", module)
    if match is None:
        raise RuntimeError(f"Missing TTIR helper for {function.fn.__name__}")
    return match.group(1)


def generate_vjp(module, ad_pipeline=None):
    # The tensor arguments of these helpers are SSA values in the pre-inlining TTIR.
    text = module.str_nodebug()
    primal = local_symbol(text, perturbed_min)
    manual = local_symbol(text, manual_vjp)
    activity = "enzyme_const,enzyme_const,enzyme_const,enzyme_active"
    pipeline = (f"canonicalize,enzyme-wrap{{infn={primal} outfn=generated_vjp argTys={activity} "
                "retTys=enzyme_active mode=ReverseModeCombined},"
                "canonicalize,remove-unnecessary-enzyme-ops,canonicalize")
    if ad_pipeline is None:
        _, differentiated = enzyme_call.run_pass_pipeline([], text, pipeline)
    else:
        from triton.experimental.autodiff import _find_tt_func, _make_public

        # Expose only the local minimum to the pass pipeline. Inlining the full
        # trace here would erase the very helper we want Enzyme to differentiate.
        helper = _make_public(_find_tt_func(text, primal))
        derived = ad_pipeline.enzyme("module {\n" + helper + "\n}", pipeline, "generated_vjp")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "helper.ttir"
            path.write_text(derived)
            plain = ir.parse_mlir_module(str(path), module.context).str_nodebug()
        vjp = _find_tt_func(plain, "generated_vjp")
        vjp = vjp.replace("tt.func public @", "tt.func private @", 1)
        end = text.rindex("}")
        differentiated = text[:end] + vjp + "\n" + text[end:]
    call = "tt.call @" + manual + "("
    if differentiated.count(call) != 1 or "tt.func private @generated_vjp(" not in differentiated:
        raise RuntimeError("Expected one DTW direction call and one generated pullback")
    return differentiated.replace(call, "tt.call @generated_vjp(")


@lru_cache
def compile_trace(tokens, frames, device, generated, hf=False, ad_pipeline=None):
    target = driver.active.get_current_target()
    backend = make_backend(target)
    native = backend.parse_options({"num_warps": 1})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    constants = {"TOKENS": tokens, "FRAMES": frames, "WIDTH": triton.next_power_of_2(tokens), "HF": hf}
    source = ASTSource(trace_kernel, {"costs": "*fp64" if hf else "*fp32", "trace": "*u8"}, constexprs=constants)
    codegen = backend.get_codegen_implementation(native)
    module = source.make_ir(target, native, codegen, backend.get_module_map(), context)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.ttir"
        if generated:
            text = generate_vjp(module, ad_pipeline)
            path.write_text(text)
            module = ir.parse_mlir_module(str(path), context)
        pm = ir.pass_manager(context)
        passes.common.add_inliner(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        pm.run(module, "inline_local_dtw")
        path.write_text(module.str_nodebug())
        return triton.compile(str(path), target=target, options={"num_warps": 1})


@njit
def walk(trace):
    """Write the CPU token and frame arrays from the end backwards."""
    i, j = trace.shape
    order = np.empty((2, i + j), dtype=np.int64)
    p = order.shape[1]
    while i > 0 or j > 0:
        p -= 1
        order[0, p] = i - 1
        order[1, p] = j - 1
        if i == 0:
            edge = 2
        elif j == 0:
            edge = 1
        else:
            edge = trace[i - 1, j - 1]
        i -= edge != 2
        j -= edge != 1
    return order[:, p:]


def compact(x, generated=True, ad_pipeline=None):
    """Return ordered CPU indices for a finite float32 CUDA matrix of token-by-frame costs."""
    if x.ndim != 2 or min(x.shape) == 0 or not x.is_cuda or x.dtype != torch.float32:
        raise ValueError("expected a nonempty float32 CUDA tensor with shape [tokens, frames]")
    x = x.contiguous()
    trace = torch.empty_like(x, dtype=torch.uint8)
    with torch.cuda.device(x.device):
        kernel = compile_trace(*x.shape, x.device, generated, ad_pipeline=ad_pipeline)
        kernel[(1, 1, 1)](x, trace)
    return walk(trace.cpu().numpy())


def hf_compact(matrix, generated=True, ad_pipeline=None):
    """Replace Transformers' NumPy DTW at its released CPU float64 API boundary."""
    if matrix.ndim != 2 or min(matrix.shape) == 0 or matrix.dtype != np.float64:
        raise ValueError("expected a nonempty float64 NumPy array with shape [tokens, frames]")
    costs = torch.from_numpy(np.ascontiguousarray(matrix)).cuda()
    trace = torch.empty_like(costs, dtype=torch.uint8)
    kernel = compile_trace(*costs.shape, costs.device, generated, hf=True, ad_pipeline=ad_pipeline)
    kernel[(1, 1, 1)](costs, trace)
    tokens, frames = walk(trace.cpu().numpy())
    return tokens, frames


atexit.register(compile_trace.cache_clear)
