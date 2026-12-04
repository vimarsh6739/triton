"""Mixed 2D RoPE for one vision-attention block, with an Enzyme tile VJP."""

from functools import lru_cache
from pathlib import Path
import re
import tempfile

import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.compiler import ASTSource, make_backend
from triton.experimental.autodiff import _find_tt_func


@triton.jit
def rotate(a, b, fx, fy, px, py):
    phase = px[:, None] * fx[None, :] + py[:, None] * fy[None, :]
    c, s = tl.cos(phase), tl.sin(phase)
    return a * c - b * s, a * s + b * c


@triton.jit
def vjp_placeholder(a, b, fx, fy, px, py, da, db):
    return a, b, fx, fy


@triton.jit
def hand_vjp(a, b, fx, fy, px, py, dr, di):
    phase = px[:, None] * fx[None, :] + py[:, None] * fy[None, :]
    c, s = tl.cos(phase), tl.sin(phase)
    r, i = a * c - b * s, a * s + b * c
    dphase = di * r - dr * i
    return (
        dr * c + di * s,
        di * c - dr * s,
        tl.sum(dphase * px[:, None], 0),
        tl.sum(dphase * py[:, None], 0),
    )


@triton.jit
def rotary_tile(
    X,
    Freq,
    Seed,
    Out,
    Partial,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    FS: tl.constexpr,
    BS: tl.constexpr,
    TS: tl.constexpr,
    HS: tl.constexpr,
    TILE: tl.constexpr,
    BACK: tl.constexpr,
    HAND: tl.constexpr,
):
    # The two grid slices handle query and key independently. X is [B,N+1,3,H,D]
    # flattened at the call site. Skip the class token and preserve the packed QKV strides.
    chunk, head, bq = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, qk = bq // 2, bq % 2
    t = chunk * TILE + tl.arange(0, TILE)
    pair = tl.arange(0, D // 2)
    src = batch * BS + (t[:, None] + 1) * TS + (qk * H + head) * HS + pair[None, :] * 2
    out = ((qk * tl.num_programs(2) // 2 + batch) * H + head) * N * D + t[:, None] * D + pair[None, :] * 2
    valid = t[:, None] < N
    fx = tl.load(Freq + head * (D // 2) + pair)
    fy = tl.load(Freq + FS + head * (D // 2) + pair)
    pos_x, pos_y = (t % WIDTH).to(tl.float32), (t // WIDTH).to(tl.float32)
    a = tl.load(X + src, valid, 0.0).to(tl.float32)
    b = tl.load(X + src + 1, valid, 0.0).to(tl.float32)
    if BACK:
        dr = tl.load(Seed + out, valid, 0.0).to(tl.float32)
        di = tl.load(Seed + out + 1, valid, 0.0).to(tl.float32)
        if HAND:
            r, i, dfx, dfy = hand_vjp(a, b, fx, fy, pos_x, pos_y, dr, di)
        else:
            r, i, dfx, dfy = vjp_placeholder(a, b, fx, fy, pos_x, pos_y, dr, di)
        # Each tile owns its two partial frequency gradients. A final reduction
        # accumulates over batches, Q/K and positions without atomics.
        slot = (bq * tl.num_programs(0) + chunk) * 2 * H * (D // 2) + head * (D // 2) + pair
        tl.store(Partial + slot, dfx)
        tl.store(Partial + slot + H * (D // 2), dfy)
    else:
        r, i = rotate(a, b, fx, fy, pos_x, pos_y)
    tl.store(Out + out, r, valid)
    tl.store(Out + out + 1, i, valid)


@lru_cache(None)
def generated(target, storage, shape, pipeline=None):
    from enzyme_ad.jax import enzyme_call

    backend = make_backend(target)
    opts = backend.parse_options({"num_warps": 4, "enable_fp_fusion": False})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    ptrs = {"X": storage, "Freq": "*fp32", "Seed": storage, "Out": storage, "Partial": "*fp32"}

    def lower(back):
        constants = dict(zip(rotary_tile.arg_names[5:], (*shape, back, False), strict=True))
        source = ASTSource(rotary_tile, dict(ptrs, **dict.fromkeys(constants, "constexpr")), constants)
        return source.make_ir(
            target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx
        ).str_nodebug()

    def run(module, passes):
        return enzyme_call.run_pass_pipeline([], module, passes)[1]

    fwd, wrapper = lower(False), lower(True)

    def symbol(mod, helper):
        names = re.findall(r"tt\.func private @([^ (]*" + helper + r"__[^ (]*)\(", mod)
        (name,) = names
        return name

    name = symbol(fwd, "rotate")
    body = _find_tt_func(fwd, name).replace("tt.func private", "tt.func public", 1)
    wrap = (
        f"enzyme-wrap{{infn={name} outfn=rotate_vjp mode=ReverseModeCombined "
        "argTys=enzyme_active,enzyme_active,enzyme_active,enzyme_active,enzyme_const,enzyme_const retTys=enzyme_active,enzyme_active}"
    )
    source = "module {\n" + body + "\n}"
    passes = f"canonicalize,{wrap},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse,strip-debuginfo"
    deriv_module = run(source, passes) if pipeline is None else pipeline.enzyme(source, passes, "rotate_vjp")
    derivative = _find_tt_func(deriv_module, "rotate_vjp")
    locations = "\n".join(line for line in deriv_module.splitlines() if line.startswith("#loc"))
    stub = symbol(wrapper, "vjp_placeholder")
    module = wrapper.replace(
        _find_tt_func(wrapper, stub), derivative.replace("@rotate_vjp(", "@" + stub + "(", 1)
    )
    module = run(locations + "\n" + module, "inline,canonicalize,cse,symbol-dce")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mixed_rope_vjp.ttir"
        path.write_text(module)
        return triton.compile(str(path), target=target, options={"num_warps": 4, "enable_fp_fusion": False})


def launch_shape(x, freq, width, tile):
    batch, n_cls, _, heads, dim = x.shape
    n = n_cls - 1
    grid = (triton.cdiv(n, tile), heads, batch * 2)
    shape = (n, heads, dim, width, freq.stride(0), x.stride(0), x.stride(1), x.stride(3), tile)
    return grid, shape


def forward(x, freq, width, tile=8):
    batch, n_cls, _, heads, dim = x.shape
    grid, shape = launch_shape(x, freq, width, tile)
    out = x.new_empty((2, batch, heads, n_cls - 1, dim))
    rotary_tile[grid](x, freq, out, out, freq, *shape, False, False, enable_fp_fusion=False, num_warps=4)
    return out


def backward(x, freq, seed, width, method, tile=8, *, pipeline=None):
    grid, shape = launch_shape(x, freq, width, tile)
    heads, pairs = freq.shape[1:]
    dx = torch.empty_like(seed)
    partial = torch.empty((grid[2] * grid[0], 2, heads, pairs), dtype=torch.float32, device=x.device)
    if method == "ttir":
        target = triton.runtime.driver.active.get_current_target()
        storage = {torch.float32: "*fp32", torch.bfloat16: "*bf16"}[x.dtype]
        generated(target, storage, shape, pipeline)[grid](x, freq, seed, dx, partial)
    else:
        rotary_tile[grid](
            x, freq, seed, dx, partial, *shape, True, True, enable_fp_fusion=False, num_warps=4
        )
    return dx, partial.sum(0)


def run(x, freq, seed, width, method, pipeline=None):
    y = forward(x, freq, width)
    dx, dfreq = backward(x, freq, seed, width, method, pipeline=pipeline)
    return y[0], y[1], dx[0], dx[1], dfreq
