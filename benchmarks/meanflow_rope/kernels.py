"""RMS normalization followed by interleaved RoPE, as used on each iMF query and key."""

import torch
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, fwddiff


@triton.jit
def _rotate(a, b, c, s):
    return a * c - b * s, a * s + b * c


@triton.jit
def _apply(X, W, F, Y, N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pair = tl.arange(0, D // 2)
    off = row[:, None] * D + 2 * pair[None, :]
    mask = row[:, None] < N
    a = tl.load(X + off, mask, other=0.)
    b = tl.load(X + off + 1, mask, other=0.)
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / D + 1.e-6)
    wa = tl.load(W + 2 * pair)
    wb = tl.load(W + 2 * pair + 1)
    freq = ((row // H) % T)[:, None] * D + 2 * pair[None, :]
    c = tl.load(F + freq)
    s = tl.load(F + freq + 1)
    u, v = _rotate(a * inv[:, None] * wa[None, :], b * inv[:, None] * wb[None, :], c, s)
    tl.store(Y + off, u, mask)
    tl.store(Y + off + 1, v, mask)


@triton.jit
def _hand(X, DX, W, F, Y, DY, N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pair = tl.arange(0, D // 2)
    off = row[:, None] * D + 2 * pair[None, :]
    mask = row[:, None] < N
    a = tl.load(X + off, mask, other=0.)
    b = tl.load(X + off + 1, mask, other=0.)
    da = tl.load(DX + off, mask, other=0.)
    db = tl.load(DX + off + 1, mask, other=0.)
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / D + 1.e-6)
    gain = tl.sum(a * da + b * db, 1) / D * inv * inv
    wa = inv[:, None] * tl.load(W + 2 * pair)[None, :]
    wb = inv[:, None] * tl.load(W + 2 * pair + 1)[None, :]
    freq = ((row // H) % T)[:, None] * D + 2 * pair[None, :]
    c = tl.load(F + freq)
    s = tl.load(F + freq + 1)
    y0, y1 = _rotate(a * wa, b * wb, c, s)
    d0, d1 = _rotate((da - a * gain[:, None]) * wa, (db - b * gain[:, None]) * wb, c, s)
    tl.store(Y + off, y0, mask)
    tl.store(Y + off + 1, y1, mask)
    tl.store(DY + off, d0, mask)
    tl.store(DY + off + 1, d1, mask)


_forward = fwddiff(_apply)


def generated(x, dx, w, freq, *, hand=False, rows=8, derivative=_forward):
    batch, tokens, heads, width = x.shape
    assert x.dtype == dx.dtype == w.dtype == freq.dtype == torch.float32
    assert x.is_contiguous() and dx.is_contiguous() and w.is_contiguous() and freq.is_contiguous()
    assert dx.shape == x.shape and w.shape == (width,) and freq.shape == (tokens, width // 2, 2)
    assert width >= 2 and width & (width - 1) == 0
    y, dy = torch.empty_like(x), torch.empty_like(x)
    n = batch * tokens * heads
    grid = (triton.cdiv(n, rows),)
    options = dict(N=n, T=tokens, H=heads, D=width, ROWS=rows, num_warps=4, enable_fp_fusion=False)
    if hand:
        _hand[grid](x, dx, w, freq, y, dy, **options)
    else:
        derivative[grid](Duplicated(x, dx), Const(w), Const(freq), Duplicated(y, dy), **options)
    return y, dy


def torch_apply(x, w, freq):
    y = x * (x.square().mean(-1, keepdim=True) + 1.e-6).rsqrt() * w
    a, b = y[..., ::2], y[..., 1::2]
    c, s = freq[None, :, None, :, 0], freq[None, :, None, :, 1]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


def torch_pair(x, dx, w, freq):
    return torch.func.jvp(lambda p: torch_apply(p, w, freq), (x,), (dx,))
