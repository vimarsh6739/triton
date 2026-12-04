"""GroupNorm providers for Liger's own benchmark runner."""

import torch
import triton
import triton.language as tl
from liger_kernel.transformers.group_norm import LigerGroupNorm
from triton.experimental import Duplicated, autodiff


@triton.jit
def normalized_affine(x, w, b, N: tl.constexpr, EPS: tl.constexpr):
    mean = tl.sum(tl.sum(x, 1), 0) / N
    var = tl.sum(tl.sum(x * x, 1), 0) / N - mean * mean
    xhat = (x - mean) * tl.rsqrt(var + EPS)
    return xhat * w[:, None] + b[:, None]


@triton.jit
def group_primal(X, W, B, Y, GROUPS: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
                 CK: tl.constexpr, SH: tl.constexpr, EPS: tl.constexpr):
    group = tl.program_id(0)
    channel = tl.arange(0, CK)
    space = tl.arange(0, SH)
    valid = (channel[:, None] < K) & (space[None, :] < H)
    offset = group * K * H + channel[:, None] * H + space[None, :]
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    ci = (group % GROUPS) * K + channel
    w = tl.load(W + ci, channel < K, 0).to(tl.float32)
    b = tl.load(B + ci, channel < K, 0).to(tl.float32)
    tl.store(Y + offset, normalized_affine(x, w, b, K * H, EPS), valid)


class TiledGroupNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, groups, eps, value_vjp, pipeline):
        batch, channels, spatial = x.shape
        k = channels // groups
        ctx.grid = (batch * groups,)
        ctx.opts = dict(GROUPS=groups, K=k, H=spatial, CK=triton.next_power_of_2(k),
                        SH=triton.next_power_of_2(spatial))
        ctx.eps, ctx.value_vjp, ctx.pipeline = eps, value_vjp, pipeline
        y = torch.empty_like(x)
        group_primal[ctx.grid](x, weight, bias, y, EPS=eps, **ctx.opts)
        ctx.save_for_backward(x, weight, bias)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias = ctx.saved_tensors
        dy = dy.contiguous()
        dw, db = torch.zeros_like(weight), torch.zeros_like(bias)
        if ctx.value_vjp:
            from groupnorm_values import value_kernel

            dx = torch.empty_like(x)
            opts = ctx.opts
            kernel = value_kernel(group_primal, x.dtype, opts["GROUPS"], opts["K"], opts["H"], ctx.eps, x.device.index, ctx.pipeline)
            kernel[ctx.grid + (1, 1)](x, weight, bias, dy, dx, dw, db)
        else:
            dx = torch.zeros_like(x)
            differentiate = autodiff if ctx.pipeline is None else ctx.pipeline.autodiff
            differentiate(group_primal)[ctx.grid](
                Duplicated(x, dx), Duplicated(weight, dw), Duplicated(bias, db),
                Duplicated(torch.empty_like(x), dy.clone()), EPS=ctx.eps, **ctx.opts)
        return dx, dw, db, None, None, None, None


class ADGroupNorm(LigerGroupNorm):
    def __init__(self, *args, value_vjp, pipeline=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_vjp = value_vjp
        self.pipeline = pipeline

    def forward(self, x):
        if x.ndim < 3 or x.shape[1] != self.num_channels:
            raise ValueError("expected (batch, num_channels, spatial...)")
        tile = x.contiguous().reshape(x.shape[0], x.shape[1], -1)
        return TiledGroupNorm.apply(tile, self.weight, self.bias, self.num_groups,
                                   self.variance_epsilon, self.value_vjp, self.pipeline).reshape_as(x)


if __name__ == "__main__":
    torch.manual_seed(51)
    for n, c, h, groups in [(3, 30, 47, 10), (2, 4096, 512, 1024)]:
        x = torch.randn(n, c, h, device="cuda", requires_grad=True)
        seed = torch.randn_like(x)
        for value_vjp in (False, True):
            layer = ADGroupNorm(c, groups, value_vjp=value_vjp).to(x.device)
            y = layer(x)
            xs = (x, layer.weight, layer.bias)
            refs = tuple(t.detach().double().requires_grad_() for t in xs)
            reference = torch.nn.functional.group_norm(refs[0], groups, *refs[1:], layer.variance_epsilon)
            expected = torch.autograd.grad(reference, refs, seed.double())
            for a, b in zip((y, *torch.autograd.grad(y, xs, seed)), (reference, *expected)):
                torch.testing.assert_close(a.double(), b, atol=5e-5 * b.abs().max().item(), rtol=5e-5)
        print("Passed primal and input, scale and bias gradients", (n, c, h))
